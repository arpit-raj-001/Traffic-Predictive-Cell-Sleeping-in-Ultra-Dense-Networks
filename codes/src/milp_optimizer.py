"""
Exact Mixed-Integer Linear Programming (MILP) benchmark for optimal UDN cell sleeping.

Uses `scipy.optimize.milp` (HiGHS solver) to solve the joint binary BS activation
and continuous traffic offloading problem at each control slot:
  min  sum_i [ (P0 - P_sleep) * s_i + delta_p*P_tx*(L_i / C_i) ] + mbs_slope * U_mbs
  s.t.
    - Every cell i's demand R_i is routed either to itself (if s_i=1), neighbor j (y_ij), or MBS (m_i)
    - Cell i load <= 0.85 * C_i * s_i
    - Coverage guard: sum_{j in N_i} s_j >= k_min * (1 - s_i)
    - MBS offload total <= C_offload_max

    contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

from .config import NetworkConfig
from .traffic_generator import UDNTopology


@dataclass
class MILPSolution:
    """Per-slot and horizon-aggregated exact MILP benchmark solution."""

    active_schedule: np.ndarray     # shape (n_slots, n_sbs) boolean
    total_energy_kwh: float
    sbs_energy_kwh: float
    avg_active_sbs_pct: float
    solve_time_ms_per_slot: float


def solve_slot_milp(
    demand_mbps: np.ndarray,
    sbs_cap_mbps: np.ndarray,
    mbs_cap_mbps: float,
    topo: UDNTopology,
    cfg: NetworkConfig,
    prev_active: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """
    Solve exact single-slot MILP for BS sleeping and neighbor/MBS traffic routing.

    Decision vector x = [s_0..s_{N-1}, m_0..m_{N-1}, y_{edges}]:
      - s_i in {0, 1}: SBS i active state
      - m_i >= 0: traffic (Mbps) of cell i offloaded to MBS
      - y_e >= 0: traffic (Mbps) routed from cell i to neighbor j along edge e=(i,j)
    """
    n = cfg.n_sbs
    edges = [(i, j) for i in range(n) for j in range(n) if topo.neighbor_mask[i, j]]
    n_edges = len(edges)
    n_vars = 2 * n + n_edges

    # Objective coefficients (Watts equivalent)
    c = np.zeros(n_vars, dtype=float)
    sbs_slope_per_mbps = (cfg.delta_p_sbs * cfg.p_tx_sbs_w) / np.maximum(sbs_cap_mbps, 1.0)
    mbs_slope_per_mbps = (cfg.delta_p_mbs * cfg.p_tx_mbs_w) / max(mbs_cap_mbps, 1.0)
    sw_w = (cfg.e_switch_j + max(cfg.p_wake_sbs_w - cfg.p_sleep_sbs_w, 0.0) * cfg.wakeup_delay_s) / cfg.slot_duration_s

    for i in range(n):
        c[i] = cfg.p0_sbs_w - cfg.p_sleep_sbs_w
        if prev_active is not None and not prev_active[i]:
            c[i] += sw_w
        # MBS offload variable m_i cost: mbs power slope minus saved local sbs load slope
        c[n + i] = mbs_slope_per_mbps - sbs_slope_per_mbps[i]

    for e_idx, (src, dst) in enumerate(edges):
        c[2 * n + e_idx] = sbs_slope_per_mbps[dst] - sbs_slope_per_mbps[src] + 0.01  # tiny tie-break

    # Constraints
    rows_a = []
    lb = []
    ub = []

    # 1. Self-load + neighbor outflow + MBS offload == R_i => wait: if s_i = 0, self-load must be 0!
    #    Let self_i = R_i - m_i - sum_{j} y_{ij}. Then:
    #      0 <= R_i - m_i - sum_j y_{ij} + sum_k y_{ki} <= 0.85 * C_i * s_i
    #    and when s_i = 0, incoming y_{ki} = 0 and self_i = 0 => m_i + sum_j y_{ij} >= R_i (exact!).
    #    Equivalently:
    #      (a) m_i + sum_j y_{ij} <= R_i   (cannot offload more than own demand)
    for i in range(n):
        row = np.zeros(n_vars)
        row[n + i] = 1.0
        for e_idx, (src, dst) in enumerate(edges):
            if src == i:
                row[2 * n + e_idx] = 1.0
        rows_a.append(row)
        lb.append(0.0)
        ub.append(float(demand_mbps[i]))

    #      (b) (R_i - m_i - sum_j y_{ij}) + sum_k y_{ki} - 0.85*C_i*s_i <= 0
    #          => -0.85*C_i*s_i - m_i - sum_j y_{ij} + sum_k y_{ki} <= -R_i
    for i in range(n):
        row = np.zeros(n_vars)
        row[i] = -0.85 * float(sbs_cap_mbps[i])
        row[n + i] = -1.0
        for e_idx, (src, dst) in enumerate(edges):
            if src == i:
                row[2 * n + e_idx] -= 1.0
            if dst == i:
                row[2 * n + e_idx] += 1.0
        rows_a.append(row)
        lb.append(-np.inf)
        ub.append(-float(demand_mbps[i]))

    #      (c) Coverage guard: k_min * s_i + sum_{j in N_i} s_j >= k_min
    for i in range(n):
        row = np.zeros(n_vars)
        row[i] = float(cfg.min_active_neighbors)
        for j in np.where(topo.neighbor_mask[i])[0]:
            row[j] = 1.0
        rows_a.append(row)
        lb.append(float(cfg.min_active_neighbors))
        ub.append(np.inf)

    #      (d) Total MBS offload <= cfg.mbs_offload_cap_mbps
    row_mbs = np.zeros(n_vars)
    row_mbs[n : 2 * n] = 1.0
    rows_a.append(row_mbs)
    lb.append(0.0)
    ub.append(float(cfg.mbs_offload_cap_mbps))

    a_mat = np.vstack(rows_a)
    integrality = np.zeros(n_vars, dtype=int)
    integrality[:n] = 1

    var_ub = np.full(n_vars, np.inf)
    var_ub[:n] = 1.0
    bounds = Bounds(lb=np.zeros(n_vars), ub=var_ub)
    constraints = LinearConstraint(a_mat, lb, ub)

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
    if not res.success:
        return np.ones(n, dtype=bool), float("nan")

    s_opt = np.round(res.x[:n]).astype(bool)
    mbs_used = float(np.sum(res.x[n : 2 * n]))
    return s_opt, mbs_used


def solve_horizon_milp_benchmark(
    traffic_mat: np.ndarray,
    sbs_cap_mbps: np.ndarray,
    mbs_cap_mbps: float,
    topo: UDNTopology,
    cfg: NetworkConfig,
) -> MILPSolution:
    """Solve exact MILP slot-by-slot across the test horizon as a theoretical benchmark."""
    import time

    n_slots, n_sbs = traffic_mat.shape
    sched = np.ones((n_slots, n_sbs), dtype=bool)
    prev = np.ones(n_sbs, dtype=bool)
    total_sbs_j = 0.0
    total_mbs_j = 0.0

    t0 = time.perf_counter()
    for t in range(n_slots):
        dem = traffic_mat[t]
        s_opt, mbs_off = solve_slot_milp(dem, sbs_cap_mbps, mbs_cap_mbps, topo, cfg, prev_active=prev)
        sched[t] = s_opt

        switches = int(np.sum((~prev) & s_opt))
        # Aggregate energy accounting consistent with EARTH model
        n_act = int(np.sum(s_opt))
        sbs_dem_served = float(np.sum(dem)) - mbs_off
        p_sbs_total = (
            n_act * cfg.p0_sbs_w
            + (n_sbs - n_act) * cfg.p_sleep_sbs_w
            + cfg.delta_p_sbs * cfg.p_tx_sbs_w * (sbs_dem_served / float(np.mean(sbs_cap_mbps)))
        )
        sw_j = switches * (cfg.e_switch_j + max(cfg.p_wake_sbs_w - cfg.p_sleep_sbs_w, 0.0) * cfg.wakeup_delay_s)
        total_sbs_j += p_sbs_total * cfg.slot_duration_s + sw_j

        rho_mbs = min((0.20 * mbs_cap_mbps + mbs_off) / max(mbs_cap_mbps, 1.0), 1.0)
        p_mbs = cfg.p0_mbs_w + cfg.delta_p_mbs * cfg.p_tx_mbs_w * rho_mbs
        total_mbs_j += p_mbs * cfg.slot_duration_s
        prev = s_opt

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(n_slots, 1)
    return MILPSolution(
        active_schedule=sched,
        total_energy_kwh=(total_sbs_j + total_mbs_j) / 3.6e6,
        sbs_energy_kwh=total_sbs_j / 3.6e6,
        avg_active_sbs_pct=100.0 * float(np.mean(sched)),
        solve_time_ms_per_slot=dt_ms,
    )
