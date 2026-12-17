"""
Multi-Objective Pareto Frontier Optimizer for TP-Sleep Control Hyperparameters.

Evaluates a structured parameter grid over:
  - sleep utilization cutoff rho_cut
  - uncertainty safety margin z_alpha
and extracts the non-dominated Pareto-optimal configurations maximizing
SBS energy savings while minimizing mean delay and outage probability.
contributors :- aadya , arpit , mardav
"""

from dataclasses import replace
from typing import List
import numpy as np
import pandas as pd

from .config import NetworkConfig
from .traffic_generator import UDNTopology
from .simpy_udn import _select_sleep_set_predictive


def is_pareto_efficient(costs: np.ndarray) -> np.ndarray:
    """
    Identify Pareto-efficient rows for a minimization matrix `costs` (n_points, n_objs).
    """
    n = costs.shape[0]
    efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if efficient[i]:
            # Any point strictly worse or equal on all objs and strictly worse on at least one is dominated
            dominated = np.all(costs <= costs[i], axis=1) & np.any(costs < costs[i], axis=1)
            if np.any(dominated):
                efficient[i] = False
    return efficient


def run_pareto_hyperparameter_search(
    cfg: NetworkConfig,
    topo: UDNTopology,
    actual_traffic: np.ndarray,
    pred_traffic: np.ndarray,
    pred_std: np.ndarray,
    sbs_cap_mbps: np.ndarray,
    mbs_cap_mbps: float,
) -> pd.DataFrame:
    """Fast analytical-proxy + schedule evaluation across (rho_cut, z_alpha) pairs."""
    rho_cuts = (0.26, 0.32, 0.38, 0.44, 0.50)
    z_vals = (0.0, 0.5, 0.9, 1.3, 1.8)

    n_slots, n_sbs = actual_traffic.shape
    rows: List[dict] = []

    for r_cut in rho_cuts:
        for z_val in z_vals:
            cfg_p = replace(cfg, pred_safety_z=z_val)
            prev = np.ones(n_sbs, dtype=bool)
            sbs_e_j = 0.0
            ao_e_j = 0.0
            delays = []
            switches = 0
            misses = 0

            for t in range(n_slots):
                dem = actual_traffic[t]
                hat = pred_traffic[t] + z_val * pred_std
                target = _select_sleep_set_predictive(hat, sbs_cap_mbps, topo, cfg_p, rho_sleep_cut=r_cut)
                final = target.copy()

                mbs_off = 0.0
                for i in range(n_sbs):
                    if not final[i]:
                        rem = dem[i] * 0.45
                        if mbs_off + rem > cfg.mbs_offload_cap_mbps:
                            final[i] = True
                            misses += 1
                        else:
                            mbs_off += rem

                switches += int(np.sum((~prev) & final))
                for i in range(n_sbs):
                    rho_i = min(dem[i] / max(sbs_cap_mbps[i], 1.0), 0.94)
                    ao_e_j += (cfg.p0_sbs_w + cfg.delta_p_sbs * cfg.p_tx_sbs_w * rho_i) * cfg.slot_duration_s
                    if final[i]:
                        sbs_e_j += (cfg.p0_sbs_w + cfg.delta_p_sbs * cfg.p_tx_sbs_w * rho_i) * cfg.slot_duration_s
                        delays.append(cfg.mean_flow_size_mb / (sbs_cap_mbps[i] * (1.0 - rho_i)))
                    else:
                        sbs_e_j += cfg.p_sleep_sbs_w * cfg.slot_duration_s
                        rho_m = min((0.20 * mbs_cap_mbps + mbs_off) / mbs_cap_mbps, 0.94)
                        delays.append(cfg.mean_flow_size_mb / (0.55 * mbs_cap_mbps * (1.0 - rho_m)))
                prev = final

            saving_pct = 100.0 * (1.0 - sbs_e_j / ao_e_j)
            mean_delay_ms = 1000.0 * float(np.mean(delays))
            rows.append({
                "rho_cut": r_cut,
                "z_alpha": z_val,
                "sbs_saving_pct": saving_pct,
                "mean_delay_ms": mean_delay_ms,
                "total_switches": switches,
                "wake_misses": misses,
            })

    df = pd.DataFrame(rows)
    # Extract 2D Pareto front minimizing [-sbs_saving_pct, mean_delay_ms]
    cost_mat = np.column_stack([-df["sbs_saving_pct"].values, df["mean_delay_ms"].values])
    df["is_pareto"] = is_pareto_efficient(cost_mat)
    return df
