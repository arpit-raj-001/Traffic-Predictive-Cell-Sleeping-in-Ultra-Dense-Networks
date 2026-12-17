"""
Discrete-event SimPy UDN simulator for traffic-predictive base station sleeping.

Simulates stochastic flow arrivals, user-BS association & offloading to neighboring
active SBSs or umbrella MBS, finite wake-up latency tau_w, switching energy
overhead E_switch, and coverage/delay QoS metrics across 5 scheduling policies:
  1. AlwaysOn
  2. FixedThreshold (reactive single threshold)
  3. HysteresisThreshold (reactive dual threshold)
  4. PredictiveSleep (proactive spatio-temporal ML prediction + coverage guard)
  5. OracleSleep (clairvoyant upper bound)

  contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import simpy

from .config import NetworkConfig
from .traffic_generator import UDNTopology
from .analytics import analytical_breakeven_sleep_time, analytical_coverage_probability


@dataclass
class SimulationMetrics:
    """Aggregated KPIs produced by a SimPy UDN simulation run."""

    policy: str
    total_energy_kwh: float
    sbs_energy_kwh: float
    energy_saving_pct: float
    sbs_energy_saving_pct: float
    energy_efficiency_mbits_per_j: float
    mean_delay_ms: float
    p95_delay_ms: float
    outage_prob_pct: float
    coverage_ratio_pct: float
    avg_throughput_mbps: float
    avg_active_sbs_pct: float
    total_switches: int
    wake_miss_rate_pct: float


def _select_sleep_set_predictive(
    demand_hat_mbps: np.ndarray,
    sbs_cap_mbps: np.ndarray,
    topo: UDNTopology,
    cfg: NetworkConfig,
    rho_sleep_cut: float,
) -> np.ndarray:
    """
    Three-stage greedy cell sleeping selection inspired by Zhu & Wang (ICC 2021)
    and Lin et al. (TNSE 2021):
      1. Rank candidate SBSs by predicted utilization rho_hat = demand_hat / cap.
      2. Tentatively sleep lowest-load cells only if:
         - rho_hat < rho_sleep_cut,
         - >= min_active_neighbors remain active within R_cov (no coverage hole),
         - remaining active neighbors + MBS offload headroom can absorb traffic.
      3. Enforce minimum break-even slot check (T_slot > T_min).
    Returns boolean array active_mask of shape (n_sbs,).
    """
    n_sbs = len(demand_hat_mbps)
    active = np.ones(n_sbs, dtype=bool)
    t_min = analytical_breakeven_sleep_time(cfg)
    if cfg.slot_duration_s <= t_min:
        return active

    rho_hat = demand_hat_mbps / np.maximum(sbs_cap_mbps, 1.0)
    order = np.argsort(rho_hat)
    mbs_offload_used = 0.0

    for idx in order:
        if rho_hat[idx] >= rho_sleep_cut:
            break

        # Check coverage constraint for cell idx and all currently sleeping neighbors
        # Ensure cell idx itself has >= min_active_neighbors active neighbors
        nbrs_idx = np.where(topo.neighbor_mask[idx])[0]
        active_nbrs_of_idx = [n for n in nbrs_idx if active[n]]
        if len(active_nbrs_of_idx) < cfg.min_active_neighbors:
            continue

        # Also ensure turning idx off does not leave any *already sleeping* neighbor uncovered
        valid_for_sleeping_nbrs = True
        for s_nbr in nbrs_idx:
            if not active[s_nbr]:
                s_nbr_active_count = int(np.sum(active[topo.neighbor_mask[s_nbr]])) - 1
                if s_nbr_active_count < cfg.min_active_neighbors:
                    valid_for_sleeping_nbrs = False
                    break
        if not valid_for_sleeping_nbrs:
            continue

        # Capacity offloading check: split idx's demand between nearest active neighbor and MBS
        dem = float(demand_hat_mbps[idx])
        best_nbr = max(active_nbrs_of_idx, key=lambda n: sbs_cap_mbps[n] - demand_hat_mbps[n])
        nbr_headroom = max(0.75 * sbs_cap_mbps[best_nbr] - demand_hat_mbps[best_nbr], 0.0)
        to_nbr = min(0.65 * dem, nbr_headroom)
        to_mbs = dem - to_nbr

        if mbs_offload_used + to_mbs <= cfg.mbs_offload_cap_mbps:
            active[idx] = False
            demand_hat_mbps = demand_hat_mbps.copy()
            demand_hat_mbps[best_nbr] += to_nbr
            mbs_offload_used += to_mbs

    return active


def run_simpy_policy(
    policy_name: str,
    cfg: NetworkConfig,
    topo: UDNTopology,
    actual_traffic: np.ndarray,       # shape (n_slots, n_sbs) in Mbps
    sbs_cap_mbps: np.ndarray,         # shape (n_sbs,)
    mbs_cap_mbps: float,
    pred_traffic: np.ndarray | None = None,
    pred_resid_std: np.ndarray | None = None,
    baseline_energy_kwh: float | None = None,
    baseline_sbs_energy_kwh: float | None = None,
    flow_subsample_rate: float = 0.025,
) -> SimulationMetrics:
    """
    Execute a SimPy discrete-event simulation across all test slots for a given policy.

    Note on flow_subsample_rate:
      Each real network slot (900 s) contains thousands of flows; SimPy simulates a
      statistically representative scaled stream of discrete flow events per slot
      while integrating continuous BS power, switching transitions, wake-up
      transients, and queuing delays accurately.
    """
    rng = np.random.default_rng(cfg.seed + 555)
    n_slots, n_sbs = actual_traffic.shape
    t_slot = cfg.slot_duration_s
    tau_w = cfg.wakeup_delay_s

    # Per-BS state arrays
    is_active = np.ones(n_sbs, dtype=bool)
    last_observed_mbps = actual_traffic[0].copy()

    # SimPy environment and accumulators
    env = simpy.Environment()

    # State trackers updated by SimPy controller process
    slot_active_state = np.ones((n_slots, n_sbs), dtype=bool)
    slot_wake_penalty_frac = np.zeros((n_slots, n_sbs), dtype=float)  # fraction of slot spent in reactive wake-up
    slot_switches = np.zeros(n_slots, dtype=int)
    slot_mbs_extra_mbps = np.zeros(n_slots, dtype=float)
    slot_sbs_eff_load = np.zeros((n_slots, n_sbs), dtype=float)

    # Pre-plan slot decisions and run SimPy flow arrivals
    all_flow_delays_s: List[float] = []
    all_flow_outage: List[bool] = []
    total_delivered_mbits = 0.0
    total_sbs_energy_j = 0.0
    total_mbs_energy_j = 0.0
    total_switches = 0
    wake_misses = 0
    sleep_cell_slots = 0

    def controller_and_flows(env: simpy.Environment):
        nonlocal is_active, last_observed_mbps, total_delivered_mbits
        nonlocal total_sbs_energy_j, total_mbs_energy_j, total_switches
        nonlocal wake_misses, sleep_cell_slots

        for t in range(n_slots):
            dem_actual = actual_traffic[t]
            prev_active = is_active.copy()

            # 1. Determine target state at start of slot t
            if policy_name == "AlwaysOn":
                target = np.ones(n_sbs, dtype=bool)
            elif policy_name == "FixedThreshold":
                rho_prev = last_observed_mbps / np.maximum(sbs_cap_mbps, 1.0)
                target = rho_prev >= cfg.fixed_rho_th
                # Coverage safety: never allow all SBSs to sleep if total traffic is nonzero
                if not np.any(target):
                    target[int(np.argmax(rho_prev))] = True
            elif policy_name == "HysteresisThreshold":
                rho_prev = last_observed_mbps / np.maximum(sbs_cap_mbps, 1.0)
                target = prev_active.copy()
                target[prev_active & (rho_prev < cfg.hyst_low_rho)] = False
                target[(~prev_active) & (rho_prev >= cfg.hyst_high_rho)] = True
                if not np.any(target):
                    target[int(np.argmax(rho_prev))] = True
            elif policy_name == "PredictiveSleep":
                assert pred_traffic is not None and pred_resid_std is not None
                conservative_hat = pred_traffic[t] + cfg.pred_safety_z * pred_resid_std
                target = _select_sleep_set_predictive(
                    conservative_hat, sbs_cap_mbps, topo, cfg, rho_sleep_cut=cfg.fixed_rho_th + 0.08
                )
            elif policy_name == "OracleSleep":
                target = _select_sleep_set_predictive(
                    dem_actual.copy(), sbs_cap_mbps, topo, cfg, rho_sleep_cut=cfg.fixed_rho_th + 0.08
                )
            else:
                raise ValueError(f"Unknown policy: {policy_name}")

            # 2. Check proactive vs reactive transitions and unexpected demand surges
            # Reactive policies (FixedThreshold, HysteresisThreshold) cannot pre-wake before slot t,
            # so any sleep->active transition at slot start or mid-slot incurs hardware wake delay tau_w.
            # Predictive/Oracle policies pre-wake scheduled transitions before slot t boundary.
            reactive_wake = np.zeros(n_sbs, dtype=bool)
            if policy_name in ("FixedThreshold", "HysteresisThreshold"):
                reactive_wake = (~prev_active) & target
                proactive_wake = np.zeros(n_sbs, dtype=bool)
            else:
                proactive_wake = (~prev_active) & target

            # Check actual offloading & reactive wake-up triggers during slot t
            eff_load = np.zeros(n_sbs, dtype=float)
            mbs_offload_mbps = 0.0
            final_active = target.copy()

            # First assign active cells' own traffic
            for i in range(n_sbs):
                if final_active[i]:
                    eff_load[i] = dem_actual[i]

            # Handle sleeping cells: offload if capacity permits, else trigger reactive wake-up!
            for i in range(n_sbs):
                if not final_active[i]:
                    sleep_cell_slots += 1
                    dem_i = dem_actual[i]
                    nbrs = np.where(topo.neighbor_mask[i] & final_active)[0]
                    offloaded_nbr = 0.0
                    if len(nbrs) > 0:
                        best_n = max(nbrs, key=lambda n: sbs_cap_mbps[n] - eff_load[n])
                        headroom = max(0.80 * sbs_cap_mbps[best_n] - eff_load[best_n], 0.0)
                        offloaded_nbr = min(0.65 * dem_i, headroom)
                        eff_load[best_n] += offloaded_nbr

                    rem = dem_i - offloaded_nbr
                    # For reactive policies (FixedThreshold, Hysteresis), if cell load >= threshold
                    # or offload exceeds MBS headroom, the cell wakes up reactively (incurring tau_w!).
                    exceeds_threshold = (dem_i / sbs_cap_mbps[i]) >= (
                        cfg.hyst_high_rho if policy_name == "HysteresisThreshold" else cfg.fixed_rho_th
                    )
                    mbs_overloaded = (mbs_offload_mbps + rem) > cfg.mbs_offload_cap_mbps

                    if (policy_name in ("FixedThreshold", "HysteresisThreshold") and (exceeds_threshold or mbs_overloaded)) or (
                        policy_name == "PredictiveSleep" and mbs_overloaded
                    ):
                        # Reactive wake-up triggered!
                        reactive_wake[i] = True
                        wake_misses += 1
                        final_active[i] = True
                        # Revert neighbor offload once woken
                        if offloaded_nbr > 0:
                            eff_load[best_n] -= offloaded_nbr
                        eff_load[i] = dem_i
                    else:
                        mbs_offload_mbps += rem

            # Count sleep -> active switches
            switches_this_slot = int(np.sum((~prev_active) & final_active))
            total_switches += switches_this_slot

            # 3. Energy calculation over slot t (EARTH affine + wake-up transient + switching)
            sbs_energy_slot = 0.0
            for i in range(n_sbs):
                if final_active[i]:
                    rho_i = min(eff_load[i] / max(sbs_cap_mbps[i], 1.0), 1.0)
                    p_act_i = cfg.p0_sbs_w + cfg.delta_p_sbs * cfg.p_tx_sbs_w * rho_i
                    if reactive_wake[i]:
                        # Spends tau_w waking up, remaining (t_slot - tau_w) active
                        sbs_energy_slot += (
                            cfg.p_wake_sbs_w * tau_w
                            + p_act_i * max(t_slot - tau_w, 0.0)
                            + cfg.e_switch_j
                        )
                    elif proactive_wake[i]:
                        # Pre-woken right before slot boundary: active for full slot + wake energy
                        sbs_energy_slot += (
                            p_act_i * t_slot
                            + max(cfg.p_wake_sbs_w - cfg.p_sleep_sbs_w, 0.0) * tau_w
                            + cfg.e_switch_j
                        )
                    else:
                        sbs_energy_slot += p_act_i * t_slot
                else:
                    sbs_energy_slot += cfg.p_sleep_sbs_w * t_slot

            rho_mbs = min((0.20 * mbs_cap_mbps + mbs_offload_mbps) / max(mbs_cap_mbps, 1.0), 1.0)
            p_mbs = cfg.p0_mbs_w + cfg.delta_p_mbs * cfg.p_tx_mbs_w * rho_mbs

            total_sbs_energy_j += sbs_energy_slot
            total_mbs_energy_j += p_mbs * t_slot

            # 4. SimPy stochastic flow arrivals & service/delay/outage evaluation within slot t
            n_active_now = int(np.sum(final_active))
            p_cov_slot = analytical_coverage_probability(cfg, n_active_now)

            for i in range(n_sbs):
                dem_i = dem_actual[i]
                # Expected number of flows in slot (subsampled for fast exact Monte-Carlo)
                lam_flows_per_s = dem_i / cfg.mean_flow_size_mb
                mean_flows = lam_flows_per_s * t_slot * flow_subsample_rate
                n_flows = int(rng.poisson(max(mean_flows, 0.5)))

                # Determine serving capacity & utilization for cell i's flows
                if final_active[i]:
                    rho_srv = min(eff_load[i] / max(sbs_cap_mbps[i], 1.0), 0.94)
                    cap_srv = sbs_cap_mbps[i]
                    cov_prob = p_cov_slot
                else:
                    # Served by offloaded neighbor / MBS (higher utilization & longer distance)
                    rho_srv = min((0.20 * mbs_cap_mbps + mbs_offload_mbps) / max(mbs_cap_mbps, 1.0), 0.96)
                    cap_srv = max(0.55 * mbs_cap_mbps, 18.0)
                    cov_prob = max(p_cov_slot - 0.035, 0.70)

                # Simulate Poisson arrival times within [0, t_slot)
                arr_times = rng.uniform(0.0, t_slot, size=n_flows)
                flow_sizes = rng.exponential(cfg.mean_flow_size_mb, size=n_flows)

                # Base M/G/1-PS transmission time
                tx_delays = flow_sizes / (cap_srv * max(1.0 - rho_srv, 0.06))

                # Add wake-up transient delay if cell i underwent reactive wake-up
                # Flows arriving early in the slot (t_arr < tau_w) wait for wake-up completion!
                if reactive_wake[i]:
                    # Also include arrivals up to a burst trigger window
                    wait_wake = np.where(arr_times < tau_w, tau_w - arr_times, 0.0)
                else:
                    wait_wake = np.zeros(n_flows)

                total_d = tx_delays + wait_wake
                sinr_ok = rng.random(n_flows) < cov_prob
                blocked = (rho_srv >= 0.95) & (rng.random(n_flows) < 0.25)
                outage = (~sinr_ok) | blocked | (total_d > cfg.delay_budget_s)

                all_flow_delays_s.extend(total_d.tolist())
                all_flow_outage.extend(outage.tolist())
                delivered_mask = ~blocked
                total_delivered_mbits += float(np.sum(flow_sizes[delivered_mask])) / flow_subsample_rate

            # Advance SimPy clock by one control slot
            yield env.timeout(t_slot)
            is_active = final_active
            last_observed_mbps = dem_actual.copy()
            slot_active_state[t] = final_active
            slot_switches[t] = switches_this_slot
            slot_mbs_extra_mbps[t] = mbs_offload_mbps
            slot_sbs_eff_load[t] = eff_load

    env.process(controller_and_flows(env))
    env.run()

    total_energy_j = total_sbs_energy_j + total_mbs_energy_j
    total_energy_kwh = total_energy_j / 3.6e6
    sbs_energy_kwh = total_sbs_energy_j / 3.6e6

    if baseline_energy_kwh is None:
        energy_saving_pct = 0.0
    else:
        energy_saving_pct = 100.0 * (1.0 - total_energy_kwh / baseline_energy_kwh)

    if baseline_sbs_energy_kwh is None:
        sbs_energy_saving_pct = 0.0
    else:
        sbs_energy_saving_pct = 100.0 * (1.0 - sbs_energy_kwh / baseline_sbs_energy_kwh)

    ee_mbits_per_j = total_delivered_mbits / max(total_energy_j, 1e-9)
    delays_ms = np.array(all_flow_delays_s) * 1000.0
    outages = np.array(all_flow_outage, dtype=bool)
    avg_tp_mbps = total_delivered_mbits / (n_slots * t_slot)

    return SimulationMetrics(
        policy=policy_name,
        total_energy_kwh=total_energy_kwh,
        sbs_energy_kwh=sbs_energy_kwh,
        energy_saving_pct=energy_saving_pct,
        sbs_energy_saving_pct=sbs_energy_saving_pct,
        energy_efficiency_mbits_per_j=ee_mbits_per_j,
        mean_delay_ms=float(np.mean(delays_ms)),
        p95_delay_ms=float(np.percentile(delays_ms, 95)),
        outage_prob_pct=100.0 * float(np.mean(outages)),
        coverage_ratio_pct=100.0 * (1.0 - float(np.mean(outages))),
        avg_throughput_mbps=avg_tp_mbps,
        avg_active_sbs_pct=100.0 * float(np.mean(slot_active_state)),
        total_switches=total_switches,
        wake_miss_rate_pct=100.0 * wake_misses / max(sleep_cell_slots, 1),
    )
