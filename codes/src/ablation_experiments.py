"""
Comprehensive Innovation & Ablation Experiments Suite:
  1. Multi-Graph Conformal Ensemble & Online RLS vs. ST-MLP
  2. Exact MILP Optimal Benchmark vs. TP-Sleep, Conformal-TP, Q-Learning-TP & Distance-Greedy
  3. 3GPP NR Two-Timescale Multi-Level Sleep (SM1 + SM2 + SM3 vs SM3-only)
  4. UE Mobility & RRC Handover Overhead Audit
  5. PPP Stochastic Geometry Thinning Sweep
  6. Multi-Objective Pareto Frontier Extraction

Generates innovation CSV tables in `results/` and two figures (`fig7`, `fig8`)
in `plots/`, `report/figures/`, and `plots_and_figures/`.

contributors :- aadya , arpit , mardav
"""

import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import get_urban_dense_config
from .traffic_generator import build_udn_topology, generate_traffic_dataset
from .analytics import compute_nominal_cell_capacities
from .spatial_graph import build_multi_graph_bundle, compute_morans_i
from .deep_predictors import train_multigraph_conformal_predictor, run_online_rls_predictor
from .predictor import train_and_evaluate_predictors
from .milp_optimizer import solve_horizon_milp_benchmark
from .sleep_policies import (
    PolicyContext,
    DistanceAwareGreedyPolicy,
    HysteresisDwellPolicy,
    ConformalTPSleepPolicy,
    QLearningSleepPolicy,
)
from .multi_level_sleep import compute_multilevel_breakeven_times, simulate_two_timescale_multilevel_energy
from .handover_mobility import simulate_ue_mobility_handovers
from .stochastic_geometry import evaluate_ppp_thinning_sweep
from .pareto_tuner import run_pareto_hyperparameter_search
from .simpy_udn import _select_sleep_set_predictive


def _eval_schedule_fast(
    name: str,
    sched: np.ndarray,
    actual_traffic: np.ndarray,
    sbs_cap: np.ndarray,
    mbs_cap: float,
    cfg,
    topo,
) -> dict:
    """Consistent KPI evaluator for custom policy schedules & MILP comparison."""
    n_slots, n_sbs = actual_traffic.shape
    prev = np.ones(n_sbs, dtype=bool)
    ao_e_j = 0.0
    tot_e_j = 0.0
    sbs_e_j = 0.0
    delays = []
    switches = 0

    for t in range(n_slots):
        dem = actual_traffic[t]
        act = sched[t]
        switches += int(np.sum((~prev) & act))
        mbs_off = 0.0
        eff_load = np.where(act, dem, 0.0)

        for i in range(n_sbs):
            if not act[i]:
                nbrs = np.where(topo.neighbor_mask[i] & act)[0]
                off_n = 0.0
                if len(nbrs) > 0:
                    bn = max(nbrs, key=lambda n: sbs_cap[n] - eff_load[n])
                    hr = max(0.80 * sbs_cap[bn] - eff_load[bn], 0.0)
                    off_n = min(0.65 * dem[i], hr)
                    eff_load[bn] += off_n
                mbs_off += dem[i] - off_n

        for i in range(n_sbs):
            rho_ao = min(dem[i] / max(sbs_cap[i], 1.0), 0.94)
            ao_e_j += (cfg.p0_sbs_w + cfg.delta_p_sbs * cfg.p_tx_sbs_w * rho_ao) * cfg.slot_duration_s
            if act[i]:
                rho_i = min(eff_load[i] / max(sbs_cap[i], 1.0), 0.94)
                p_i = cfg.p0_sbs_w + cfg.delta_p_sbs * cfg.p_tx_sbs_w * rho_i
                sbs_e_j += p_i * cfg.slot_duration_s
                if not prev[i]:
                    sbs_e_j += cfg.e_switch_j + max(cfg.p_wake_sbs_w - cfg.p_sleep_sbs_w, 0.0) * cfg.wakeup_delay_s
                delays.append(cfg.mean_flow_size_mb / (sbs_cap[i] * (1.0 - rho_i)))
            else:
                sbs_e_j += cfg.p_sleep_sbs_w * cfg.slot_duration_s
                rho_m = min((0.20 * mbs_cap + mbs_off) / max(mbs_cap, 1.0), 0.94)
                delays.append(cfg.mean_flow_size_mb / (0.55 * mbs_cap * (1.0 - rho_m)))

        rho_mbs_ao = min((0.20 * mbs_cap) / max(mbs_cap, 1.0), 1.0)
        ao_e_j += (cfg.p0_mbs_w + cfg.delta_p_mbs * cfg.p_tx_mbs_w * rho_mbs_ao) * cfg.slot_duration_s

        rho_mbs = min((0.20 * mbs_cap + mbs_off) / max(mbs_cap, 1.0), 1.0)
        tot_e_j += (cfg.p0_mbs_w + cfg.delta_p_mbs * cfg.p_tx_mbs_w * rho_mbs) * cfg.slot_duration_s
        prev = act

    tot_e_j += sbs_e_j
    ao_sbs_kwh = (ao_e_j - n_slots * (cfg.p0_mbs_w + cfg.delta_p_mbs * cfg.p_tx_mbs_w * 0.20) * cfg.slot_duration_s) / 3.6e6
    mob = simulate_ue_mobility_handovers(sched, topo, cfg)
    ml = simulate_two_timescale_multilevel_energy(actual_traffic, sched, sbs_cap, cfg)

    return {
        "policy": name,
        "total_energy_kwh": tot_e_j / 3.6e6,
        "sbs_energy_kwh": sbs_e_j / 3.6e6,
        "total_saving_pct": 100.0 * (1.0 - tot_e_j / ao_e_j),
        "sbs_saving_sm3_pct": 100.0 * (1.0 - (sbs_e_j / 3.6e6) / ao_sbs_kwh),
        "sbs_saving_two_timescale_pct": ml["two_timescale_saving_pct"],
        "mean_delay_ms": 1000.0 * float(np.mean(delays)),
        "avg_active_sbs_pct": 100.0 * float(np.mean(sched)),
        "total_switches": switches,
        "forced_handovers": mob.forced_sleep_handovers,
        "ping_pong_ho_pct": mob.ping_pong_ratio_pct,
    }


def run_all_innovations(codes_dir: str) -> None:
    results_dir = os.path.join(codes_dir, "results")
    plots_dir = os.path.join(codes_dir, "plots")
    report_fig_dir = os.path.abspath(os.path.join(codes_dir, "..", "report", "figures"))
    story_dir = os.path.abspath(os.path.join(codes_dir, "..", "plots_and_figures"))
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    cfg = get_urban_dense_config(seed=42)
    topo = build_udn_topology(cfg)
    sbs_cap, mbs_cap, _ = compute_nominal_cell_capacities(cfg, topo)
    _, traffic = generate_traffic_dataset(cfg, topo, n_days=14, peak_cell_mbps=29.0)

    bundle = build_multi_graph_bundle(topo.dist_matrix_m, cfg.area_side_m, k_neighbors=4)
    moran_peak = compute_morans_i(traffic[960 + 52], bundle.adj_gaussian)
    print(f"[Innovation 1] Spatial Moran's I at peak slot: {moran_peak:.4f}")

    # 1. Multi-Graph Conformal Ensemble + Online RLS vs. ST-MLP
    base_preds, test_slots = train_and_evaluate_predictors(traffic, topo, lookback_w=6, horizon_h=1, seed=42)
    conf_fc, _ = train_multigraph_conformal_predictor(traffic, bundle, lookback_w=6, horizon_h=1, alpha_miscov=0.12, seed=42)
    rls_preds, rls_mape = run_online_rls_predictor(traffic, bundle, start_slot=int(test_slots[0]))

    pred_adv_df = pd.DataFrame([
        {"model": "ST_MLP (Baseline)", "rmse_mbps": base_preds["ST_MLP"].rmse, "mae_mbps": base_preds["ST_MLP"].mae,
         "mape_pct": base_preds["ST_MLP"].mape_pct, "r2": base_preds["ST_MLP"].r2, "conformal_cov_pct": np.nan},
        {"model": "Online_RLS (Adaptive)", "rmse_mbps": float(np.sqrt(np.mean((rls_preds - conf_fc.y_true) ** 2))),
         "mae_mbps": float(np.mean(np.abs(rls_preds - conf_fc.y_true))), "mape_pct": rls_mape,
         "r2": 1.0 - float(np.sum((rls_preds - conf_fc.y_true) ** 2) / np.sum((conf_fc.y_true - np.mean(conf_fc.y_true)) ** 2)),
         "conformal_cov_pct": np.nan},
        {"model": "MG_Ensemble_Conformal", "rmse_mbps": conf_fc.rmse, "mae_mbps": conf_fc.mae,
         "mape_pct": conf_fc.mape_pct, "r2": conf_fc.r2, "conformal_cov_pct": conf_fc.empirical_coverage_pct},
    ])
    pred_adv_df.to_csv(os.path.join(results_dir, "innovation_predictors.csv"), index=False)
    print("\n=== [Innovation 2] Multi-Graph Conformal & Online RLS Predictors ===")
    print(pred_adv_df.to_string(index=False))

    test_traffic = traffic[test_slots]
    n_slots, n_sbs = test_traffic.shape
    st_pred = base_preds["ST_MLP"].y_pred
    st_std = base_preds["ST_MLP"].val_resid_std

    # 2. Exact MILP Benchmark vs. Advanced Policy Suite
    milp_sol = solve_horizon_milp_benchmark(test_traffic, sbs_cap, mbs_cap, topo, cfg)
    print(f"\n[Innovation 3] Exact SciPy HiGHS MILP solved in {milp_sol.solve_time_ms_per_slot:.2f} ms/slot")

    # Build schedules for DistanceGreedy, HysteresisDwell, TP-Sleep, ConformalTP, QLearningTP
    sched_dist = np.ones((n_slots, n_sbs), dtype=bool)
    sched_dwell = np.ones((n_slots, n_sbs), dtype=bool)
    sched_tp = np.ones((n_slots, n_sbs), dtype=bool)
    sched_conf = np.ones((n_slots, n_sbs), dtype=bool)
    sched_q = np.ones((n_slots, n_sbs), dtype=bool)

    pol_dist = DistanceAwareGreedyPolicy()
    pol_dwell = HysteresisDwellPolicy(n_sbs=n_sbs, min_dwell_slots=2)
    pol_conf = ConformalTPSleepPolicy()
    pol_q = QLearningSleepPolicy(seed=42)

    for t in range(n_slots):
        obs = test_traffic[t - 1] if t > 0 else test_traffic[0]
        sched_dist[t] = pol_dist.decide(PolicyContext(t, sched_dist[t - 1] if t > 0 else np.ones(n_sbs, bool), obs, sbs_cap), topo, cfg)
        sched_dwell[t] = pol_dwell.decide(PolicyContext(t, sched_dwell[t - 1] if t > 0 else np.ones(n_sbs, bool), obs, sbs_cap), topo, cfg)
        sched_tp[t] = _select_sleep_set_predictive(st_pred[t] + cfg.pred_safety_z * st_std, sbs_cap, topo, cfg, cfg.fixed_rho_th + 0.08)
        sched_conf[t] = pol_conf.decide(PolicyContext(t, sched_conf[t - 1] if t > 0 else np.ones(n_sbs, bool), obs, sbs_cap, upper_bound_mbps=conf_fc.upper_bound[t]), topo, cfg)

        prev_q = sched_q[t - 1] if t > 0 else np.ones(n_sbs, bool)
        s_q = pol_q.decide(PolicyContext(t, prev_q, obs, sbs_cap, upper_bound_mbps=conf_fc.upper_bound[t]), topo, cfg)
        sched_q[t] = s_q
        saving_frac = 1.0 - float(np.mean(s_q))
        next_rho = float(np.mean(test_traffic[t] / sbs_cap))
        pol_q.observe_reward(saving_frac, 0, 175.0, next_rho, t)

    comp_rows = [
        _eval_schedule_fast("AlwaysOn", np.ones((n_slots, n_sbs), dtype=bool), test_traffic, sbs_cap, mbs_cap, cfg, topo),
        _eval_schedule_fast("DistanceAwareGreedy", sched_dist, test_traffic, sbs_cap, mbs_cap, cfg, topo),
        _eval_schedule_fast("HysteresisDwell(D=2)", sched_dwell, test_traffic, sbs_cap, mbs_cap, cfg, topo),
        _eval_schedule_fast("TP_Sleep_Gaussian", sched_tp, test_traffic, sbs_cap, mbs_cap, cfg, topo),
        _eval_schedule_fast("Conformal_TP_Sleep", sched_conf, test_traffic, sbs_cap, mbs_cap, cfg, topo),
        _eval_schedule_fast("QLearning_TP_Sleep", sched_q, test_traffic, sbs_cap, mbs_cap, cfg, topo),
        _eval_schedule_fast("Exact_MILP_Optimal", milp_sol.active_schedule, test_traffic, sbs_cap, mbs_cap, cfg, topo),
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(results_dir, "innovation_policies_and_milp.csv"), index=False)
    print("\n=== [Innovation 4] Policy Suite, Two-Timescale SM1-SM3, Mobility & MILP Gap ===")
    print(comp_df[["policy", "total_saving_pct", "sbs_saving_sm3_pct", "sbs_saving_two_timescale_pct", "mean_delay_ms", "forced_handovers", "ping_pong_ho_pct"]].to_string(index=False))

    t_mins = compute_multilevel_breakeven_times(cfg)
    print("\n[Innovation 5] 3GPP NR Multi-Level Break-Even T_min (s):", {k: round(v, 4) for k, v in t_mins.items()})

    # 3. PPP Stochastic Geometry & Pareto Frontier
    ppp_df = evaluate_ppp_thinning_sweep(cfg)
    ppp_df.to_csv(os.path.join(results_dir, "innovation_ppp_stochastic_geometry.csv"), index=False)
    pareto_df = run_pareto_hyperparameter_search(cfg, topo, test_traffic, st_pred, st_std, sbs_cap, mbs_cap)
    pareto_df.to_csv(os.path.join(results_dir, "innovation_pareto_frontier.csv"), index=False)

    # 4. Generate two rich innovation plots (fig7 & fig8)
    plt.rcParams.update({"font.family": "serif", "font.size": 9.2, "figure.dpi": 300, "axes.grid": True, "grid.alpha": 0.35})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    sub_p = comp_df[comp_df["policy"] != "AlwaysOn"]
    x = np.arange(len(sub_p))
    w = 0.36
    ax1.bar(x - w / 2, sub_p["sbs_saving_sm3_pct"], width=w, color="#0072B2", label="SM3 Deep Sleep Only (%)")
    ax1.bar(x + w / 2, sub_p["sbs_saving_two_timescale_pct"], width=w, color="#009E73", label="Two-Timescale (SM3 + SM1/SM2 DTX)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Dist.\nGreedy", "Hyst.\nDwell", "TP-Sleep\nGauss.", "Conformal\nTP-Sleep", "Q-Learn\nTP-Sleep", "Exact\nMILP"], fontsize=7.6)
    ax1.set_ylabel("SBS-Tier Energy Saving (%)")
    ax1.set_title("(a) Policy Optimality vs. Exact MILP & Two-Timescale DTX")
    ax1.legend(loc="upper left", fontsize=7.4)
    ax1.set_ylim(0, max(sub_p["sbs_saving_two_timescale_pct"]) * 1.24)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Forced Sleep Handovers vs. Ping-Pong Ratio
    ax2.bar(x - w / 2, sub_p["forced_handovers"], width=w, color="#D55E00", label="Forced Sleep Handovers")
    ax2_r = ax2.twinx()
    ax2_r.plot(x + w / 2, sub_p["ping_pong_ho_pct"], color="#0F2744", marker="o", lw=1.7, label="Ping-Pong HO Ratio (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Dist.\nGreedy", "Hyst.\nDwell", "TP-Sleep\nGauss.", "Conformal\nTP-Sleep", "Q-Learn\nTP-Sleep", "Exact\nMILP"], fontsize=7.6)
    ax2.set_ylabel("Forced Handovers (180 Mobile UEs)", color="#D55E00")
    ax2_r.set_ylabel("Ping-Pong Handover Ratio (%)", color="#0F2744")
    ax2.set_ylim(0, max(sub_p["forced_handovers"]) * 1.24)
    ax2_r.set_ylim(min(sub_p["ping_pong_ho_pct"]) * 0.85, max(sub_p["ping_pong_ho_pct"]) * 1.16)
    ax2.set_title("(b) UE Mobility & RRC Handover Signaling Overhead")
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.4)

    fig.tight_layout()
    for d in (plots_dir, report_fig_dir):
        fig.savefig(os.path.join(d, "fig7_milp_rl_multilevel_innovations.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(d, "fig7_milp_rl_multilevel_innovations.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Fig 8: PPP Stochastic Geometry & Pareto Frontier
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    ax1.plot(ppp_df["lambda_active_per_km2"], ppp_df["coverage_prob_pct"], color="#0072B2", marker="o", lw=1.7, label="SINR Coverage (%)")
    ax1_r = ax1.twinx()
    ax1_r.plot(ppp_df["lambda_active_per_km2"], ppp_df["network_ee_mbits_per_j"], color="#009E73", marker="s", lw=1.7, ls="--", label="Network EE (Mbits/J)")
    ax1.set_xlabel("Active SBS Density $\\lambda_{\\mathrm{act}}$ (BS/km$^2$)")
    ax1.set_ylabel("PPP Broadband SINR Coverage (%)", color="#0072B2")
    ax1_r.set_ylabel("Network Energy Efficiency (Mbits/J)", color="#009E73")
    ax1.set_ylim(min(ppp_df["coverage_prob_pct"]) - 4.0, min(max(ppp_df["coverage_prob_pct"]) + 4.0, 100.0))
    ax1.ticklabel_format(useOffset=False, axis="y")
    ax1.set_title("(a) PPP Stochastic Geometry: Density Thinning Trade-Off")
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.5)

    dom = pareto_df[~pareto_df["is_pareto"]]
    par = pareto_df[pareto_df["is_pareto"]].sort_values("mean_delay_ms")
    ax2.scatter(dom["mean_delay_ms"], dom["sbs_saving_pct"], color="#94A3B8", s=38, label="Dominated Grid Points")
    ax2.scatter(par["mean_delay_ms"], par["sbs_saving_pct"], color="#D55E00", s=65, zorder=4, label="Pareto-Optimal Frontier")
    ax2.plot(par["mean_delay_ms"], par["sbs_saving_pct"], color="#D55E00", lw=1.4, ls="--", zorder=3)
    ax2.set_xlabel("Mean User Delay (ms)")
    ax2.set_ylabel("SBS-Tier Energy Saving (%)")
    ax2.set_title("(b) Multi-Objective Pareto Tuning ($\\rho_{\\mathrm{cut}}, z_\\alpha$)")
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    for d in (plots_dir, report_fig_dir):
        fig.savefig(os.path.join(d, "fig8_mobility_ppp_pareto.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(d, "fig8_mobility_ppp_pareto.pdf"), bbox_inches="tight")
    plt.close(fig)

    if os.path.isdir(story_dir):
        shutil.copy2(os.path.join(plots_dir, "fig7_milp_rl_multilevel_innovations.png"),
                     os.path.join(story_dir, "014_milp_rl_multilevel_and_handovers.png"))
        shutil.copy2(os.path.join(plots_dir, "fig8_mobility_ppp_pareto.png"),
                     os.path.join(story_dir, "015_ppp_stochastic_geometry_and_pareto.png"))
