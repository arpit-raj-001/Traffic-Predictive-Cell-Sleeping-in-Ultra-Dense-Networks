"""
Master experiment runner for IGCN Project (Group 17, Problem 2):
Traffic-Predictive Cell Sleeping in Ultra-Dense Networks.

Generates datasets, evaluates spatio-temporal traffic predictors, validates
analytical derivations against SimPy discrete-event simulations, sweeps key
system parameters (prediction horizon, lookback window, wake-up delay, traffic
load, safety margin, and Parameter Set A vs. Set B), and exports CSVs + plots.
"""

import os
import sys

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
from dataclasses import replace
from typing import List
import numpy as np
import pandas as pd

# Allow running directly as `python run_all.py` from mywork/codes/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import get_urban_dense_config, get_suburban_moderate_config, NetworkConfig
from src.traffic_generator import build_udn_topology, generate_traffic_dataset, UDNTopology
from src.analytics import (
    compute_nominal_cell_capacities,
    analytical_breakeven_sleep_time,
    analytical_single_cell_power_and_delay,
)
from src.predictor import train_and_evaluate_predictors
from src.simpy_udn import run_simpy_policy
from src.plotting import (
    plot_topology_and_traffic,
    plot_predictor_performance,
    plot_energy_efficiency_vs_load,
    plot_wakeup_delay_and_reliability,
    plot_analytical_validation_and_margin,
    plot_parameter_set_comparison,
)


def evaluate_policy_suite(
    cfg: NetworkConfig,
    topo: UDNTopology,
    test_traffic: np.ndarray,
    sbs_cap: np.ndarray,
    mbs_cap: float,
    pred_traffic: np.ndarray,
    pred_std: np.ndarray,
) -> pd.DataFrame:
    """Run all 5 policies in SimPy and return a DataFrame of SimulationMetrics."""
    ao = run_simpy_policy("AlwaysOn", cfg, topo, test_traffic, sbs_cap, mbs_cap)
    rows = [ao.__dict__]
    for pol in ("FixedThreshold", "HysteresisThreshold", "PredictiveSleep", "OracleSleep"):
        m = run_simpy_policy(
            pol,
            cfg,
            topo,
            test_traffic,
            sbs_cap,
            mbs_cap,
            pred_traffic=pred_traffic,
            pred_resid_std=pred_std,
            baseline_energy_kwh=ao.total_energy_kwh,
            baseline_sbs_energy_kwh=ao.sbs_energy_kwh,
        )
        rows.append(m.__dict__)
    return pd.DataFrame(rows)


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    results_dir = os.path.join(base_dir, "results")
    plots_dir = os.path.join(base_dir, "plots")
    report_fig_dir = os.path.abspath(os.path.join(base_dir, "..", "report", "figures"))
    out_dirs = [plots_dir, report_fig_dir]

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print("=== [1/6] Building Parameter Set A (Urban Dense) & Generating Traffic ===")
    cfg_a = get_urban_dense_config(seed=42)
    topo_a = build_udn_topology(cfg_a)
    sbs_cap_a, mbs_cap_a, _ = compute_nominal_cell_capacities(cfg_a, topo_a)
    df_a, traffic_a = generate_traffic_dataset(cfg_a, topo_a, n_days=14, peak_cell_mbps=29.0, save_dir=data_dir)
    t_min_a = analytical_breakeven_sleep_time(cfg_a)
    print(f"Set A: mean SBS cap={np.mean(sbs_cap_a):.2f} Mbps, MBS cap={mbs_cap_a:.2f} Mbps, T_min={t_min_a:.2f} s")

    print("=== [2/6] Training & Evaluating Spatio-Temporal Predictors ===")
    pred_results_a, test_slots_a = train_and_evaluate_predictors(traffic_a, topo_a, lookback_w=6, horizon_h=1, seed=42)
    pred_summary = pd.DataFrame([
        {
            "model": k,
            "rmse_mbps": v.rmse,
            "mae_mbps": v.mae,
            "nrmse_pct": v.nrmse_pct,
            "mape_pct": v.mape_pct,
            "r2": v.r2,
        }
        for k, v in pred_results_a.items()
    ])
    pred_summary.to_csv(os.path.join(results_dir, "predictor_benchmark_setA.csv"), index=False)
    print(pred_summary.to_string(index=False))

    # Sweep prediction horizon H and lookback window W
    horizon_rows: List[dict] = []
    for h in (1, 2, 4, 6, 8):
        res_h, _ = train_and_evaluate_predictors(traffic_a, topo_a, lookback_w=6, horizon_h=h, seed=42)
        for m_name, res in res_h.items():
            horizon_rows.append({"horizon_h": h, "model": m_name, "nrmse_pct": res.nrmse_pct, "mae_mbps": res.mae, "r2": res.r2})
    horizon_df = pd.DataFrame(horizon_rows)
    horizon_df.to_csv(os.path.join(results_dir, "predictor_horizon_sweep.csv"), index=False)

    window_rows: List[dict] = []
    for w in (2, 4, 6, 8, 12):
        res_w, _ = train_and_evaluate_predictors(traffic_a, topo_a, lookback_w=w, horizon_h=1, seed=42)
        for m_name, res in res_w.items():
            window_rows.append({"lookback_w": w, "model": m_name, "nrmse_pct": res.nrmse_pct, "mae_mbps": res.mae, "r2": res.r2})
    window_df = pd.DataFrame(window_rows)
    window_df.to_csv(os.path.join(results_dir, "predictor_window_sweep.csv"), index=False)

    # Best predictor for SimPy sleep scheduling
    st_mlp_res = pred_results_a["ST_MLP"]
    test_traffic_a = traffic_a[test_slots_a]
    pred_traffic_a = st_mlp_res.y_pred
    pred_std_a = st_mlp_res.val_resid_std

    print("=== [3/6] Running SimPy Simulation at Nominal Load (Set A) ===")
    nominal_a_df = evaluate_policy_suite(cfg_a, topo_a, test_traffic_a, sbs_cap_a, mbs_cap_a, pred_traffic_a, pred_std_a)
    nominal_a_df.to_csv(os.path.join(results_dir, "simpy_nominal_setA.csv"), index=False)
    print(nominal_a_df[["policy", "energy_saving_pct", "sbs_energy_saving_pct", "energy_efficiency_mbits_per_j", "mean_delay_ms", "outage_prob_pct", "total_switches"]].to_string(index=False))

    print("=== [4/6] Sweeping Traffic Scale & Wake-Up Delay tau_w ===")
    load_rows: List[pd.DataFrame] = []
    for scale in (0.5, 0.75, 1.0, 1.25, 1.45):
        cfg_s = replace(cfg_a, traffic_scale=scale)
        df_sub = evaluate_policy_suite(
            cfg_s, topo_a, test_traffic_a * scale, sbs_cap_a, mbs_cap_a,
            pred_traffic_a * scale, pred_std_a * scale,
        )
        df_sub["traffic_scale"] = scale
        load_rows.append(df_sub)
    load_df = pd.concat(load_rows, ignore_index=True)
    load_df.to_csv(os.path.join(results_dir, "simpy_load_sweep.csv"), index=False)

    wake_rows: List[pd.DataFrame] = []
    for tau_w in (5.0, 15.0, 30.0, 60.0, 90.0, 120.0):
        cfg_w = replace(cfg_a, wakeup_delay_s=tau_w)
        df_sub = evaluate_policy_suite(
            cfg_w, topo_a, test_traffic_a, sbs_cap_a, mbs_cap_a, pred_traffic_a, pred_std_a
        )
        df_sub["wakeup_delay_s"] = tau_w
        wake_rows.append(df_sub)
    wake_df = pd.concat(wake_rows, ignore_index=True)
    wake_df.to_csv(os.path.join(results_dir, "simpy_wakeup_sweep.csv"), index=False)

    print("=== [5/6] Analytical Validation & Prediction Margin Sweep ===")
    # Validate analytical single-cell expectation vs SimPy FixedThreshold across rho_th
    thresh_rows: List[dict] = []
    rho_all = test_traffic_a / sbs_cap_a[None, :]
    mean_cap_a = float(np.mean(sbs_cap_a))
    for r_th in (0.14, 0.20, 0.26, 0.32, 0.38, 0.44):
        cfg_t = replace(cfg_a, fixed_rho_th=r_th)
        ao_t = run_simpy_policy("AlwaysOn", cfg_t, topo_a, test_traffic_a, sbs_cap_a, mbs_cap_a)
        ft_t = run_simpy_policy(
            "FixedThreshold", cfg_t, topo_a, test_traffic_a, sbs_cap_a, mbs_cap_a,
            baseline_energy_kwh=ao_t.total_energy_kwh, baseline_sbs_energy_kwh=ao_t.sbs_energy_kwh,
        )
        # Estimate empirical switching rate & wake miss prob from traffic crossings + surge wakeups
        crossings = float(np.mean((rho_all[:-1] < r_th) & (rho_all[1:] >= r_th)))
        p_wake_eff = float(crossings + 0.08 * np.mean(rho_all < r_th))
        ana = analytical_single_cell_power_and_delay(
            cfg_t, rho_all.ravel(), r_th,
            p_switch_per_slot=crossings,
            p_miss_wake=p_wake_eff,
            cell_cap_mbps=mean_cap_a,
            mbs_cap_mbps=mbs_cap_a,
        )
        thresh_rows.append({
            "rho_th": r_th,
            "ana_sbs_saving_pct": ana["energy_saving_pct"],
            "sim_sbs_saving_pct": ft_t.sbs_energy_saving_pct,
            "ana_delay_ms": ana["delay_s"] * 1000.0,
            "sim_delay_ms": ft_t.mean_delay_ms,
        })
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(os.path.join(results_dir, "analytical_vs_simpy_threshold.csv"), index=False)

    margin_rows: List[dict] = []
    ao_nom = nominal_a_df[nominal_a_df["policy"] == "AlwaysOn"].iloc[0]
    for z_val in (0.0, 0.4, 0.8, 1.0, 1.3, 1.6, 2.0):
        cfg_z = replace(cfg_a, pred_safety_z=z_val)
        m_z = run_simpy_policy(
            "PredictiveSleep", cfg_z, topo_a, test_traffic_a, sbs_cap_a, mbs_cap_a,
            pred_traffic=pred_traffic_a, pred_resid_std=pred_std_a,
            baseline_energy_kwh=float(ao_nom["total_energy_kwh"]),
            baseline_sbs_energy_kwh=float(ao_nom["sbs_energy_kwh"]),
        )
        row = m_z.__dict__
        row["pred_safety_z"] = z_val
        margin_rows.append(row)
    margin_df = pd.DataFrame(margin_rows)
    margin_df.to_csv(os.path.join(results_dir, "simpy_margin_sweep.csv"), index=False)

    print("=== [6/6] Running Parameter Set B (Suburban Moderate) & Generating Plots ===")
    cfg_b = get_suburban_moderate_config(seed=107)
    topo_b = build_udn_topology(cfg_b)
    sbs_cap_b, mbs_cap_b, _ = compute_nominal_cell_capacities(cfg_b, topo_b)
    _, traffic_b = generate_traffic_dataset(cfg_b, topo_b, n_days=14, peak_cell_mbps=24.0, burst_prob=0.032, save_dir=data_dir)
    pred_results_b, test_slots_b = train_and_evaluate_predictors(traffic_b, topo_b, lookback_w=6, horizon_h=1, seed=107)
    st_mlp_b = pred_results_b["ST_MLP"]
    nominal_b_df = evaluate_policy_suite(
        cfg_b, topo_b, traffic_b[test_slots_b], sbs_cap_b, mbs_cap_b, st_mlp_b.y_pred, st_mlp_b.val_resid_std
    )
    nominal_b_df.to_csv(os.path.join(results_dir, "simpy_nominal_setB.csv"), index=False)
    print("Set B Nominal Results:")
    print(nominal_b_df[["policy", "energy_saving_pct", "sbs_energy_saving_pct", "energy_efficiency_mbits_per_j", "mean_delay_ms", "outage_prob_pct"]].to_string(index=False))

    # Generate all 6 publication-quality figures
    plot_topology_and_traffic(cfg_a, topo_a, test_traffic_a, pred_traffic_a, out_dirs)
    plot_predictor_performance(horizon_df, window_df, out_dirs)
    plot_energy_efficiency_vs_load(load_df, nominal_a_df, out_dirs)
    plot_wakeup_delay_and_reliability(wake_df, out_dirs)
    plot_analytical_validation_and_margin(thresh_df, margin_df, out_dirs)
    plot_parameter_set_comparison(nominal_a_df, nominal_b_df, out_dirs)
    print(f"All datasets, CSV metrics, and figures saved to:\n  {data_dir}\n  {results_dir}\n  {plots_dir}\n  {report_fig_dir}")


if __name__ == "__main__":
    main()
