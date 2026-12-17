"""
Publication-quality IEEE-formatted plotting utilities for IGCN Group 17.

Saves every figure in both 300-DPI PNG (for inspection/PPT) and vector PDF
(for crisp IEEEtran LaTeX embedding).

contributors :- aadya , arpit , mardav
"""

import os
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .traffic_generator import UDNTopology
from .config import NetworkConfig


def _apply_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.38,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


POLICY_COLORS = {
    "AlwaysOn": "#4D4D4D",
    "FixedThreshold": "#D55E00",
    "HysteresisThreshold": "#E69F00",
    "PredictiveSleep": "#0072B2",
    "OracleSleep": "#009E73",
}

POLICY_MARKERS = {
    "AlwaysOn": "s",
    "FixedThreshold": "^",
    "HysteresisThreshold": "D",
    "PredictiveSleep": "o",
    "OracleSleep": "*",
}

POLICY_LABELS = {
    "AlwaysOn": "Always-On",
    "FixedThreshold": "Fixed Threshold",
    "HysteresisThreshold": "Hysteresis Threshold",
    "PredictiveSleep": "TP-Sleep (Proposed)",
    "OracleSleep": "Oracle Bound",
}


def _save_fig(fig: plt.Figure, out_dirs: List[str], stem: str) -> None:
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, f"{stem}.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(d, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_topology_and_traffic(
    cfg: NetworkConfig,
    topo: UDNTopology,
    y_true_test: np.ndarray,
    y_pred_st_mlp: np.ndarray,
    out_dirs: List[str],
) -> None:
    """Fig 1: Spatial UDN topology + 48-hour multi-zone traffic & ST_MLP prediction."""
    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    zone_palette = {
        "commercial": "#D55E00",
        "residential": "#0072B2",
        "transit": "#009E73",
        "mixed": "#CC79A7",
    }

    # Draw spatial graph edges
    n_sbs = len(topo.zones)
    for i in range(n_sbs):
        for j in range(i + 1, n_sbs):
            if topo.neighbor_mask[i, j]:
                ax1.plot(
                    [topo.sbs_positions[i, 0], topo.sbs_positions[j, 0]],
                    [topo.sbs_positions[i, 1], topo.sbs_positions[j, 1]],
                    color="#BDBDBD", lw=0.8, zorder=1,
                )

    for z_name, color in zone_palette.items():
        idxs = [i for i, z in enumerate(topo.zones) if z == z_name]
        if idxs:
            pts = topo.sbs_positions[idxs]
            ax1.scatter(pts[:, 0], pts[:, 1], s=75, c=color, edgecolors="k", lw=0.7,
                        label=f"SBS ({z_name.title()})", zorder=3)
            for idx in idxs:
                ax1.annotate(f"S{idx}", (topo.sbs_positions[idx, 0] + 14, topo.sbs_positions[idx, 1] + 12),
                             fontsize=7.2, color="#222222")

    ax1.scatter([topo.mbs_position[0]], [topo.mbs_position[1]], s=180, marker="^",
                c="#000000", label="Umbrella MBS", zorder=4)
    ax1.set_xlim(0, cfg.area_side_m)
    ax1.set_ylim(0, cfg.area_side_m * 1.16)
    ax1.set_xlabel("X Coordinate (m)")
    ax1.set_ylabel("Y Coordinate (m)")
    ax1.set_title("(a) UDN Spatial Topology & Neighbor Graph")
    ax1.legend(loc="upper center", frameon=True, ncol=3, fontsize=6.9)

    # Panel (b): 48-hour forecast vs actual on representative commercial & residential SBS
    comm_idx = topo.zones.index("commercial")
    res_idx = topo.zones.index("residential")
    hours = np.arange(min(192, y_true_test.shape[0])) * (cfg.slot_duration_s / 3600.0)
    n_pts = len(hours)

    ax2.plot(hours, y_true_test[:n_pts, comm_idx], color="#D55E00", lw=1.6, label="Commercial Actual")
    ax2.plot(hours, y_pred_st_mlp[:n_pts, comm_idx], color="#D55E00", lw=1.2, ls="--", label="Commercial ST-MLP")
    ax2.plot(hours, y_true_test[:n_pts, res_idx], color="#0072B2", lw=1.6, label="Residential Actual")
    ax2.plot(hours, y_pred_st_mlp[:n_pts, res_idx], color="#0072B2", lw=1.2, ls="--", label="Residential ST-MLP")
    ax2.set_xlabel("Test Elapsed Time (hours)")
    ax2.set_ylabel("Cell Traffic Demand (Mbps)")
    ax2.set_title("(b) 48-Hour Traffic Dynamics & ST-MLP Forecast")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig1_topology_and_traffic")


def plot_predictor_performance(
    horizon_df: pd.DataFrame,
    window_df: pd.DataFrame,
    out_dirs: List[str],
) -> None:
    """Fig 2: Prediction error vs Horizon H and Lookback Window W."""
    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    model_styles = {
        "SeasonalNaive": ("#7F7F7F", "s", ":"),
        "RidgeAR": ("#E69F00", "^", "-."),
        "T_MLP": ("#D55E00", "D", "--"),
        "ST_MLP": ("#0072B2", "o", "-"),
        "ST_HGBR": ("#009E73", "v", "-"),
    }
    model_names = {
        "SeasonalNaive": "Seasonal Naive",
        "RidgeAR": "Ridge AR (Temporal)",
        "T_MLP": "MLP (Temporal-Only)",
        "ST_MLP": "ST-MLP (Graph + Lags)",
        "ST_HGBR": "ST-HGBR (Graph + Lags)",
    }

    for m, (col, mk, ls) in model_styles.items():
        sub = horizon_df[horizon_df["model"] == m].sort_values("horizon_h")
        ax1.plot(sub["horizon_h"] * 15, sub["nrmse_pct"], color=col, marker=mk, ls=ls,
                 lw=1.6, ms=5.5, label=model_names[m])

    ax1.set_xlabel("Prediction Horizon (minutes)")
    ax1.set_ylabel("Normalized RMSE (%)")
    ax1.set_title("(a) Forecast Error vs. Prediction Horizon")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.5)

    for m in ("RidgeAR", "T_MLP", "ST_MLP", "ST_HGBR"):
        col, mk, ls = model_styles[m]
        sub = window_df[window_df["model"] == m].sort_values("lookback_w")
        ax2.plot(sub["lookback_w"], sub["nrmse_pct"], color=col, marker=mk, ls=ls,
                 lw=1.6, ms=5.5, label=model_names[m])

    ax2.set_xlabel("Lookback Window Length W (15-min slots)")
    ax2.set_ylabel("Normalized RMSE (%)")
    ax2.set_title("(b) Spatial-Graph Ablation vs. Lookback Window")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig2_predictor_performance")


def plot_energy_efficiency_vs_load(
    load_df: pd.DataFrame,
    nominal_df: pd.DataFrame,
    out_dirs: List[str],
) -> None:
    """Fig 3: Energy efficiency vs traffic scale & energy savings breakdown at nominal load."""
    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    policies = ["AlwaysOn", "FixedThreshold", "HysteresisThreshold", "PredictiveSleep", "OracleSleep"]
    for p in policies:
        sub = load_df[load_df["policy"] == p].sort_values("traffic_scale")
        ax1.plot(sub["traffic_scale"], sub["energy_efficiency_mbits_per_j"],
                 color=POLICY_COLORS[p], marker=POLICY_MARKERS[p], lw=1.7, ms=5.5,
                 label=POLICY_LABELS[p])

    ax1.set_xlabel("Traffic Demand Scale Factor ($\\kappa$)")
    ax1.set_ylabel("Network Energy Efficiency (Mbits/J)")
    ax1.set_title("(a) Energy Efficiency vs. Traffic Load Intensity")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Bar chart at nominal load (kappa = 1.0)
    bar_policies = ["FixedThreshold", "HysteresisThreshold", "PredictiveSleep", "OracleSleep"]
    sub_nom = nominal_df.set_index("policy").loc[bar_policies]
    x = np.arange(len(bar_policies))
    w = 0.35
    b1 = ax2.bar(x - w / 2, sub_nom["sbs_energy_saving_pct"], width=w, color="#0072B2", label="SBS-Tier Saving (%)")
    b2 = ax2.bar(x + w / 2, sub_nom["energy_saving_pct"], width=w, color="#009E73", label="Total HetNet Saving (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Fixed\nThresh.", "Hysteresis\nThresh.", "TP-Sleep\n(Proposed)", "Oracle\nBound"], fontsize=8.0)
    ax2.set_ylabel("Energy Savings vs. Always-On (%)")
    ax2.set_title("(b) Energy Savings Breakdown at Nominal Load ($\\kappa=1.0$)")
    ax2.set_ylim(0, max(sub_nom["sbs_energy_saving_pct"]) * 1.22)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 0.8),
                         ha="center", va="bottom", fontsize=7.3)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig3_energy_efficiency_vs_load")


def plot_wakeup_delay_and_reliability(
    wake_df: pd.DataFrame,
    out_dirs: List[str],
) -> None:
    """Fig 4: Mean Delay and Outage Probability vs Wake-Up Delay tau_w."""
    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    policies = ["AlwaysOn", "FixedThreshold", "HysteresisThreshold", "PredictiveSleep", "OracleSleep"]
    for p in policies:
        sub = wake_df[wake_df["policy"] == p].sort_values("wakeup_delay_s")
        ax1.plot(sub["wakeup_delay_s"], sub["mean_delay_ms"],
                 color=POLICY_COLORS[p], marker=POLICY_MARKERS[p], lw=1.7, ms=5.5,
                 label=POLICY_LABELS[p])
        ax2.plot(sub["wakeup_delay_s"], sub["outage_prob_pct"],
                 color=POLICY_COLORS[p], marker=POLICY_MARKERS[p], lw=1.7, ms=5.5,
                 label=POLICY_LABELS[p])

    ax1.set_xlabel("BS Hardware Wake-Up Delay $\\tau_w$ (s)")
    ax1.set_ylabel("Mean User Flow Delay (ms)")
    ax1.set_title("(a) Mean User Delay vs. Wake-Up Latency")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.6)

    ax2.set_xlabel("BS Hardware Wake-Up Delay $\\tau_w$ (s)")
    ax2.set_ylabel("QoS Outage / Violation Probability (%)")
    ax2.set_title("(b) Reliability Degradation vs. Wake-Up Latency")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig4_wakeup_delay_reliability")


def plot_analytical_validation_and_margin(
    thresh_df: pd.DataFrame,
    margin_df: pd.DataFrame,
    out_dirs: List[str],
) -> None:
    """Fig 5: Analytical vs SimPy validation across threshold & safety margin trade-off."""
    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    sub = thresh_df.sort_values("rho_th")
    ax1.plot(sub["rho_th"], sub["ana_sbs_saving_pct"], color="#0072B2", lw=1.8, ls="-",
             label="Analytical SBS Saving (%)")
    ax1.scatter(sub["rho_th"], sub["sim_sbs_saving_pct"], color="#0072B2", marker="o", s=45,
                zorder=4, label="SimPy SBS Saving (%)")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(sub["rho_th"], sub["ana_delay_ms"], color="#D55E00", lw=1.6, ls="--",
               label="Analytical Mean Delay (ms)")
    ax1_r.scatter(sub["rho_th"], sub["sim_delay_ms"], color="#D55E00", marker="^", s=45,
                  zorder=4, label="SimPy Mean Delay (ms)")

    ax1.set_xlabel("Normalized Load Sleep Threshold $\\rho_{\\mathrm{th}}$")
    ax1.set_ylabel("SBS Energy Saving (%)", color="#0072B2")
    ax1_r.set_ylabel("Mean User Delay (ms)", color="#D55E00")
    ax1.set_title("(a) Analytical Model vs. SimPy Simulation")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=7.2)

    # Panel (b): Prediction Uncertainty Margin z_alpha sweep
    msub = margin_df.sort_values("pred_safety_z")
    ax2.plot(msub["pred_safety_z"], msub["sbs_energy_saving_pct"], color="#0072B2", marker="o",
             lw=1.7, label="SBS Energy Saving (%)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(msub["pred_safety_z"], msub["outage_prob_pct"], color="#D55E00", marker="s",
               lw=1.7, ls="--", label="Outage Probability (%)")

    ax2.set_xlabel("Uncertainty Safety Margin $z_\\alpha$ ($\\hat{R} + z_\\alpha\\hat{\\sigma}$)")
    ax2.set_ylabel("SBS Energy Saving (%)", color="#0072B2")
    ax2_r.set_ylabel("Outage Probability (%)", color="#D55E00")
    ax2.set_title("(b) Energy-Reliability Trade-Off vs. Safety Margin $z_\\alpha$")

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="center right", frameon=True, fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig5_analytical_validation_and_margin")


def plot_parameter_set_comparison(
    set_a_df: pd.DataFrame,
    set_b_df: pd.DataFrame,
    out_dirs: List[str],
) -> None:
    """Fig 6: Parameter Set A (Urban Dense) vs Set B (Suburban Moderate) comparison."""
    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    policies = ["AlwaysOn", "FixedThreshold", "HysteresisThreshold", "PredictiveSleep", "OracleSleep"]
    a_idx = set_a_df.set_index("policy").loc[policies]
    b_idx = set_b_df.set_index("policy").loc[policies]

    x = np.arange(len(policies))
    w = 0.35
    ax1.bar(x - w / 2, a_idx["energy_efficiency_mbits_per_j"], width=w, color="#0072B2",
            label="Set A: Urban Dense (16 SBS, 20 MHz)")
    ax1.bar(x + w / 2, b_idx["energy_efficiency_mbits_per_j"], width=w, color="#E69F00",
            label="Set B: Suburban Mod. (12 SBS, 15 MHz)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Always\nOn", "Fixed\nThresh.", "Hyst.\nThresh.", "TP-Sleep\n(Prop.)", "Oracle\nBound"], fontsize=7.8)
    ax1.set_ylabel("Energy Efficiency (Mbits/J)")
    ax1.set_ylim(0, max(a_idx["energy_efficiency_mbits_per_j"].max(), b_idx["energy_efficiency_mbits_per_j"].max()) * 1.24)
    ax1.set_title("(a) Energy Efficiency Across Deployment Scenarios")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.4)

    # Panel (b): Energy Saving vs Mean Delay Trade-Off (Pareto View)
    for df_s, tag, mk_fill in [(a_idx, "Set A", "full"), (b_idx, "Set B", "none")]:
        for p in policies:
            if p == "AlwaysOn":
                continue
            row = df_s.loc[p]
            fc = POLICY_COLORS[p] if mk_fill == "full" else "white"
            ax2.scatter(
                row["mean_delay_ms"], row["sbs_energy_saving_pct"],
                s=95, marker=POLICY_MARKERS[p], facecolors=fc,
                edgecolors=POLICY_COLORS[p], linewidths=1.7,
                label=f"{POLICY_LABELS[p]} ({tag})",
            )

    ax2.set_xlabel("Mean User Flow Delay (ms)")
    ax2.set_ylabel("SBS-Tier Energy Saving (%)")
    ax2.set_title("(b) Energy Saving vs. Latency Trade-Off (Set A vs. Set B)")
    ax2.legend(loc="lower right", frameon=True, fontsize=6.6, ncol=2)

    fig.tight_layout()
    _save_fig(fig, out_dirs, "fig6_param_set_comparison")
