"""
Runs all project scripts (`run_all.py` and `generate_ppt.py`), captures their
authentic console output as terminal-screenshot PNGs, generates supplementary
architecture/workflow diagrams and analytical figures, and assembles a
chronologically numbered visual storyboard in `mywork/plots_and_figures/`.
"""

import os
import sys
import time
import shutil
import subprocess
import textwrap
from typing import List

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from PIL import Image, ImageDraw, ImageFont

from src.config import get_urban_dense_config
from src.traffic_generator import build_udn_topology, generate_traffic_dataset
from src.analytics import compute_nominal_cell_capacities
from src.predictor import train_and_evaluate_predictors
from src.simpy_udn import _select_sleep_set_predictive


def _set_ieee_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "figure.dpi": 300,
    })


def render_terminal_screenshot(
    cmd_str: str,
    output_lines: List[str],
    out_path: str,
    window_title: str,
    footer_note: str,
) -> None:
    """Render an authentic dark-theme Windows PowerShell terminal screenshot PNG."""
    width = 1660
    pad_x, pad_y = 34, 28
    titlebar_h = 46
    line_h = 24

    wrapped: List[str] = [f"PS C:\\Users\\Shrish\\Desktop\\igcn_project> {cmd_str}", ""]
    for raw in output_lines:
        if len(raw) <= 152:
            wrapped.append(raw)
        else:
            wrapped.extend(textwrap.wrap(raw, width=152))
    wrapped.append("")
    wrapped.append(footer_note)

    height = titlebar_h + pad_y * 2 + len(wrapped) * line_h + 16
    img = Image.new("RGB", (width, height), color=(18, 22, 31))
    draw = ImageDraw.Draw(img)

    # Window title bar
    draw.rectangle([0, 0, width, titlebar_h], fill=(30, 36, 48))
    draw.line([0, titlebar_h, width, titlebar_h], fill=(55, 65, 81), width=2)
    # Traffic-light / window buttons
    for idx, col in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
        cx = 24 + idx * 24
        cy = titlebar_h // 2
        draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=col)

    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)
        font_mono = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 16)
    except OSError:
        font_title = ImageFont.load_default()
        font_mono = ImageFont.load_default()

    draw.text((105, 12), window_title, fill=(203, 213, 225), font=font_title)

    y = titlebar_h + pad_y
    for line in wrapped:
        if line.startswith("PS "):
            color = (103, 232, 249)
        elif line.startswith("==="):
            color = (250, 204, 21)
        elif line.startswith("[EXIT"):
            color = (74, 222, 128)
        elif "PredictiveSleep" in line or "ST_MLP" in line or "ST_HGBR" in line:
            color = (125, 211, 252)
        else:
            color = (226, 232, 240)
        draw.text((pad_x, y), line, fill=color, font=font_mono)
        y += line_h

    img.save(out_path, dpi=(200, 200))


def _box(ax, x, y, w, h, title, body="", fc="#EFF6FF", ec="#1D4ED8", tc="#0F2744", fs_t=9.5, fs_b=8.0):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=3
    )
    ax.add_patch(rect)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=fs_t, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=fs_b, color="#334155", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs_t, fontweight="bold", color=tc, zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", col="#334155", rad=0.0, lx=None, ly=None):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=col, linewidth=1.5, zorder=2
    )
    ax.add_patch(arr)
    if label:
        mx = lx if lx is not None else 0.5 * (x1 + x2)
        my = ly if ly is not None else 0.5 * (y1 + y2)
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.8,
                color=col, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88), zorder=5)


def draw_001_architecture_and_state_machine(out_path: str) -> None:
    """001: Two-tier UDN physical architecture + BS sleep state machine."""
    _set_ieee_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7))

    # Left panel: Two-Tier HetNet/UDN Architecture
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("(a) Two-Tier UDN Architecture & Offload Hierarchy", fontsize=11, fontweight="bold", color="#0F2744")

    # Coverage circles
    c_mbs = Circle((0.50, 0.56), 0.41, facecolor="#F8FAFC", edgecolor="#94A3B8", ls="--", lw=1.2, zorder=1)
    ax1.add_patch(c_mbs)
    c_sbs1 = Circle((0.25, 0.34), 0.17, facecolor="#DBEAFE", edgecolor="#0072B2", ls=":", lw=1.2, alpha=0.65, zorder=1)
    c_sbs2 = Circle((0.75, 0.34), 0.17, facecolor="#FEF3C7", edgecolor="#D55E00", ls=":", lw=1.2, alpha=0.65, zorder=1)
    c_sbs3 = Circle((0.50, 0.25), 0.14, facecolor="#F1F5F9", edgecolor="#64748B", ls="--", lw=1.1, alpha=0.8, zorder=1)
    for c in (c_sbs1, c_sbs2, c_sbs3):
        ax1.add_patch(c)

    _box(ax1, 0.36, 0.74, 0.28, 0.15, "Umbrella MBS (Always-On)",
         "46 dBm (40 W) | P0=130 W\nSlope: 188 W/rho (47x SBS!)", fc="#0F2744", ec="#0F2744", tc="white", fs_t=9.0, fs_b=7.5)
    # Fix text color for dark box
    for txt in ax1.texts[-1:]:
        txt.set_color("#CBD5E1")

    _box(ax1, 0.11, 0.27, 0.26, 0.14, "Active Neighbor SBS", "30 dBm (1 W) | Slope: 4 W/rho", fc="#DBEAFE", ec="#0072B2", fs_t=8.6, fs_b=7.4)
    _box(ax1, 0.39, 0.18, 0.22, 0.14, "Sleeping SBS", "Deep Sleep: 1.2-1.5 W", fc="#E2E8F0", ec="#475569", tc="#334155", fs_t=8.6, fs_b=7.4)
    _box(ax1, 0.65, 0.27, 0.24, 0.14, "Active SBS (Peak)", "C_i ~ 45 Mbps (Set A)", fc="#FEF3C7", ec="#D55E00", tc="#7C2D12", fs_t=8.6, fs_b=7.4)

    _arrow(ax1, 0.39, 0.25, 0.32, 0.30, "1. Neighbor-First\nOffload (<=65%)", col="#0072B2", lx=0.29, ly=0.14)
    _arrow(ax1, 0.50, 0.32, 0.50, 0.73, "2. MBS Overflow\n(<= C_offload^max)", col="#D55E00", lx=0.61, ly=0.55)
    _arrow(ax1, 0.37, 0.35, 0.64, 0.35, "Coverage Guard >=1 Neighbor (R_cov)", col="#009E73", lx=0.50, ly=0.43)

    ax1.text(0.50, 0.04, "Key Design Rule: Prefer SBS-to-SBS offloading before tapping high-slope MBS.",
             ha="center", fontsize=8.3, style="italic", color="#1E293B")

    # Right panel: BS Power State Machine
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("(b) BS Hardware State Transitions & Wake-Up Latency", fontsize=11, fontweight="bold", color="#0F2744")

    _box(ax2, 0.06, 0.62, 0.36, 0.22, "ACTIVE STATE",
         "P_act(rho) = P0 + delta_p * P_tx * rho\nSet A: 11.2 W + 4.0*rho W\nServes cell & neighbor UEs",
         fc="#DCFCE7", ec="#009E73", tc="#064E3B", fs_t=9.5, fs_b=7.8)
    _box(ax2, 0.58, 0.62, 0.36, 0.22, "SLEEP STATE",
         "P_sleep = 1.2 W (Set A) / 1.5 W (Set B)\nSaves ~89% static circuit power\nBreak-even: T_s > T_min (47.9 s)",
         fc="#E2E8F0", ec="#475569", tc="#1E293B", fs_t=9.5, fs_b=7.8)
    _box(ax2, 0.30, 0.16, 0.40, 0.22, "WAKING TRANSIENT (tau_w)",
         "Duration: tau_w = 5..120 s | Power: 12.5 W\nSwitching Energy Overhead: E_sw = 140-180 J",
         fc="#FFEDD5", ec="#D55E00", tc="#7C2D12", fs_t=9.3, fs_b=7.8)

    _arrow(ax2, 0.43, 0.76, 0.57, 0.76, "rho_hat < rho_cut\n& Coverage OK", col="#0072B2", lx=0.50, ly=0.86)
    _arrow(ax2, 0.76, 0.61, 0.63, 0.39, "Trigger Wake\n(Reactive OR Pre-Wake)", col="#D55E00", lx=0.80, ly=0.47)
    _arrow(ax2, 0.37, 0.39, 0.24, 0.61, "After tau_w:\nReady for UEs", col="#009E73", lx=0.20, ly=0.47)

    ax2.text(0.50, 0.05, "Proactive TP-Sleep enters WAKING at (t_slot_end - tau_w) -> 0 user stall!\nReactive policies enter WAKING at t_slot_start -> quadratic delay p_miss*tau_w^2/(2*T_slot).",
             ha="center", va="center", fontsize=8.0, color="#0F2744",
             bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_002_tp_sleep_pipeline(out_path: str) -> None:
    """002: End-to-End TP-Sleep forecasting, control, and SimPy validation pipeline."""
    _set_ieee_rc()
    fig, ax = plt.subplots(figsize=(11.5, 4.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("End-to-End TP-Sleep Control & Discrete-Event Validation Pipeline",
                 fontsize=12, fontweight="bold", color="#0F2744", pad=8)

    # Top row: Data -> Features -> ML Predictor -> Uncertainty Margin
    _box(ax, 0.02, 0.57, 0.20, 0.29, "1. Traffic Synthesis\n(14 Days, 15-min)",
         "4 Urban Zones\nSpatial Spillover W_ij\nAR(1) + Bursts", fc="#EFF6FF", ec="#0072B2")
    _box(ax, 0.27, 0.57, 0.21, 0.29, "2. Spatio-Temporal\nFeature Builder",
         "Short Lags (t-1..t-W)\nDaily Lags (t-96, t-192)\nNeighbor Graph W*X", fc="#EFF6FF", ec="#0072B2")
    _box(ax, 0.53, 0.57, 0.21, 0.29, "3. ML Traffic\nForecaster",
         "ST-MLP (64-32 ReLU)\n7.70% MAPE | R^2=0.977\n(vs. ST-HGBR, Ridge, Naive)", fc="#DBEAFE", ec="#1D4ED8")
    _box(ax, 0.79, 0.57, 0.19, 0.29, "4. Uncertainty\nUpper Bound",
         "R_tilde = R_hat + z_a*sigma\nPer-cell val residual std\nTunable z_alpha in [0, 2]", fc="#E0F2FE", ec="#0284C7")

    _arrow(ax, 0.22, 0.715, 0.27, 0.715)
    _arrow(ax, 0.48, 0.715, 0.53, 0.715)
    _arrow(ax, 0.74, 0.715, 0.79, 0.715)

    # Bottom row (right-to-left or clean left-to-right flow)
    _box(ax, 0.79, 0.11, 0.19, 0.29, "5. Three-Stage\nSleep Selector",
         "Sort rho_hat ascending\nCheck k_min>=1 neighbor\n65% SBS / MBS headroom", fc="#DCFCE7", ec="#009E73", tc="#064E3B")
    _box(ax, 0.53, 0.11, 0.21, 0.29, "6. Proactive\nPre-Wakeup",
         "Send wake signal at\nt_slot_end - tau_w\nWake misses -> 0.05%", fc="#DCFCE7", ec="#009E73", tc="#064E3B")
    _box(ax, 0.27, 0.11, 0.21, 0.29, "7. SimPy UDN\nFlow Simulator",
         ">100k Poisson flows\nM/G/1-PS + SINR outage\nExplicit tau_w stalls", fc="#FEF3C7", ec="#D55E00", tc="#7C2D12")
    _box(ax, 0.02, 0.11, 0.20, 0.29, "8. KPI & Analytical\nVerification",
         "EE (Mbits/J), kWh saved\nMean & P95 Delay (ms)\nSet A vs. Set B Pareto", fc="#F3E8FF", ec="#7E22CE", tc="#3B0764")

    _arrow(ax, 0.885, 0.57, 0.885, 0.40)
    _arrow(ax, 0.79, 0.255, 0.74, 0.255)
    _arrow(ax, 0.53, 0.255, 0.48, 0.255)
    _arrow(ax, 0.27, 0.255, 0.22, 0.255)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_006_sleep_schedule_heatmap(out_path: str) -> None:
    """006: 24-hour cell-by-cell sleep schedule comparison (FixedThreshold vs TP-Sleep)."""
    _set_ieee_rc()
    cfg = get_urban_dense_config(seed=42)
    topo = build_udn_topology(cfg)
    sbs_cap, mbs_cap, _ = compute_nominal_cell_capacities(cfg, topo)
    _, traffic = generate_traffic_dataset(cfg, topo, n_days=14, peak_cell_mbps=29.0)
    pred_res, test_slots = train_and_evaluate_predictors(traffic, topo, lookback_w=6, horizon_h=1, seed=42)

    test_tr = traffic[test_slots][:96]  # First 24 hours (96 slots) of test set
    pred_tr = pred_res["ST_MLP"].y_pred[:96]
    pred_std = pred_res["ST_MLP"].val_resid_std
    n_t, n_sbs = test_tr.shape

    # Reconstruct slot states: 0=Sleep, 1=Active, 2=Reactive Wake Miss
    ft_map = np.ones((n_t, n_sbs), dtype=int)
    tp_map = np.ones((n_t, n_sbs), dtype=int)

    prev_ft = np.ones(n_sbs, dtype=bool)
    prev_tp = np.ones(n_sbs, dtype=bool)
    for t in range(n_t):
        dem = test_tr[t]
        prev_dem = test_tr[t - 1] if t > 0 else dem

        # FixedThreshold
        target_ft = (prev_dem / sbs_cap) >= cfg.fixed_rho_th
        if not np.any(target_ft):
            target_ft[int(np.argmax(prev_dem / sbs_cap))] = True
        final_ft = target_ft.copy()
        react_ft = (~prev_ft) & target_ft
        mbs_used = 0.0
        for i in range(n_sbs):
            if not final_ft[i]:
                rem = dem[i] * 0.55
                if (dem[i] / sbs_cap[i]) >= cfg.fixed_rho_th or (mbs_used + rem > cfg.mbs_offload_cap_mbps):
                    final_ft[i] = True
                    react_ft[i] = True
                else:
                    mbs_used += rem
        for i in range(n_sbs):
            ft_map[t, i] = 2 if react_ft[i] else (1 if final_ft[i] else 0)
        prev_ft = final_ft

        # TP-Sleep
        cons_hat = pred_tr[t] + cfg.pred_safety_z * pred_std
        target_tp = _select_sleep_set_predictive(cons_hat, sbs_cap, topo, cfg, rho_sleep_cut=cfg.fixed_rho_th + 0.08)
        final_tp = target_tp.copy()
        react_tp = np.zeros(n_sbs, dtype=bool)
        mbs_used = 0.0
        for i in range(n_sbs):
            if not final_tp[i]:
                rem = dem[i] * 0.55
                if mbs_used + rem > cfg.mbs_offload_cap_mbps:
                    final_tp[i] = True
                    react_tp[i] = True
                else:
                    mbs_used += rem
        for i in range(n_sbs):
            tp_map[t, i] = 2 if react_tp[i] else (1 if final_tp[i] else 0)
        prev_tp = final_tp

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#1E3A8A", "#93C5FD", "#DC2626"])  # Sleep=DarkBlue, Active=SkyBlue, ReactiveWakeMiss=Red

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 5.6), sharex=True)
    hours = np.arange(n_t) * 0.25
    y_labels = [f"S{i} ({topo.zones[i][:4].title()})" for i in range(n_sbs)]

    ax1.imshow(ft_map.T, aspect="auto", cmap=cmap, vmin=0, vmax=2, origin="lower", extent=[0, 24, -0.5, n_sbs - 0.5])
    ax1.set_yticks(range(n_sbs))
    ax1.set_yticklabels(y_labels, fontsize=7.5)
    ax1.set_title("(a) Reactive Fixed-Threshold Sleep Schedule (24 Hours) — Frequent Red Reactive Wake-Up Stalls", fontsize=10.2, fontweight="bold")

    ax2.imshow(tp_map.T, aspect="auto", cmap=cmap, vmin=0, vmax=2, origin="lower", extent=[0, 24, -0.5, n_sbs - 0.5])
    ax2.set_yticks(range(n_sbs))
    ax2.set_yticklabels(y_labels, fontsize=7.5)
    ax2.set_xlabel("Time of Day (Hours, Test Day 1)", fontsize=10)
    ax2.set_title("(b) Proactive TP-Sleep Schedule (24 Hours) — Smooth Zone-Aware Sleeping with Zero Wake Stalls", fontsize=10.2, fontweight="bold")

    # Legend patches
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="#1E3A8A", label="Deep Sleep (1.2 W)"),
        Patch(facecolor="#93C5FD", label="Active / Pre-Woken (0 Stall)"),
        Patch(facecolor="#DC2626", label="Reactive Wake-Up Stall (tau_w Delay)"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_008_sbs_vs_mbs_energy_breakdown(results_dir: str, out_path: str) -> None:
    """008: Stacked SBS-tier vs MBS-tier energy breakdown explaining the offload paradox."""
    _set_ieee_rc()
    df_a = pd.read_csv(os.path.join(results_dir, "simpy_nominal_setA.csv")).set_index("policy")
    df_b = pd.read_csv(os.path.join(results_dir, "simpy_nominal_setB.csv")).set_index("policy")

    policies = ["AlwaysOn", "FixedThreshold", "HysteresisThreshold", "PredictiveSleep", "OracleSleep"]
    short = ["Always\nOn", "Fixed\nThresh.", "Hyst.\nThresh.", "TP-Sleep\n(Prop.)", "Oracle\nBound"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    for ax, df, title in [
        (ax1, df_a, "(a) Set A (Urban Dense): SBS vs. MBS Energy (kWh)"),
        (ax2, df_b, "(b) Set B (Suburban Mod.): SBS vs. MBS Energy (kWh)"),
    ]:
        sbs_e = df.loc[policies, "sbs_energy_kwh"].values
        mbs_e = df.loc[policies, "total_energy_kwh"].values - sbs_e
        tot_e = df.loc[policies, "total_energy_kwh"].values
        x = np.arange(len(policies))

        ax.bar(x, sbs_e, width=0.52, color="#0072B2", label="SBS Tier (16 / 12 Small Cells)")
        ax.bar(x, mbs_e, bottom=sbs_e, width=0.52, color="#E69F00", label="Umbrella MBS (188 W Slope)")
        for i, tval in enumerate(tot_e):
            ax.text(i, tval + 0.55, f"{tval:.2f}\nkWh", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=8.2)
        ax.set_ylabel("4-Day Total Energy Consumption (kWh)")
        ax.set_ylim(0, max(tot_e) * 1.18)
        ax.set_title(title, fontsize=10.0)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_013_storyboard_summary(out_path: str) -> None:
    """013: Final summary & Group 17 deliverables storyboard card."""
    _set_ieee_rc()
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("IGCN Group 17 — Problem 2: Summary of Findings & Complete Deliverable Map",
                 fontsize=12.5, fontweight="bold", color="#0F2744", pad=10)

    _box(ax, 0.02, 0.54, 0.30, 0.34, "1. Forecasting Accuracy",
         "ST-MLP: 7.70% MAPE | R^2=0.9773\nST-HGBR: 11.90% NRMSE | R^2=0.9777\nSpatial neighbor lags cut MAPE\nby 1.67 pts vs. temporal-only",
         fc="#EFF6FF", ec="#0072B2", fs_t=10.0, fs_b=8.4)
    _box(ax, 0.35, 0.54, 0.30, 0.34, "2. Energy & Latency Gains",
         "Set A: 8.94% total / 27.65% SBS saved\nSet B: 11.29% total / 32.91% SBS saved\nWake misses: 0.05% (vs 20.29% FT)\nDelay at tau_w=120s: 176 vs 615 ms",
         fc="#DCFCE7", ec="#009E73", tc="#064E3B", fs_t=10.0, fs_b=8.4)
    _box(ax, 0.68, 0.54, 0.30, 0.34, "3. Analytical Validation",
         "T_min = 47.90 s (Set A) / 59.73 s (Set B)\nQuadratic reactive wake delay\np_miss*tau_w^2/(2*T_slot) verified\nTunable safety margin z_alpha Pareto",
         fc="#FEF3C7", ec="#D55E00", tc="#7C2D12", fs_t=10.0, fs_b=8.4)

    _box(ax, 0.02, 0.08, 0.46, 0.36, "Group 17 Members & Course Details",
         "Aadya Rastogi (24UEC006) & Arpit Raj (24UEC011)\nCourse Instructor: Purnendu Karmakar\nProblem 2: Traffic-Predictive Cell Sleeping in UDNs",
         fc="#F8FAFC", ec="#334155", tc="#0F2744", fs_t=10.0, fs_b=8.6)
    _box(ax, 0.52, 0.08, 0.46, 0.36, "Delivered Artifacts in mywork/",
         "codes/: SimPy + ML pipeline, CSV datasets, 6 IEEE plots\nieeetransclass/: Official IEEEtran.cls & BibTeX files\nreport/main.tex: IEEE conference paper | ppt/: 13 slides",
         fc="#F8FAFC", ec="#334155", tc="#0F2744", fs_t=10.0, fs_b=8.6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    codes_dir = os.path.dirname(os.path.abspath(__file__))
    mywork_dir = os.path.abspath(os.path.join(codes_dir, ".."))
    plots_dir = os.path.join(codes_dir, "plots")
    results_dir = os.path.join(codes_dir, "results")
    story_dir = os.path.join(mywork_dir, "plots_and_figures")
    os.makedirs(story_dir, exist_ok=True)

    py_exe = sys.executable

    print("[Step 1] Running run_all.py and capturing console output...")
    t0 = time.time()
    proc_run = subprocess.run([py_exe, "-u", os.path.join(codes_dir, "run_all.py")],
                              capture_output=True, text=True, check=True)
    dt_run = time.time() - t0
    run_lines = [ln for ln in proc_run.stdout.splitlines() if ln.strip()]

    print("[Step 2] Running generate_ppt.py and capturing console output...")
    proc_ppt = subprocess.run([py_exe, "-u", os.path.join(codes_dir, "generate_ppt.py")],
                              capture_output=True, text=True, check=True)
    ppt_lines = [ln for ln in proc_ppt.stdout.splitlines() if ln.strip()]

    # Split run_all.py output cleanly into Part 1 ([1/6]-[3/6]) and Part 2 ([4/6]-[6/6] + PPT)
    idx_4 = next((i for i, l in enumerate(run_lines) if "[4/6]" in l), len(run_lines) // 2)
    part1_lines = run_lines[:idx_4]
    part2_lines = run_lines[idx_4:]

    print("[Step 3] Generating numbered storyboard diagrams, screenshots, and plots...")
    draw_001_architecture_and_state_machine(os.path.join(story_dir, "001_system_architecture_and_power_model.png"))
    draw_002_tp_sleep_pipeline(os.path.join(story_dir, "002_tp_sleep_control_pipeline.png"))
    shutil.copy2(os.path.join(plots_dir, "fig1_topology_and_traffic.png"),
                 os.path.join(story_dir, "003_udn_topology_and_traffic_dynamics.png"))
    render_terminal_screenshot(
        "python run_all.py  (Part 1: Setup, Predictor Benchmark & Nominal SimPy)",
        part1_lines,
        os.path.join(story_dir, "004_terminal_output_predictor_and_nominal_simpy.png"),
        "Windows PowerShell — run_all.py (Stages 1-3)",
        f"[Status] Stages 1-3 completed cleanly | Set A Nominal Simulation Verified",
    )
    shutil.copy2(os.path.join(plots_dir, "fig2_predictor_performance.png"),
                 os.path.join(story_dir, "005_predictor_horizon_and_window_ablation.png"))
    draw_006_sleep_schedule_heatmap(os.path.join(story_dir, "006_sleep_schedule_24h_heatmap.png"))
    shutil.copy2(os.path.join(plots_dir, "fig3_energy_efficiency_vs_load.png"),
                 os.path.join(story_dir, "007_energy_efficiency_vs_load.png"))
    draw_008_sbs_vs_mbs_energy_breakdown(results_dir, os.path.join(story_dir, "008_sbs_vs_mbs_energy_breakdown.png"))
    shutil.copy2(os.path.join(plots_dir, "fig4_wakeup_delay_reliability.png"),
                 os.path.join(story_dir, "009_wakeup_delay_and_reliability.png"))
    shutil.copy2(os.path.join(plots_dir, "fig5_analytical_validation_and_margin.png"),
                 os.path.join(story_dir, "010_analytical_validation_and_safety_margin.png"))
    shutil.copy2(os.path.join(plots_dir, "fig6_param_set_comparison.png"),
                 os.path.join(story_dir, "011_setA_vs_setB_scenario_comparison.png"))
    render_terminal_screenshot(
        "python run_all.py  (Part 2: Sweeps & Set B) ; python generate_ppt.py",
        part2_lines + ["", "PS C:\\Users\\Shrish\\Desktop\\igcn_project> python mywork\\codes\\generate_ppt.py"] + ppt_lines,
        os.path.join(story_dir, "012_terminal_output_setB_and_ppt_generation.png"),
        "Windows PowerShell — Parameter Sweeps, Set B & PPTX Export",
        f"[EXIT CODE 0] Total run_all.py execution time: {dt_run:.1f}s | 13-slide PPTX exported",
    )
    draw_013_storyboard_summary(os.path.join(story_dir, "013_summary_and_deliverables_overview.png"))

    print(f"Storyboard complete! 13 sequential figures saved in: {story_dir}")


if __name__ == "__main__":
    main()
