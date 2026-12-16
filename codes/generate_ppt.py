"""
Generate the 13-slide final presentation (PPTX) for IGCN Project Group 17:
Problem 2: Traffic-Predictive Cell Sleeping in Ultra-Dense Networks.

Output: ../ppt/IGCN_Group17_Problem2.pptx
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE


NAVY = RGBColor(15, 39, 68)
BLUE = RGBColor(0, 114, 178)
TEAL = RGBColor(0, 158, 115)
ORANGE = RGBColor(213, 94, 0)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(244, 247, 251)
CARD_BORDER = RGBColor(203, 213, 225)
WHITE = RGBColor(255, 255, 255)
TEXT_DARK = RGBColor(24, 34, 48)


def _new_slide(prs: Presentation, title: str, subtitle: str = "", slide_num: int = 1):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout

    # Top header bar
    header = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    header.fill.solid()
    header.fill.fore_color.rgb = NAVY
    header.line.fill.background()

    # Accent stripe
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.05))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = BLUE
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.12), Inches(11.8), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.name = "Calibri"
        p2.font.size = Pt(12)
        p2.font.color.rgb = RGBColor(191, 219, 254)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.12), Inches(12.3), Inches(0.3))
    ft_tf = ft.text_frame
    fp = ft_tf.paragraphs[0]
    fp.text = f"IGCN Group 17  |  Problem 2: Traffic-Predictive Cell Sleeping in UDNs  |  Slide {slide_num} / 13"
    fp.font.name = "Calibri"
    fp.font.size = Pt(10)
    fp.font.color.rgb = MUTED
    fp.alignment = PP_ALIGN.RIGHT
    return slide


def _add_card(slide, left, top, width, height, title_text: str, bullets: list, accent=BLUE, font_size=13.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.09), Inches(height))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.12), Inches(width - 0.34), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = title_text
    p0.font.name = "Calibri"
    p0.font.size = Pt(15.5)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(5)


def _add_table(slide, left, top, width, height, headers, rows, font_size=11.5):
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table
    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER

    for r_idx, row in enumerate(rows):
        bg = WHITE if r_idx % 2 == 0 else LIGHT_BG
        is_highlight = any("TP-Sleep" in str(x) or "ST-MLP" in str(x) for x in row)
        if is_highlight:
            bg = RGBColor(219, 234, 254)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.bold = is_highlight
            p.font.color.rgb = TEXT_DARK
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER


def build_presentation() -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    plots_dir = os.path.join(base_dir, "plots")
    ppt_dir = os.path.abspath(os.path.join(base_dir, "..", "ppt"))
    os.makedirs(ppt_dir, exist_ok=True)
    out_path = os.path.join(ppt_dir, "IGCN_Group17_Problem2.pptx")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # --- Slide 1: Title ---
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent_box = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.4), Inches(0.14), Inches(4.5))
    accent_box.fill.solid()
    accent_box.fill.fore_color.rgb = TEAL
    accent_box.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.2), Inches(1.4), Inches(11.3), Inches(4.7))
    tf = tb.text_frame
    tf.word_wrap = True

    p_tag = tf.paragraphs[0]
    p_tag.text = "IGCN COURSE PROJECT  |  GROUP 17  |  PROBLEM 2"
    p_tag.font.name = "Calibri"
    p_tag.font.size = Pt(15)
    p_tag.font.bold = True
    p_tag.font.color.rgb = RGBColor(103, 232, 249)
    p_tag.space_after = Pt(14)

    p_title = tf.add_paragraph()
    p_title.text = "Traffic-Predictive Cell Sleeping in\nUltra-Dense Networks"
    p_title.font.name = "Calibri"
    p_title.font.size = Pt(40)
    p_title.font.bold = True
    p_title.font.color.rgb = WHITE
    p_title.space_after = Pt(16)

    p_sub = tf.add_paragraph()
    p_sub.text = "Spatio-Temporal Forecasting, Analytical Modeling, and SimPy Discrete-Event Validation"
    p_sub.font.name = "Calibri"
    p_sub.font.size = Pt(19)
    p_sub.font.color.rgb = RGBColor(203, 213, 225)
    p_sub.space_after = Pt(34)

    p_mem = tf.add_paragraph()
    p_mem.text = "Group Members:  Aadya Rastogi (24UEC006)   •   Arpit Raj (24UEC011)"
    p_mem.font.name = "Calibri"
    p_mem.font.size = Pt(17)
    p_mem.font.bold = True
    p_mem.font.color.rgb = WHITE
    p_mem.space_after = Pt(8)

    p_inst = tf.add_paragraph()
    p_inst.text = "Course Instructor:  Purnendu Karmakar"
    p_inst.font.name = "Calibri"
    p_inst.font.size = Pt(16)
    p_inst.font.color.rgb = RGBColor(148, 163, 184)

    # --- Slide 2: Motivation & Problem Statement ---
    s2 = _new_slide(prs, "Motivation & Problem Statement", "Why Static Energy and Wake-Up Latency Break Reactive Sleeping", 2)
    _add_card(s2, 0.55, 1.25, 5.95, 2.75, "The UDN Energy Paradox", [
        "5G/B5G ultra-dense small-cell base stations (SBSs) boost capacity but consume 60-80% static circuit power (P0) even near zero traffic.",
        "Urban cellular traffic varies strongly across time (day vs. night) and space (commercial vs. residential hotspots).",
        "Leaving all SBSs active 24/7 wastes massive grid energy during off-peak hours."
    ], accent=BLUE)
    _add_card(s2, 6.8, 1.25, 5.95, 2.75, "Limitations of Reactive Sleeping", [
        "Fixed-threshold and hysteresis rules look backward at slot t-1.",
        "Hardware wake-up delay tau_w (30-120 s) causes queuing stalls whenever demand ramps unexpectedly.",
        "Uncoordinated sleeping creates coverage holes, ping-pong switching, and costly Macro BS (MBS) dynamic power inflation."
    ], accent=ORANGE)
    _add_card(s2, 0.55, 4.25, 12.2, 2.55, "Project Goal & Core Objectives", [
        "Develop TP-Sleep: spatio-temporal ML traffic forecasting paired with uncertainty-aware, coverage-preserving sleep scheduling and proactive pre-wakeup.",
        "Derive closed-form analytical bounds (break-even sleep time T_min, M/G/1-PS + wake-up delay, SINR coverage) and validate in Python/SimPy.",
        "Benchmark against Always-On, Fixed Threshold, Hysteresis Threshold, and Oracle Bound across two deployment scenarios (Set A vs. Set B)."
    ], accent=TEAL)

    # --- Slide 3: Literature Context & Positioning ---
    s3 = _new_slide(prs, "Literature Context & Positioning", "Building on EARTH Power Modeling and Data-Driven Sleeping", 3)
    _add_table(s3, 0.55, 1.3, 12.2, 3.3,
               ["Reference", "Core Methodology", "Key Insight", "Our Extension / Synthesis"],
               [
                   ["Auer et al. (2011) [EARTH]", "Affine BS power model P0 + delta_p * P_tx * rho", "Quantifies static power dominance across MBS/SBS", "Adds wake-up transient P_wake & switching energy E_sw"],
                   ["Zhu & Wang (IEEE ICC 2021)", "LSTM traffic prediction + 3-step BS sleep selection", "<10% prediction error; >40% SBS energy reduction", "7.70% MAPE via ST-MLP + explicit tau_w pre-wakeup"],
                   ["Lin et al. (IEEE TNSE 2021)", "MGCN-LSTM spatial-temporal predictor + capacity model", "Captures spatial graph & multi-scale temporal lags", "Graph-lag MLP/HGBR + neighbor-first offload guard"],
                   ["Wu et al. (2015) / Han et al. (2016)", "Taxonomy of BS sleep modes & QoS trade-offs", "Highlights ping-pong switching & delay constraints", "SimPy stochastic flow validation + Set A vs. Set B study"],
               ], font_size=12)
    _add_card(s3, 0.55, 4.85, 12.2, 1.95, "Key Physical Insight Driving Our Design", [
        "MBS transmit power (40 W, slope 188 W/rho) is 47x steeper in load-dependent power than an SBS (1 W, slope 4 W/rho).",
        "Therefore, smart cell sleeping must steer sleeping-cell traffic to neighboring active SBSs first, avoiding blind macro-tier offloading."
    ], accent=BLUE)

    # --- Slide 4: System Model ---
    s4 = _new_slide(prs, "System Model: Two-Tier HetNet/UDN", "3GPP Radio Propagation, Spatial Graph & EARTH Power Model", 4)
    _add_card(s4, 0.55, 1.25, 5.9, 5.5, "Network, Channel & Power Model", [
        "Two-tier layout: 1 central umbrella MBS + N_SBS small cells over area L x L.",
        "3GPP TR 38.901 UMi (SBS) & UMa (MBS) pathloss at 3.5 GHz with 6 dB log-normal shadowing and fractional interference (0.65).",
        "Truncated Shannon capacity: C_i via 1,200-user Monte-Carlo SINR sampling (45.09 Mbps/SBS Set A; 31.67 Mbps/SBS Set B).",
        "BS states: Active (P0 + delta_p*P_tx*rho), Sleep (P_sleep), Waking (P_wake for tau_w s + E_switch).",
        "Constraints: >=1 active neighbor within R_cov, MBS offload <= C_offload^max, and delay budget 450 ms."
    ], accent=BLUE, font_size=13)
    _add_table(s4, 6.7, 1.25, 6.05, 5.5,
               ["Parameter", "Set A (Urban)", "Set B (Suburban)"],
               [
                   ["Area Side L / N_SBS", "1000 m / 16", "1400 m / 12"],
                   ["Coverage Radius R_cov", "420 m", "620 m"],
                   ["Bandwidth (SBS / MBS)", "20 / 20 MHz", "15 / 20 MHz"],
                   ["SBS P0 / P_sleep", "11.2 / 1.2 W", "12.8 / 1.5 W"],
                   ["Switch Energy E_sw", "140 J", "180 J"],
                   ["Wake-Up Delay tau_w", "30 s", "45 s"],
                   ["Peak Cell Traffic", "29 Mbps", "24 Mbps"],
                   ["Mean SBS / MBS Cap.", "45.09 / 105.44 Mbps", "31.67 / 93.14 Mbps"],
                   ["Break-Even Time T_min", "47.90 s", "59.73 s"],
               ], font_size=11.5)

    # --- Slide 5: Analytical Derivations ---
    s5 = _new_slide(prs, "Analytical Derivations & Theoretical Bounds", "Closed-Form Feasibility, Delay Inflation, and Coverage Laws", 5)
    _add_card(s5, 0.55, 1.25, 6.0, 2.65, "1. Break-Even Sleep Duration (T_min)", [
        "Net energy gain requires (P0 - P_sleep)*T_s > E_sw + (P_wake - P_sleep)*tau_w.",
        "T_min = [E_sw + (P_wake - P_sleep)*tau_w] / (P0 - P_sleep) = 47.90 s (Set A), 59.73 s (Set B).",
        "Since T_slot = 900 s >> T_min, sleeping 1 full slot yields >93% static overhead efficiency."
    ], accent=BLUE)
    _add_card(s5, 6.8, 1.25, 5.95, 2.65, "2. Coverage-Saturated Energy Saving", [
        "Spatial neighbor guard & MBS cap saturate simultaneous sleep ratio at f_max ~ 0.44:",
        "p_sleep(rho_th) = f_max * (1 - exp(-P(rho < rho_th) / f_max)).",
        "First-order optimality balances P0 saving against switching rate and MBS slope."
    ], accent=TEAL)
    _add_card(s5, 0.55, 4.15, 6.0, 2.7, "3. Jensen-Exact M/G/1-PS + Wake-Up Delay", [
        "D_tx = E_t[ F / (C_eff * (1 - rho_eff)) ] captures peak-hour convexity.",
        "Reactive wake-up stalls arrivals in [0, tau_w): D_wake = p_miss * tau_w^2 / (2 * T_slot).",
        "Quadratic scaling in tau_w explains reactive latency blow-up; pre-wakeup drives p_miss -> 0."
    ], accent=ORANGE)
    _add_card(s5, 6.8, 4.15, 5.95, 2.7, "4. Stochastic SINR Coverage Probability", [
        "Effective cell radius scales as r_eff = 0.72 * sqrt(L^2 / (pi * n_act)).",
        "Log-normal shadowing yields P_cov(n_act) = 0.5 * [1 + erf((gamma_bar - gamma_th)/(sqrt(2)*sigma))].",
        "Used dynamically inside SimPy flow checks as active SBS count varies."
    ], accent=SLATE)

    # --- Slide 6: Spatio-Temporal Traffic Synthesis ---
    s6 = _new_slide(prs, "Spatio-Temporal Traffic Synthesis & Topology", "14-Day Multi-Zone Dataset with Spatial Wave Spillover & Bursts", 6)
    s6.shapes.add_picture(os.path.join(plots_dir, "fig1_topology_and_traffic.png"), Inches(0.45), Inches(1.18), width=Inches(12.4))
    _add_card(s6, 0.55, 5.82, 12.2, 1.15, "Physical Observation", [
        "Anti-correlated diurnal peaks across Commercial (midday), Residential (evening), and Transit (commute) zones create spatial offloading headroom; ST-MLP tracks both regular cycles and sharp bursts across 15-min slots."
    ], accent=BLUE, font_size=12.5)

    # --- Slide 7: Traffic Prediction Results ---
    s7 = _new_slide(prs, "Spatio-Temporal Traffic Forecasting Benchmark", "Evaluating Accuracy vs. Prediction Horizon H and Lookback Window W", 7)
    s7.shapes.add_picture(os.path.join(plots_dir, "fig2_predictor_performance.png"), Inches(0.45), Inches(1.15), width=Inches(8.1))
    _add_table(s7, 8.75, 1.25, 4.15, 3.05,
               ["Model (H=1)", "MAE", "MAPE", "R^2"],
               [
                   ["SeasonalNaive", "1.38", "11.74%", "0.957"],
                   ["RidgeAR", "1.41", "13.84%", "0.963"],
                   ["T-MLP", "0.98", "9.37%", "0.977"],
                   ["ST-MLP", "0.90", "7.70%", "0.977"],
                   ["ST-HGBR", "0.90", "8.28%", "0.978"],
               ], font_size=11.5)
    _add_card(s7, 8.75, 4.5, 4.15, 2.35, "Key Takeaways", [
        "Spatial neighbor graph features cut MLP MAPE from 9.37% to 7.70%.",
        "Over H=15 to 120 min, SeasonalNaive NRMSE doubles (16.5% -> 34.9%), while ST-HGBR stays ~11.9-12.5%."
    ], accent=TEAL, font_size=12)

    # --- Slide 8: TP-Sleep Algorithm & SimPy ---
    s8 = _new_slide(prs, "Proposed TP-Sleep Algorithm & SimPy Simulator", "Proactive Uncertainty-Guarded Control in Discrete-Event Simulation", 8)
    _add_card(s8, 0.55, 1.25, 5.95, 5.55, "TP-Sleep Three-Stage Decision Pipeline", [
        "Stage 1 — Uncertainty Guard: Compute R_tilde = R_hat + z_alpha * sigma_hat using per-cell validation residual std (default z_alpha = 0.85).",
        "Stage 2 — Coverage-Safe Greedy Selection: Rank cells by predicted load rho_hat; sleep lowest-load cells (<0.38) only if >=1 neighbor within R_cov remains active and neighbor-first offload (65% SBS / 35% MBS) fits headroom.",
        "Stage 3 — Proactive Pre-Wakeup: Initiate hardware wake-up tau_w seconds before slot start for scheduled activations, eliminating user wait delay.",
        "Low Complexity: O(N_SBS log N_SBS + N_SBS * d_avg) < 0.2 ms/slot."
    ], accent=BLUE, font_size=13.5)
    _add_card(s8, 6.8, 1.25, 5.95, 5.55, "SimPy Discrete-Event Verification", [
        "simpy.Environment advances across 384 test slots (345,600 s = 4 days).",
        "Simulates >100,000 Poisson flows (1.4 Mb mean payload) with M/G/1-PS transmission time, SINR coverage, and explicit wake-up stalls.",
        "5 Policies Benchmarked: Always-On, Fixed Threshold (0.30), Hysteresis (0.24/0.38), TP-Sleep, and Oracle Bound.",
        "Captures real physical differences: reactive policies suffer 20.3% wake misses on Set A; TP-Sleep cuts wake misses to 0.05%."
    ], accent=TEAL, font_size=13.5)

    # --- Slide 9: Nominal Results & Load Sweep ---
    s9 = _new_slide(prs, "Nominal Performance & Load Sensitivity (Set A)", "Energy Efficiency, Savings Breakdown, and Latency Preservation", 9)
    s9.shapes.add_picture(os.path.join(plots_dir, "fig3_energy_efficiency_vs_load.png"), Inches(0.45), Inches(1.12), width=Inches(12.4))
    _add_table(s9, 0.55, 5.45, 12.2, 1.55,
               ["Policy (Set A, tau_w=30 s)", "Total Saving", "SBS Saving", "EE (Mbits/J)", "Mean Delay", "Outage", "Switches / Miss"],
               [
                   ["Always-On", "0.00%", "0.00%", "0.717", "173.2 ms", "10.58%", "0 / 0.00%"],
                   ["Fixed Threshold", "8.44%", "32.06%", "0.783", "206.1 ms", "12.92%", "307 / 20.29%"],
                   ["Hysteresis Threshold", "7.95%", "31.29%", "0.779", "202.8 ms", "12.82%", "284 / 20.28%"],
                   ["TP-Sleep (Proposed)", "8.94%", "27.65%", "0.787", "175.6 ms", "11.94%", "249 / 0.05%"],
                   ["Oracle Bound", "10.95%", "34.75%", "0.805", "178.3 ms", "12.77%", "259 / 0.00%"],
               ], font_size=10.5)

    # --- Slide 10: Wake-Up Delay & Reliability ---
    s10 = _new_slide(prs, "Impact of Hardware Wake-Up Delay (tau_w)", "Proactive Pre-Wakeup Eliminates Quadratic Latency Degradation", 10)
    s10.shapes.add_picture(os.path.join(plots_dir, "fig4_wakeup_delay_reliability.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))
    _add_card(s10, 0.55, 5.75, 12.2, 1.22, "Physical Interpretation", [
        "Reactive delay grows quadratically with tau_w (Fixed Threshold: 179.1 ms at 5 s -> 615.4 ms at 120 s, breaching 450 ms budget). TP-Sleep pre-wakes cells ahead of demand ramps, holding delay flat (175.6-176.1 ms) and outage at 11.94%."
    ], accent=ORANGE, font_size=12.5)

    # --- Slide 11: Analytical Validation & Margin ---
    s11 = _new_slide(prs, "Analytical Validation & Safety Margin Trade-Off", "Validating Theory vs. SimPy and Tuning z_alpha", 11)
    s11.shapes.add_picture(os.path.join(plots_dir, "fig5_analytical_validation_and_margin.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))
    _add_card(s11, 0.55, 5.75, 12.2, 1.22, "Key Insights", [
        "(a) Closed-form model tracks monotonic saving saturation (~33.8% peak at rho_th=0.38) and delay growth. (b) Tuning z_alpha from 0.0 -> 2.0 trades SBS savings (34.2% -> 21.1%) for lower outage (12.73% -> 11.46%) and 0.0% wake misses."
    ], accent=BLUE, font_size=12.5)

    # --- Slide 12: Parameter Set Comparison ---
    s12 = _new_slide(prs, "Cross-Scenario Comparison: Set A vs. Set B", "Urban Dense (16 SBS, 20 MHz) vs. Suburban Moderate (12 SBS, 15 MHz)", 12)
    s12.shapes.add_picture(os.path.join(plots_dir, "fig6_param_set_comparison.png"), Inches(0.45), Inches(1.12), width=Inches(12.4))
    _add_card(s12, 0.55, 5.72, 12.2, 1.25, "Why Trends Differ Across Parameter Sets", [
        "Set B has lower absolute EE (0.470 vs. 0.787 Mbits/J) due to narrower 15 MHz BW & fixed 130 W MBS, yet achieves higher % savings (11.29% total, 32.91% SBS) due to lower mean load. Reactive delay jumps +55.8 ms in Set B vs. +3.8 ms for TP-Sleep."
    ], accent=TEAL, font_size=12.3)

    # --- Slide 13: Conclusions & Contributions ---
    s13 = _new_slide(prs, "Conclusions, Deliverables & Group Contributions", "Summary of Findings and IGCN Group 17 Member Roles", 13)
    _add_card(s13, 0.55, 1.25, 12.2, 2.55, "Key Conclusions & Deliverables", [
        "ST-MLP achieves 7.70% MAPE (R^2=0.9773), enabling proactive TP-Sleep to save 27.7-32.9% SBS energy (8.9-11.3% total) and boost EE by 9.8-12.7%.",
        "Proactive pre-wakeup holds mean delay within 2.4-3.8 ms of Always-On even at tau_w=120 s (where reactive delay exceeds 615 ms).",
        "Deliverables completed in mywork/: modular Python/SimPy code + CSV datasets + 6 plots (codes/), IEEEtran class (ieeetransclass/), IEEE report (report/main.tex), and presentation (ppt/)."
    ], accent=TEAL, font_size=13)
    _add_card(s13, 0.55, 4.05, 5.95, 2.75, "Aadya Rastogi (24UEC006)", [
        "System model & 3GPP/EARTH parameter formulation.",
        "Analytical derivations (T_min, coverage saturation, Jensen-exact M/G/1-PS wake-up delay, SINR coverage).",
        "Spatio-temporal traffic generator & IEEE LaTeX report authoring."
    ], accent=BLUE, font_size=13.5)
    _add_card(s13, 6.8, 4.05, 5.95, 2.75, "Arpit Raj (24UEC011)", [
        "Spatio-temporal ML forecasting pipeline (ST-MLP, ST-HGBR, horizon/window ablation).",
        "SimPy discrete-event UDN simulator & TP-Sleep scheduler.",
        "Set A vs. Set B sensitivity sweeps, plotting suite & presentation deck."
    ], accent=ORANGE, font_size=13.5)

    prs.save(out_path)
    print(f"Presentation saved to: {out_path} ({len(prs.slides)} slides)")
    return out_path


if __name__ == "__main__":
    build_presentation()
