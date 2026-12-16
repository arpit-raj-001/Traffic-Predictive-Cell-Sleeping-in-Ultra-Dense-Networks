# Visual Storyboard — IGCN Group 17 (Problem 2)
**Topic:** Traffic-Predictive Cell Sleeping in Ultra-Dense Networks  
**Members:** Aadya Rastogi (`24UEC006`), Arpit Raj (`24UEC011`)  
**Course Instructor:** Purnendu Karmakar  

Navigate the numbered PNG files sequentially (`001` to `013`) for a complete step-by-step walkthrough:

1. `001_system_architecture_and_power_model.png` — Two-tier HetNet/UDN architecture, neighbor-first offloading hierarchy, and BS hardware state machine (`ACTIVE`, `SLEEP`, `WAKING`).
2. `002_tp_sleep_control_pipeline.png` — End-to-end TP-Sleep control and SimPy discrete-event validation workflow.
3. `003_udn_topology_and_traffic_dynamics.png` — 16-SBS spatial topology across 4 urban functional zones and 48-hour traffic forecast tracking (`ST-MLP`).
4. `004_terminal_output_predictor_and_nominal_simpy.png` — Live terminal execution screenshot showing capacity calibration, predictor benchmark, and nominal Set A results.
5. `005_predictor_horizon_and_window_ablation.png` — Prediction error vs. forecast horizon ($15\text{–}120\,\text{min}$) and spatial-graph ablation across lookback windows.
6. `006_sleep_schedule_24h_heatmap.png` — 24-hour cell-by-cell schedule comparison illustrating reactive wake-up stalls in Fixed Threshold vs. smooth proactive pre-wakeup in TP-Sleep.
7. `007_energy_efficiency_vs_load.png` — Network energy efficiency (Mbits/J) vs. traffic load scale and SBS/total energy savings breakdown.
8. `008_sbs_vs_mbs_energy_breakdown.png` — Stacked SBS-tier vs. MBS-tier energy consumption explaining why neighbor-first offloading beats blind MBS offloading.
9. `009_wakeup_delay_and_reliability.png` — Mean user flow delay and QoS outage probability vs. BS hardware wake-up latency $\tau_w \in [5, 120]\,\text{s}$.
10. `010_analytical_validation_and_safety_margin.png` — Closed-form analytical vs. SimPy validation across threshold $\rho_{\text{th}}$ and tunable safety margin $z_\alpha$ Pareto curve.
11. `011_setA_vs_setB_scenario_comparison.png` — Cross-scenario reproduction comparing Urban Dense (Set A) vs. Suburban Moderate (Set B).
12. `012_terminal_output_setB_and_ppt_generation.png` — Live terminal execution screenshot showing Set B results, figure generation, and 13-slide PPTX export.
13. `013_summary_and_deliverables_overview.png` — Executive summary of quantitative findings and Group 17 deliverables.
