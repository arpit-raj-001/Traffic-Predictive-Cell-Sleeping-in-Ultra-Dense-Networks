# Visual Storyboard — Traffic-Predictive Cell Sleeping in Ultra-Dense Networks

> **IGCN Course Project — Group 17 | Problem 2**  
> **Members:** Aadya Rastogi (`24UEC006`) · Arpit Raj (`24UEC011`) · **Instructor:** Purnendu Karmakar  

Navigate sequentially from **001** to **016** below to follow the complete narrative—from physical system architecture and ML forecasting through `SimPy` discrete-event validation, analytical verification, cross-scenario deployment analysis, advanced MILP/RL/conformal/mobility innovations, and automated unit tests.

---

### 001. Two-Tier UDN Architecture & BS Hardware State Machine
![001 System Architecture and Power Model](./001_system_architecture_and_power_model.png)
- **Story Point:** Because the umbrella MBS has a **47× steeper load power slope** (`188 W/rho`) than an SBS (`4 W/rho`), sleeping SBSs must offload to **neighboring active SBSs first** (`<= 65%`) while maintaining at least $k_{\min}=1$ active neighbor within $R_{\mathrm{cov}}$. Unlike reactive policies that wake at slot start and stall arrivals for $\tau_w$, **TP-Sleep** pre-wakes cells at $t_{\mathrm{slot\_end}} - \tau_w$.

---

### 002. End-to-End TP-Sleep Control & SimPy Validation Pipeline
![002 TP-Sleep Control Pipeline](./002_tp_sleep_control_pipeline.png)
- **Story Point:** Shows the complete data-to-decision workflow: 14-day multi-zone synthesis $\to$ spatial graph + multi-scale lag engineering $\to$ `ST-MLP` forecasting (`7.70%` MAPE) $\to$ calibrated uncertainty upper bound ($\hat{R} + z_\alpha \hat{\sigma}$) $\to$ 3-stage coverage-safe selector $\to$ proactive pre-wakeup $\to$ `SimPy` Poisson flow evaluation.

---

### 003. UDN Spatial Topology & 48-Hour Multi-Zone Traffic Forecast
![003 UDN Topology and Traffic Dynamics](./003_udn_topology_and_traffic_dynamics.png)
- **Story Point:** The 16 SBSs (`S0`–`S15`) span four urban zones (`Commercial`, `Residential`, `Transit`, `Mixed`). Commercial daytime peaks and Residential evening peaks are anti-correlated, creating natural spatial offloading headroom that `ST-MLP` tracks accurately.

---

### 004. Live Execution Output — Setup, Predictor Benchmark & Nominal Set A SimPy
![004 Terminal Output Part 1](./004_terminal_output_predictor_and_nominal_simpy.png)
- **Story Point:** Authentic captured PowerShell output from `run_all.py` Stages `[1/6]`–`[3/6]`: nominal capacities (`45.09 Mbps/SBS`, `105.44 Mbps` MBS), break-even sleep time ($T_{\min} = 47.90\text{ s}$), predictor benchmark (`ST-MLP` `7.70%` MAPE, `ST-HGBR` `11.90%` NRMSE), and nominal Set A policy comparison.

---

### 005. Predictor Accuracy vs. Horizon $H$ & Spatial-Graph Ablation
![005 Predictor Horizon and Window Ablation](./005_predictor_horizon_and_window_ablation.png)
- **Story Point:** Over horizons from `15` to `120 min`, `SeasonalNaive` NRMSE more than doubles (`16.51% -> 34.85%`), whereas `ST-HGBR` and `ST-MLP` stay stable around `11.9%–13.5%`. Adding spatial neighbor graph lags (`W * X`) consistently improves MLP accuracy over temporal-only `T-MLP`.

---

### 006. 24-Hour Cell-by-Cell Sleep Schedule Heatmap (`FixedThreshold` vs. `TP-Sleep`)
![006 Sleep Schedule 24h Heatmap](./006_sleep_schedule_24h_heatmap.png)
- **Story Point:** Direct visual comparison over Test Day 1 (`96` slots $\times$ `16` SBSs). Reactive `FixedThreshold` (top) suffers frequent **red reactive wake-up stalls** (`20.29%` wake-miss rate) during morning traffic ramps, whereas proactive `TP-Sleep` (bottom) achieves smooth, zone-aware sleeping with near-zero wake stalls (`0.05%`).

---

### 007. Network Energy Efficiency vs. Traffic Load & Savings Breakdown
![007 Energy Efficiency vs Load](./007_energy_efficiency_vs_load.png)
- **Story Point:** Across traffic demand scales $\kappa \in [0.5, 1.45]$, `TP-Sleep` strictly beats both reactive baselines in network energy efficiency (Mbits/J)—lifting EE by **+21.7%** over `Always-On` at light load ($\kappa = 0.5$) and saving **8.9%** total (**27.7%** SBS-tier) energy at nominal load ($\kappa = 1.0$).

---

### 008. SBS-Tier vs. MBS-Tier Energy Breakdown (The Offload Paradox)
![008 SBS vs MBS Energy Breakdown](./008_sbs_vs_mbs_energy_breakdown.png)
- **Story Point:** Explains *why* `FixedThreshold` can save more SBS-tier energy (`32.06%` vs. `27.65%` in Set A) yet consume **more total energy** (`32.56 kWh` vs. `32.38 kWh`) than `TP-Sleep`: aggressive macro offloading inflates MBS dynamic power (`+3.24 kWh` vs. `+2.20 kWh` for `TP-Sleep`).

---

### 009. Impact of Hardware Wake-Up Latency ($\tau_w$) on Delay & Reliability
![009 Wake-Up Delay and Reliability](./009_wakeup_delay_and_reliability.png)
- **Story Point:** Validates our quadratic wake-delay derivation $D_{\mathrm{wake}} = \frac{p_{\mathrm{miss}}\tau_w^2}{2T_{\mathrm{slot}}}$: as $\tau_w$ grows from `5 s` to `120 s`, reactive `FixedThreshold` mean delay explodes from `179.1 ms` to **615.4 ms**, while `TP-Sleep` pre-wakes ahead of ramps and holds mean delay flat (`175.6–176.1 ms`) with lower outage (`11.94%`).

---

### 010. Analytical Bound Validation & Safety Margin ($z_\alpha$) Pareto Trade-Off
![010 Analytical Validation and Safety Margin](./010_analytical_validation_and_safety_margin.png)
- **Story Point:** Left: Closed-form analytical power/delay bounds capture the saturation peak around $\rho_{\mathrm{th}} \approx 0.38$ and monotonic delay rise observed in `SimPy`. Right: Tuning safety margin $z_\alpha \in [0, 2.0]$ continuously trades SBS energy savings (`34.2% -> 21.1%`) for lower outage (`12.73% -> 11.46%`).

---

### 011. Cross-Scenario Reproduction: Urban Dense (Set A) vs. Suburban Moderate (Set B)
![011 Set A vs Set B Scenario Comparison](./011_setA_vs_setB_scenario_comparison.png)
- **Story Point:** Set B (`12` SBSs, `15 MHz`, $\tau_w=45\text{ s}$) exhibits ~40% lower absolute Mbits/J (`0.470` vs. `0.787`) due to narrower bandwidth and fixed `130 W` MBS power, yet yields higher relative energy savings (**11.29% total / 32.91% SBS**) due to lower suburban load—while `TP-Sleep` keeps delay within `+3.8 ms` of `Always-On` (vs. `+55.8 ms` for `FixedThreshold`).

---

### 012. Live Execution Output — Parameter Sweeps, Set B Results & PPTX Export
![012 Terminal Output Part 2](./012_terminal_output_setB_and_ppt_generation.png)
- **Story Point:** Authentic captured PowerShell output confirming Stage `[4/6]`–`[6/6]` completion, Parameter Set B nominal results, output export paths, and generation of the 13-slide presentation (`IGCN_Group17_Problem2.pptx`) with `[EXIT CODE 0]`.

---

### 013. Executive Summary & Complete Group 17 Deliverables
![013 Summary and Deliverables Overview](./013_summary_and_deliverables_overview.png)
- **Story Point:** Consolidated summary of forecasting accuracy, energy/latency gains, analytical findings, Group 17 member details, and core deliverables.

---

### 014. Advanced Upgrades: Exact MILP, Conformal/RL Policies, 5G Multi-Level Sleep & UE Mobility
![014 MILP RL Multi-Level and Handovers](./014_milp_rl_multilevel_and_handovers.png)
- **Story Point:** Left: Adding millisecond 3GPP NR `SM1`/`SM2` micro-DTX on top of 15-min `SM3` deep sleep lifts SBS energy savings to **41.9%–43.4%** (`Conformal_TP_Sleep` / `TP-Sleep`) and **58.0%** (`Exact_MILP`). Right: Across 180 mobile UEs, `QLearning_TP_Sleep` reduces forced sleep handovers by ~50% compared to `DistanceAwareGreedy` (`5,504` vs. `10,921`).

---

### 015. PPP Stochastic Geometry Thinning & Multi-Objective Pareto Frontier
![015 PPP Stochastic Geometry and Pareto](./015_ppp_stochastic_geometry_and_pareto.png)
- **Story Point:** Left: Random PPP density thinning shows how reducing active BS density $\lambda_{\mathrm{act}}$ improves broadband SINR coverage (`>= 5 dB`) from `94.6%` to `99.3%` by lowering co-tier interference while trading off area throughput EE. Right: 2D Pareto frontier over $(\rho_{\mathrm{cut}}, z_\alpha)$ separates 6 non-dominated optimal operating points from dominated settings.

---

### 016. Live Execution Output — Algorithmic Innovations & Automated Unit Tests
![016 Terminal Output Innovations and Tests](./016_terminal_output_innovations_and_tests.png)
- **Story Point:** Authentic captured console output of `run_innovations.py` verifying `MG_Ensemble_Conformal` (`88.66%` empirical coverage, $R^2=0.9780$), `Exact_MILP`, `Conformal_TP_Sleep`, `QLearning_TP_Sleep`, 3GPP NR `SM1/SM2/SM3` break-even times, and **6/6 automated `unittest` checks passing in 0.275 s**.
