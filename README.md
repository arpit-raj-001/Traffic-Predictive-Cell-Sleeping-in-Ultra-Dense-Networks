# Traffic-Predictive Cell Sleeping in Ultra-Dense Networks (UDNs)

> **IGCN Course Project — Group 17 | Problem 2**  
> **Domain:** Energy Efficiency & Network Control  
> **Group Members:** Aadya Rastogi (`24UEC006`) · Arpit Raj (`24UEC011`)  
> **Course Instructor:** Purnendu Karmakar  

---

## Overview

Ultra-dense small-cell deployments (UDNs) deliver high area spectral efficiency for 5G and beyond-5G networks, yet suffer from severe energy waste during off-peak hours because static circuit power ($P_0$) dominates base station (BS) energy consumption even at near-zero traffic load. Conventional **reactive** cell-sleeping schemes (fixed-threshold and hysteresis rules) decide sleep/wake transitions from past slot utilization; when hardware wake-up latency ($\tau_w = 30\text{–}120\text{ s}$) coincides with sudden demand ramps, reactive policies trigger severe user-plane queuing stalls, elevated QoS outage, and costly offloading onto high-power macro base stations (MBSs).

This project delivers a comprehensive, research-grade simulation & optimization platform built around **19 modular Python source & test files**:
1. **Multi-Zone Spatio-Temporal Traffic Synthesis & Real-Data Adapter** across 14 days (15-min slots) + Milan-style CDR grid mapping & statistical distribution audits (`KS test`, `Wasserstein distance`).
2. **Multi-Graph Diffusion & Conformal Forecasting** (`ST-MLP` at **7.70% MAPE**, `MG_Ensemble_Conformal` at **$R^2 = 0.9780$** with **88.66%** distribution-free empirical coverage, and adaptive `Online_RLS`).
3. **Closed-Form Analytical Bounds & PPP Stochastic Geometry** ($T_{\min}$, coverage-saturated energy savings, Jensen-exact M/G/1-PS + quadratic wake delay $\frac{p_{\text{miss}}\tau_w^2}{2T_{\text{slot}}}$, and PPP thinning ASE/EE).
4. **Discrete-Event `SimPy` Simulator & 8 Control Policies** including `TP-Sleep`, **Distribution-Free Conformal TP-Sleep**, **Contextual Q-Learning RL Sleep**, **Exact SciPy HiGHS MILP Optimal Solver**, **Distance-Aware Greedy**, and **Hysteresis Dwell**.
5. **3GPP NR 4-State Multi-Level Sleep & UE Mobility Handovers** combining 15-min `SM3` deep sleep with millisecond `SM1`/`SM2` micro-DTX (boosting SBS savings to **41.9%–43.4%**) while auditing forced handovers and ping-pong ratios across 180 mobile UEs.
6. **Cross-Scenario Sensitivity & Multi-Objective Pareto Tuning** comparing **Set A (Urban Dense)** vs. **Set B (Suburban Moderate)** + automated `unittest` verification (`6/6` tests passing).

<p align="center">
  <img src="./plots_and_figures/001_system_architecture_and_power_model.png" alt="Two-Tier UDN Architecture and BS Power State Machine" width="95%"/>
</p>

> **Visual Walkthrough:** Browse all 16 diagrams, terminal screenshots, heatmaps, and experimental plots sequentially in [`plots_and_figures/README_STORYBOARD.md`](./plots_and_figures/README_STORYBOARD.md).

---

## Key Quantitative Results

### 1. SimPy Baseline & Proactive Policy Comparison (Set A & Set B)

| Metric | Always-On | Fixed Threshold | Hysteresis Threshold | **TP-Sleep (Proposed)** | Oracle Bound |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Set A: Total Energy (kWh)** | 35.56 | 32.56 | 32.73 | **32.38** | 31.66 |
| **Set A: Total / SBS Energy Saving** | 0.00% / 0.00% | 8.44% / 32.06% | 7.95% / 31.29% | **8.94% / 27.65%** | 10.95% / 34.75% |
| **Set A: Energy Efficiency (Mbits/J)** | 0.717 | 0.783 | 0.779 | **0.787** | 0.805 |
| **Set A: Mean / 95% Delay (ms)** | 173.2 / 764.1 | 206.1 / 785.7 | 202.8 / 783.6 | **175.6 / 765.3** | 178.3 / 766.6 |
| **Set A: Outage Prob. / Wake Misses** | 10.58% / 0.00% | 12.92% / 20.29% | 12.82% / 20.28% | **11.94% / 0.05%** | 12.77% / 0.00% |
| **Set B: Total / SBS Energy Saving** | 0.00% / 0.00% | 10.34% / 36.89% | 10.06% / 36.57% | **11.29% / 32.91%** | 11.87% / 37.99% |
| **Set B: Mean Delay / EE (Mbits/J)** | 231.9 ms / 0.417 | 287.7 ms / 0.465 | 279.1 ms / 0.463 | **235.7 ms / 0.470** | 239.1 ms / 0.473 |

### 2. Advanced Innovations: Conformal, Q-Learning, Two-Timescale DTX, Mobility & Exact MILP

| Controller | Total Saving (%) | SBS SM3 Saving (%) | Two-Timescale SM1–SM3 (%) | Mean Delay (ms) | Forced HOs (180 UEs) | Ping-Pong HO (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DistanceAwareGreedy` | 8.66% | 40.06% | 49.21% | 117.5 | 10,921 | 15.50% |
| `HysteresisDwell(D=2)` | 7.44% | 41.41% | 50.19% | 134.7 | 9,307 | 9.88% |
| `TP_Sleep_Gaussian` | 8.95% | 27.69% | 41.88% | 97.9 | 6,510 | 13.25% |
| **`Conformal_TP_Sleep`** | **9.59%** | **30.22%** | **43.45%** | **98.7** | 6,228 | 13.59% |
| **`QLearning_TP_Sleep`** | **9.24%** | 27.33% | 41.39% | **97.8** | **5,504** | **12.51%** |
| `Exact_MILP_Optimal` | 3.89% | 45.45% | 58.03% | 107.3 | 2,476 | 7.77% |

---

## Complete Repository Structure (19 Python Modules + Report + Slides)

```text
.
├── README.md                                  # Complete project documentation (this file)
├── codes/
│   ├── README.md                              # Code-level API, CLI & test reference
│   ├── requirements.txt                       # Python dependencies
│   ├── run_all.py                             # Core simulation, ML sweeps, Set A/B & fig1..fig6
│   ├── run_innovations.py                     # Advanced MILP, Conformal, RL, SM1-SM3, PPP, Pareto & tests
│   ├── generate_ppt.py                        # Automated 13-slide PowerPoint generator (plain-English edition)
│   ├── generate_storyboard.py                 # Captures live console screenshots & builds storyboard PNGs
│   ├── tests/
│   │   └── test_udn_suite.py                  # Automated 6-test unittest suite for physical/MILP invariants
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py                          # Parameter Set A (Urban Dense) & Set B (Suburban Moderate)
│   │   ├── traffic_generator.py               # 14-day multi-zone UDN traffic synthesizer & spatial graph
│   │   ├── real_dataset_adapter.py            # Milan-style CDR grid aggregation, resampling & KS/Wasserstein audit
│   │   ├── spatial_graph.py                   # Gaussian/k-NN/Interference graphs, Laplacian & Moran's I
│   │   ├── analytics.py                       # 3GPP UMi/UMa SINR capacities & closed-form energy/delay bounds
│   │   ├── predictor.py                       # SeasonalNaive, RidgeAR, T-MLP, ST-MLP, ST-HGBR benchmarks
│   │   ├── deep_predictors.py                 # Multi-Graph Stacked Ensemble, Split-Conformal & Online RLS
│   │   ├── simpy_udn.py                       # Discrete-event SimPy UDN simulator & TP-Sleep scheduler
│   │   ├── sleep_policies.py                  # BaseSleepPolicy + DistanceGreedy, HysteresisDwell, Conformal, Q-Learning
│   │   ├── milp_optimizer.py                  # Exact SciPy HiGHS MILP per-slot joint sleep & routing solver
│   │   ├── multi_level_sleep.py               # 3GPP NR SM1/SM2/SM3 sleep depths & two-timescale DTX model
│   │   ├── handover_mobility.py               # Random-waypoint UE mobility, forced HO & ping-pong signaling
│   │   ├── stochastic_geometry.py             # PPP thinning SINR coverage, ASE & network EE sweep
│   │   ├── pareto_tuner.py                    # 2D non-dominated Pareto frontier extractor (rho_cut, z_alpha)
│   │   ├── ablation_experiments.py            # Runs all advanced innovations & generates fig7..fig8
│   │   └── plotting.py                        # IEEE-styled 300-DPI PNG & vector PDF figure suite (fig1..fig6)
│   ├── data/                                  # Generated 14-day CSV datasets & cell coordinates
│   ├── results/                               # All 14 benchmark, sweep & innovation CSV tables
│   └── plots/                                 # Generated IEEE figures (fig1..fig8 in PNG & PDF)
├── plots_and_figures/
│   ├── README_STORYBOARD.md                   # Visual storyboard displaying all 16 figures inline
│   └── 001_*.png ... 016_*.png                # Diagrams, terminal screenshots, heatmaps & plots
├── ieeetransclass/                            # Official IEEEtran.cls, bare_conf.tex, IEEEtran.bst & docs
├── report/
│   ├── main.tex                               # IEEE conference format report (Overleaf / pdflatex ready)
│   ├── IEEEtran.cls                           # Self-contained class file for compilation
│   └── figures/                               # Vector PDF & PNG figures included by main.tex
└── ppt/
    ├── IGCN_Group17_Problem2.pptx             # Technical 13-slide presentation
    └── IGCN_Group17_Problem2_Readable.pptx    # Plain-English 13-slide presentation (for general audiences)
```

---

## Visual Result Highlights

| Proactive Schedule Eliminates Wake Stalls (24h) | Wake-Up Delay Resilience ($\tau_w = 5\text{–}120\text{ s}$) |
| :---: | :---: |
| <img src="./plots_and_figures/006_sleep_schedule_24h_heatmap.png" alt="24h Sleep Schedule Heatmap" width="100%"/> | <img src="./plots_and_figures/009_wakeup_delay_and_reliability.png" alt="Wake-Up Delay vs Latency and Outage" width="100%"/> |

| MILP, RL, Multi-Level Sleep & UE Handovers | PPP Stochastic Geometry & Pareto Frontier |
| :---: | :---: |
| <img src="./plots_and_figures/014_milp_rl_multilevel_and_handovers.png" alt="MILP RL Multi-Level Sleep and Mobility" width="100%"/> | <img src="./plots_and_figures/015_ppp_stochastic_geometry_and_pareto.png" alt="PPP Stochastic Geometry and Pareto Frontier" width="100%"/> |

---

## Quickstart & Reproduction

```bash
# 1. Install dependencies
cd codes
pip install -r requirements.txt

# 2. Run core SimPy experiments, predictor sweeps, Set A/B comparisons & fig1..fig6
python run_all.py

# 3. Run advanced algorithmic innovations (MILP, Conformal, RL, SM1-SM3, PPP, Mobility, Pareto) + unit tests
python run_innovations.py

# 4. Run unit tests standalone
python -m unittest discover -s tests -v

# 5. Regenerate presentation & visual storyboard
python generate_ppt.py
python generate_storyboard.py
```

### Compiling the IEEE Report (`report/main.tex`)
- **Overleaf (Recommended):** Upload the contents of [`report/`](./report) (`main.tex`, `IEEEtran.cls`, and `figures/`) to Overleaf and compile with `pdfLaTeX`.
- **Local TeX Live / MiKTeX:** `cd report && pdflatex main.tex && pdflatex main.tex`

---

## Group Contributions

- **Aadya Rastogi (`24UEC006`):** Two-tier system model & 3GPP/EARTH parameterization, closed-form analytical derivations ($T_{\min}$, coverage saturation, Jensen-exact M/G/1-PS wake-up delay, SINR coverage), spatio-temporal traffic synthesizer, and IEEE conference report authoring.
- **Arpit Raj (`24UEC011`):** Spatio-temporal ML & conformal forecasting pipelines (`ST-MLP`, `ST-HGBR`, `MG_Ensemble_Conformal`, `Online_RLS`), `SimPy` discrete-event simulator, MILP/Q-Learning/multi-level sleep innovations, mobility & PPP analyzers, unit tests, visual storyboard, and presentations.

---

## References & Citations
1. Y. Zhu and S. Wang, "Joint Traffic Prediction and Base Station Sleeping for Energy Saving in Cellular Networks," *IEEE ICC*, 2021.
2. J. Lin et al., "A Data-Driven Base Station Sleeping Strategy Based on Traffic Prediction," *IEEE Trans. Netw. Sci. Eng.*, vol. 11, no. 6, pp. 5627–5643, 2024, DOI: `10.1109/TNSE.2021.3109614`.
3. G. Auer et al., "How much energy is needed to run a wireless network?," *IEEE Wireless Commun.*, vol. 18, no. 5, pp. 40–49, Oct. 2011.
4. 3GPP TR 38.901, "Study on channel model for frequencies from 0.5 to 100 GHz," Rel. 16, 2020.
5. Team SimPy (`simpy.readthedocs.io`), SciPy (`scipy.optimize.milp` / HiGHS), and scikit-learn.
