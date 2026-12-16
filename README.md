# Traffic-Predictive Cell Sleeping in Ultra-Dense Networks (UDNs)

> **IGCN Course Project — Group 17 | Problem 2**  
> **Domain:** Energy Efficiency & Network Control  
> **Group Members:** Aadya Rastogi (`24UEC006`) · Arpit Raj (`24UEC011`)  
> **Course Instructor:** Purnendu Karmakar  

---

## Overview

Ultra-dense small-cell deployments (UDNs) deliver high area spectral efficiency for 5G and beyond-5G networks, yet suffer from severe energy waste during off-peak hours because static circuit power ($P_0$) dominates base station (BS) energy consumption even at near-zero traffic load. Conventional **reactive** cell-sleeping schemes (fixed-threshold and hysteresis rules) decide sleep/wake transitions from past slot utilization; when hardware wake-up latency ($\tau_w = 30\text{–}120\text{ s}$) coincides with sudden demand ramps, reactive policies trigger severe user-plane queuing stalls, elevated QoS outage, and costly offloading onto high-power macro base stations (MBSs).

This project develops **TP-Sleep**, a **traffic-predictive proactive cell sleeping** framework combining:
1. **Multi-Zone Spatio-Temporal Traffic Synthesis** across 14 days (15-min slots) with functional zones, spatial spillover, and burst surges.
2. **Spatio-Temporal ML Forecasting (`ST-MLP` & `ST-HGBR`)** achieving **7.70% MAPE** ($R^2 = 0.9773$), outperforming temporal-only baselines.
3. **Closed-Form Analytical Bounds** for break-even sleep duration $T_{\min}$, coverage-saturated energy savings, Jensen-exact M/G/1-PS + wake-up transient delay, and stochastic SINR coverage.
4. **Discrete-Event `SimPy` UDN Simulation** modeling >100,000 Poisson user flows per run, 3GPP TR 38.901 UMi/UMa capacities, EARTH affine power with switching energy $E_{\text{sw}}$, neighbor-first offloading, and proactive pre-wakeup.
5. **Cross-Scenario Sensitivity & Reproduction** comparing **Parameter Set A (Urban Dense)** vs. **Parameter Set B (Suburban Moderate)**.

<p align="center">
  <img src="./plots_and_figures/001_system_architecture_and_power_model.png" alt="Two-Tier UDN Architecture and BS Power State Machine" width="95%"/>
</p>

> **Visual Walkthrough:** Browse all 13 diagrams, terminal outputs, and experimental plots sequentially in [`plots_and_figures/README_STORYBOARD.md`](./plots_and_figures/README_STORYBOARD.md).

---

## Key Quantitative Results

| Metric | Always-On | Fixed Threshold | Hysteresis Threshold | **TP-Sleep (Proposed)** | Oracle Bound |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Set A: Total Energy (kWh)** | 35.56 | 32.56 | 32.73 | **32.38** | 31.66 |
| **Set A: Total / SBS Energy Saving** | 0.00% / 0.00% | 8.44% / 32.06% | 7.95% / 31.29% | **8.94% / 27.65%** | 10.95% / 34.75% |
| **Set A: Energy Efficiency (Mbits/J)** | 0.717 | 0.783 | 0.779 | **0.787** | 0.805 |
| **Set A: Mean / 95% Delay (ms)** | 173.2 / 764.1 | 206.1 / 785.7 | 202.8 / 783.6 | **175.6 / 765.3** | 178.3 / 766.6 |
| **Set A: Outage Prob. / Wake Misses** | 10.58% / 0.00% | 12.92% / 20.29% | 12.82% / 20.28% | **11.94% / 0.05%** | 12.77% / 0.00% |
| **Set B: Total / SBS Energy Saving** | 0.00% / 0.00% | 10.34% / 36.89% | 10.06% / 36.57% | **11.29% / 32.91%** | 11.87% / 37.99% |
| **Set B: Mean Delay / EE (Mbits/J)** | 231.9 ms / 0.417 | 287.7 ms / 0.465 | 279.1 ms / 0.463 | **235.7 ms / 0.470** | 239.1 ms / 0.473 |

### Why TP-Sleep Outperforms Reactive Policies
- **Eliminates Wake-Up Latency Stalls:** Proactive pre-wakeup triggers hardware warm-up $\tau_w$ seconds before slot boundaries, reducing wake misses from `20.29%` to `0.05%` (Set A) and `0.00%` (Set B). At $\tau_w = 120\text{ s}$, `FixedThreshold` mean delay surges to **615.4 ms** while `TP-Sleep` stays flat at **176.1 ms**.
- **Avoids the MBS Power-Slope Penalty:** The umbrella MBS has a load-dependent power slope of $\Delta_p^M P_{\text{tx}}^M = 188\text{ W}/\rho$ vs. $4\text{ W}/\rho$ for an SBS ($47\times$ asymmetry). By prioritizing neighbor-SBS offloading (`<= 65%`), `TP-Sleep` uses less total grid energy (`32.38 kWh` vs. `32.56 kWh`) than `FixedThreshold` despite higher active SBS availability.

---

## Repository Structure

```text
.
├── README.md                                  # Complete project documentation (this file)
├── codes/
│   ├── README.md                              # Code-level execution & module reference
│   ├── requirements.txt                       # Python package dependencies
│   ├── run_all.py                             # Master simulation, ML training, sweep & plotting script
│   ├── generate_ppt.py                        # Automated 13-slide PowerPoint generator
│   ├── generate_storyboard.py                 # Runs all scripts, captures console screenshots & builds storyboard
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py                          # Parameter Set A (Urban Dense) & Set B (Suburban Moderate)
│   │   ├── traffic_generator.py               # 14-day multi-zone UDN traffic synthesizer & spatial graph
│   │   ├── analytics.py                       # 3GPP SINR capacities & closed-form energy/delay/coverage bounds
│   │   ├── predictor.py                       # SeasonalNaive, RidgeAR, T-MLP, ST-MLP, ST-HGBR models
│   │   ├── simpy_udn.py                       # Discrete-event SimPy UDN simulator & TP-Sleep scheduler
│   │   └── plotting.py                        # IEEE-styled 300-DPI PNG & vector PDF figure suite
│   ├── data/                                  # Generated 14-day CSV datasets & cell coordinates
│   ├── results/                               # All numerical benchmark & sensitivity sweep CSVs
│   └── plots/                                 # Generated IEEE figures (fig1..fig6 in PNG & PDF)
├── plots_and_figures/
│   ├── README_STORYBOARD.md                   # Visual storyboard displaying all 13 figures in sequence
│   └── 001_*.png ... 013_*.png                # Diagrams, terminal screenshots, heatmaps & plots
├── ieeetransclass/                            # Official IEEEtran.cls, bare_conf.tex, IEEEtran.bst & docs
├── report/
│   ├── main.tex                               # IEEE conference format report (Overleaf / pdflatex ready)
│   ├── IEEEtran.cls                           # Self-contained class file for compilation
│   └── figures/                               # Vector PDF & PNG figures included by main.tex
└── ppt/
    └── IGCN_Group17_Problem2.pptx             # Final 13-slide presentation (including contribution slide)
```

---

## System Model & Analytical Derivations

### 1. Deployment Scenarios (`src/config.py`)
| Parameter | Set A (`Urban Dense`) | Set B (`Suburban Moderate`) |
| :--- | :---: | :---: |
| Area Side $L$ / Small Cells $N_{\text{SBS}}$ | `1000 m` ($1.0\text{ km}^2$) / `16` | `1400 m` ($1.96\text{ km}^2$) / `12` |
| Neighbor Coverage Radius $R_{\text{cov}}$ | `420 m` | `620 m` |
| Bandwidth ($B_{\text{SBS}}, B_{\text{MBS}}$) | `20 MHz`, `20 MHz` | `15 MHz`, `20 MHz` |
| SBS Static / Sleep / Wake Power | `11.2 W` / `1.2 W` / `12.5 W` | `12.8 W` / `1.5 W` / `12.5 W` |
| Switching Energy $E_{\text{sw}}$ / Wake Delay $\tau_w$ | `140 J` / `30 s` | `180 J` / `45 s` |
| Mean SBS / MBS Capacity | `45.09 Mbps` / `105.44 Mbps` | `31.67 Mbps` / `93.14 Mbps` |
| **Break-Even Sleep Time $T_{\min}$** | **`47.90 s`** | **`59.73 s`** |

### 2. Closed-Form Theoretical Bounds (`src/analytics.py`)
- **Break-Even Sleep Duration:** Sleeping saves net energy over dwell $T_s$ only when static circuit savings exceed switching and wake-up transient overhead:
  $$T_{\min} = \frac{E_{\mathrm{sw}} + (P_{\mathrm{wake}} - P_{\mathrm{sleep}})\tau_w}{P_0 - P_{\mathrm{sleep}}}$$
- **Coverage-Saturated Sleeping Fraction:** Spatial neighbor guard ($k_{\min} \ge 1$) and MBS offload cap saturate simultaneous sleeping probability at $f_{\max} \approx 0.44$:
  $$p_{\mathrm{sleep}}(\rho_{\mathrm{th}}) = f_{\max}\left(1 - \exp\!\left(-\frac{\mathbb{P}(\rho < \rho_{\mathrm{th}})}{f_{\max}}\right)\right)$$
- **Jensen-Exact M/G/1-PS + Quadratic Wake-Up Delay:** Evaluating per-slot utilization expectation plus arrivals during $[0, \tau_w)$ on reactive wake-miss slots yields:
  $$D_{\mathrm{total}} = \mathbb{E}_t\!\left[\frac{\bar{F}}{C_{\mathrm{eff},t}(1 - \rho_{\mathrm{eff},t})}\right] + \frac{p_{\mathrm{miss}}\tau_w^2}{2T_{\mathrm{slot}}}$$

---

## Spatio-Temporal Traffic Forecasting (`src/predictor.py`)

Each cell in the 14-day synthetic trace (`1,344` slots, split 7 days train / 3 days val / 4 days test) belongs to one of four functional zones (`commercial`, `residential`, `transit`, `mixed`) with Gaussian kernel spatial graph spillover $W_{ij} \propto \exp(-d_{ij}^2 / 2\ell^2)$ and localized flash-crowd bursts.

| Model | Features Used | RMSE (Mbps) | MAE (Mbps) | NRMSE (%) | MAPE (%) | $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SeasonalNaive` | Last slot + 24h lag | 2.746 | 1.377 | 16.51% | 11.74% | 0.9572 |
| `RidgeAR` | Temporal lags + calendar | 2.564 | 1.415 | 15.42% | 13.84% | 0.9627 |
| `T_MLP` | Temporal-only 64–32 MLP | 2.009 | 0.978 | 12.08% | 9.37% | 0.9771 |
| **`ST_MLP`** | **Temporal + Spatial Graph Lags** | **1.998** | **0.902** | **12.01%** | **7.70%** | **0.9773** |
| **`ST_HGBR`** | **Temporal + Spatial Graph Trees** | **1.979** | **0.902** | **11.90%** | **8.28%** | **0.9777** |

<p align="center">
  <img src="./plots_and_figures/005_predictor_horizon_and_window_ablation.png" alt="Predictor Horizon and Lookback Window Ablation" width="95%"/>
</p>

---

## Visual Result Highlights

| Proactive Schedule Eliminates Wake Stalls (24h) | Wake-Up Delay Resilience ($\tau_w = 5\text{–}120\text{ s}$) |
| :---: | :---: |
| <img src="./plots_and_figures/006_sleep_schedule_24h_heatmap.png" alt="24h Sleep Schedule Heatmap" width="100%"/> | <img src="./plots_and_figures/009_wakeup_delay_and_reliability.png" alt="Wake-Up Delay vs Latency and Outage" width="100%"/> |

| Analytical vs. SimPy & Margin Trade-Off | Urban Dense (Set A) vs. Suburban Mod. (Set B) |
| :---: | :---: |
| <img src="./plots_and_figures/010_analytical_validation_and_safety_margin.png" alt="Analytical Validation and Safety Margin" width="100%"/> | <img src="./plots_and_figures/011_setA_vs_setB_scenario_comparison.png" alt="Set A vs Set B Comparison" width="100%"/> |

---

## Module-by-Module Code Guide

- [`codes/src/config.py`](./codes/src/config.py) — Immutable `NetworkConfig` dataclass and presets `get_urban_dense_config()` (Set A) & `get_suburban_moderate_config()` (Set B).
- [`codes/src/traffic_generator.py`](./codes/src/traffic_generator.py) — Builds perturbed grid `UDNTopology`, spatial graph `adj_weights`, `neighbor_mask`, and generates reproducible 14-day CSV traffic traces.
- [`codes/src/analytics.py`](./codes/src/analytics.py) — Computes 3GPP UMi/UMa pathloss, Monte-Carlo spatial SINR cell capacities, $T_{\min}$, analytical single-cell power/delay, and coverage probability.
- [`codes/src/predictor.py`](./codes/src/predictor.py) — Builds multi-scale temporal + spatial neighbor graph lag features (`build_spatiotemporal_features`) and benchmarks all 5 predictors.
- [`codes/src/simpy_udn.py`](./codes/src/simpy_udn.py) — Implements `_select_sleep_set_predictive()` (coverage-safe greedy selection + neighbor-first offload) and `run_simpy_policy()` (`simpy.Environment` flow simulator).
- [`codes/src/plotting.py`](./codes/src/plotting.py) — Generates publication-grade 300-DPI PNG and vector PDF figures (`fig1`–`fig6`).
- [`codes/run_all.py`](./codes/run_all.py) — Orchestrates dataset generation, predictor sweeps ($H$, $W$), SimPy nominal/load/$\tau_w$/$z_\alpha$/$\rho_{\text{th}}$ sweeps, Set B reproduction, and plot exports.
- [`codes/generate_ppt.py`](./codes/generate_ppt.py) — Builds the 13-slide widescreen presentation [`ppt/IGCN_Group17_Problem2.pptx`](./ppt/IGCN_Group17_Problem2.pptx).
- [`codes/generate_storyboard.py`](./codes/generate_storyboard.py) — Executes `run_all.py` & `generate_ppt.py`, renders PowerShell terminal output screenshots, creates architecture/heatmap/breakdown figures, and outputs `001`–`013` into [`plots_and_figures/`](./plots_and_figures).

---

## Quickstart & Reproduction

### 1. Install Dependencies
```bash
cd codes
pip install -r requirements.txt
```

### 2. Run Full Simulations, Plots & Datasets
```bash
python run_all.py
```
Outputs are written automatically to `codes/data/`, `codes/results/`, `codes/plots/`, and `report/figures/`.

### 3. Regenerate Presentation & Visual Storyboard
```bash
python generate_ppt.py
python generate_storyboard.py
```

### 4. Compile IEEE Conference Report (`report/main.tex`)
- **Overleaf (Recommended):** Upload the contents of [`report/`](./report) (`main.tex`, `IEEEtran.cls`, and `figures/`) to Overleaf and compile with `pdfLaTeX`.
- **Local TeX Live / MiKTeX:**
  ```bash
  cd report
  pdflatex main.tex
  pdflatex main.tex
  ```

---

## Group Contributions

- **Aadya Rastogi (`24UEC006`):** Two-tier system model & 3GPP/EARTH parameterization, closed-form analytical derivations ($T_{\min}$, coverage saturation, Jensen-exact M/G/1-PS wake-up delay, SINR coverage), spatio-temporal traffic synthesizer, and IEEE conference report authoring.
- **Arpit Raj (`24UEC011`):** Spatio-temporal ML forecasting pipeline (`ST-MLP` / `ST-HGBR` & horizon/window ablations), `SimPy` discrete-event UDN simulator & `TP-Sleep` controller, Set A vs. Set B sensitivity sweeps, plotting suite, and 13-slide presentation deck.

---

## References & Citations
1. Y. Zhu and S. Wang, "Joint Traffic Prediction and Base Station Sleeping for Energy Saving in Cellular Networks," *IEEE International Conference on Communications (ICC)*, 2021.
2. J. Lin, Y. Chen, H. Zheng, M. Ding, P. Cheng, and L. Hanzo, "A Data-Driven Base Station Sleeping Strategy Based on Traffic Prediction," *IEEE Transactions on Network Science and Engineering*, vol. 11, no. 6, pp. 5627–5643, 2024, DOI: `10.1109/TNSE.2021.3109614`.
3. G. Auer et al., "How much energy is needed to run a wireless network?," *IEEE Wireless Communications*, vol. 18, no. 5, pp. 40–49, Oct. 2011.
4. 3GPP TR 38.901, "Study on channel model for frequencies from 0.5 to 100 GHz," Rel. 16, 2020.
5. Team SimPy (`simpy.readthedocs.io`) and scikit-learn (`MLPRegressor`, `HistGradientBoostingRegressor`).
