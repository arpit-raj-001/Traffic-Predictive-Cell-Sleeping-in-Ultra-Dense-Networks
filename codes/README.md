# IGCN Project — Group 17 (`codes/` Reference)
## Traffic-Predictive Cell Sleeping in Ultra-Dense Networks

- **Group Number:** 17 · **Members:** Aadya Rastogi (`24UEC006`), Arpit Raj (`24UEC011`)
- **Course Instructor:** Purnendu Karmakar
- **Stack:** Python 3.13, SimPy, SciPy (HiGHS MILP), NumPy, Pandas, scikit-learn, Matplotlib, Pillow, python-pptx

---

## 1. Complete Source Module Inventory (19 Python Files)

### Entry-Point Scripts
- `run_all.py` — Master pipeline running Set A & Set B traffic generation, predictor horizon/window sweeps, analytical vs. SimPy validation, wake-up latency & load sweeps, and exporting `fig1`–`fig6`.
- `run_innovations.py` — Runs the advanced algorithmic innovation suite (Multi-Graph Conformal Ensemble, Online RLS, Exact SciPy MILP, Q-Learning, 3GPP NR SM1–SM3 multi-level sleep, UE Mobility handovers, PPP Stochastic Geometry, Pareto optimization), exports `fig7`–`fig8`, and executes the `unittest` suite.
- `generate_ppt.py` — Generates the 13-slide plain-English presentation in `../ppt/`.
- `generate_storyboard.py` — Executes pipelines, captures authentic terminal screenshot PNGs, renders architecture/heatmap/breakdown figures, and populates `../plots_and_figures/`.

### Core Modeling & Simulation (`src/`)
- `src/config.py` — `NetworkConfig` dataclass and presets for Parameter Set A (Urban Dense) & Parameter Set B (Suburban Moderate).
- `src/traffic_generator.py` — Perturbed-grid `UDNTopology` builder and 14-day multi-zone spatio-temporal cellular traffic synthesizer.
- `src/real_dataset_adapter.py` — External CSV/CDR spatial grid aggregator, linear missing-slot resampler, and statistical similarity audits (`ks_2samp`, `wasserstein_distance`, diurnal correlation).
- `src/spatial_graph.py` — Multi-graph bundle (Gaussian distance, symmetric k-NN, interference-coupled $d^{-3.19}$), normalized symmetric Laplacian, multi-hop diffused signals, and Moran's $I$ autocorrelation.
- `src/analytics.py` — 3GPP TR 38.901 UMi/UMa pathloss, Monte-Carlo SINR capacities, break-even $T_{\min}$, coverage-saturated power, Jensen-exact M/G/1-PS + quadratic wake-up delay, and stochastic SINR coverage.
- `src/predictor.py` — Benchmarks `SeasonalNaive`, `RidgeAR`, `T_MLP`, `ST_MLP`, and `ST_HGBR`.
- `src/deep_predictors.py` — Stacked Multi-Graph Ensemble (`MLP + HGBR`) with finite-sample Split-Conformal prediction intervals (`MG_Ensemble_Conformal`) and online Recursive Least Squares (`Online_RLS`).
- `src/simpy_udn.py` — Discrete-event `simpy.Environment` simulator modeling Poisson flows, neighbor-first offloading, finite wake-up stalls $\tau_w$, and 5 policies.
- `src/sleep_policies.py` — Object-oriented `BaseSleepPolicy` library: `DistanceAwareGreedyPolicy`, `HysteresisDwellPolicy`, `ConformalTPSleepPolicy`, and `QLearningSleepPolicy`.
- `src/milp_optimizer.py` — Exact Mixed-Integer Linear Programming (`scipy.optimize.milp`) joint BS activation and traffic-routing solver.
- `src/multi_level_sleep.py` — 3GPP NR 4-state sleep depth model (`SM1_Micro`, `SM2_Light`, `SM3_Deep`) and two-timescale DTX + deep sleep simulator.
- `src/handover_mobility.py` — Random-waypoint pedestrian/vehicular UE mobility simulator tracking forced sleep handovers, ping-pong ratio, and RRC signaling overhead.
- `src/stochastic_geometry.py` — PPP-thinned UDN Monte-Carlo analyzer computing broadband SINR coverage, Area Spectral Efficiency (ASE), and EE vs. active BS density $\lambda_{\text{act}}$.
- `src/pareto_tuner.py` — Multi-objective grid search extracting the 2D non-dominated Pareto frontier over $(\rho_{\mathrm{cut}}, z_\alpha)$.
- `src/ablation_experiments.py` — Orchestrates all advanced innovation experiments and outputs `fig7` & `fig8`.
- `src/plotting.py` — Publication-grade 300-DPI PNG & vector PDF figure suite (`fig1`–`fig6`).

### Automated Tests (`tests/`)
- `tests/test_udn_suite.py` — 6 `unittest` cases validating $T_{\min}$ scaling, graph row-normalization, MILP coverage/offload constraints, multi-level break-even ordering, coverage bounds, and SimPy energy savings.

---

## 2. Execution Commands

```bash
pip install -r requirements.txt
python run_all.py
python run_innovations.py
python -m unittest discover -s tests -v
python generate_ppt.py
```
