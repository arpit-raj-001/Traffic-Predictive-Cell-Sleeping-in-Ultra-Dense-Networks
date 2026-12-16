# IGCN Project — Group 17 (Problem 2)
## Traffic-Predictive Cell Sleeping in Ultra-Dense Networks

- **Group Number:** 17
- **Members:** Aadya Rastogi (`24UEC006`), Arpit Raj (`24UEC011`)
- **Course Instructor:** Purnendu Karmakar
- **Language / Frameworks:** Python 3.13, SimPy, NumPy, SciPy, Pandas, scikit-learn, Matplotlib, python-pptx

---

## 1. Directory Structure

```text
mywork/
├── codes/
│   ├── src/
│   │   ├── config.py              # Parameter Set A (Urban Dense) & Set B (Suburban Moderate)
│   │   ├── traffic_generator.py   # 14-day multi-zone spatio-temporal UDN dataset generator
│   │   ├── analytics.py           # Closed-form derivations (T_min, power, M/G/1-PS+wake delay, SINR)
│   │   ├── predictor.py           # SeasonalNaive, RidgeAR, T-MLP, ST-MLP, ST-HGBR benchmarks
│   │   ├── simpy_udn.py           # SimPy discrete-event UDN simulator & TP-Sleep scheduler
│   │   └── plotting.py            # IEEE-styled 300-DPI PNG & vector PDF figure generator
│   ├── data/                      # Generated 14-day traffic & topology CSVs (Set A & Set B)
│   ├── results/                   # Numerical experiment & sweep CSV tables
│   ├── plots/                     # Generated figures (PNG & PDF)
│   ├── run_all.py                 # Master script running all experiments and plots
│   ├── generate_ppt.py            # Generates the 13-slide PowerPoint deck
│   ├── requirements.txt
│   └── README.md
├── ieeetransclass/                # Official IEEEtran LaTeX class & BibTeX styles
├── report/
│   ├── main.tex                   # IEEE conference report (Overleaf / pdflatex ready)
│   ├── IEEEtran.cls               # Local copy for one-click Overleaf upload
│   └── figures/                   # Vector PDF & PNG figures referenced by main.tex
└── ppt/
    └── IGCN_Group17_Problem2.pptx # Final 13-slide presentation (including contribution slide)
```

---

## 2. Setup & Installation

Install Python 3.10+ and the dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## 3. Reproducing All Datasets, Simulations, and Plots

Run the master pipeline from `mywork/codes/`:

```bash
python run_all.py
```

This executes in ~90–120 seconds and automatically produces:
1. **Datasets** in `data/`: `Set_A_Urban_Dense_traffic.csv`, `Set_A_Urban_Dense_topology.csv`, `Set_B_Suburban_Moderate_traffic.csv`, `Set_B_Suburban_Moderate_topology.csv`.
2. **Numerical Result Tables** in `results/`:
   - `predictor_benchmark_setA.csv`
   - `predictor_horizon_sweep.csv` & `predictor_window_sweep.csv`
   - `simpy_nominal_setA.csv` & `simpy_nominal_setB.csv`
   - `simpy_load_sweep.csv`, `simpy_wakeup_sweep.csv`, `simpy_margin_sweep.csv`
   - `analytical_vs_simpy_threshold.csv`
3. **Publication Figures** in `plots/` and `../report/figures/`:
   - `fig1_topology_and_traffic.(png|pdf)`
   - `fig2_predictor_performance.(png|pdf)`
   - `fig3_energy_efficiency_vs_load.(png|pdf)`
   - `fig4_wakeup_delay_reliability.(png|pdf)`
   - `fig5_analytical_validation_and_margin.(png|pdf)`
   - `fig6_param_set_comparison.(png|pdf)`

To regenerate the 13-slide presentation deck:

```bash
python generate_ppt.py
```

---

## 4. Compiling the IEEE Conference Report (`main.tex`)

### Option A: Overleaf (Recommended)
1. Zip the contents of `mywork/report/` (`main.tex`, `IEEEtran.cls`, and `figures/`).
2. Upload to [Overleaf](https://www.overleaf.com/) as a new project and compile with `pdfLaTeX`.

### Option B: Local TeX Live / MiKTeX
```bash
cd ../report
pdflatex main.tex
pdflatex main.tex
```

---

## 5. External References & Attributions
- Y. Zhu and S. Wang, "Joint Traffic Prediction and Base Station Sleeping for Energy Saving in Cellular Networks," *IEEE ICC*, 2021.
- J. Lin et al., "A Data-Driven Base Station Sleeping Strategy Based on Traffic Prediction," *IEEE Trans. Netw. Sci. Eng.*, vol. 11, no. 6, pp. 5627–5643, 2024, DOI: `10.1109/TNSE.2021.3109614`.
- G. Auer et al., "How much energy is needed to run a wireless network?," *IEEE Wireless Commun.*, 2011 (EARTH BS power model).
- 3GPP TR 38.901 (UMi / UMa pathloss models), SimPy (`simpy.readthedocs.io`), and scikit-learn (`MLPRegressor`, `HistGradientBoostingRegressor`).
