# CSE490D Project
**Pressure-Conditioned Passing Efficiency, Network Resilience, and Attacking Performance in Football**

This folder holds the full code for the research proposal. It runs end to end on the Hudl StatsBomb open data:
**Euro 2020** is used only to fit the models, and **Euro 2024** is the tournament that is analysed. Every phase
saves its figures (`.png`), tables (`.csv`) and a text log (`.txt`) in `outputs/`.

---

## 1. Setup on a Mac (VS Code)

Open the folder **CSE490D Project** in VS Code, then open a terminal (**Terminal → New Terminal**) and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code, press **⌘⇧P → "Python: Select Interpreter"** and choose `./.venv/bin/python`.

> **Python 3.15 note.** The code itself works on Python 3.10 and newer. If `pip install` fails because a
> package (numpy, scipy, statsmodels or scikit-learn) has no ready-made wheel for your Python version yet,
> create the environment with an older Python instead:
> `brew install python@3.13` and then `python3.13 -m venv .venv`, and repeat the steps above.

You do **not** need to download the data by hand. Phase 1 fetches it from StatsBomb's GitHub (about 130 MB
on disk after compression) and only downloads files that are missing, so you can run it again safely.

## 2. Run everything

```bash
python run_all.py            # all 9 phases, about 3-4 minutes on an M-series Mac
python run_all.py --from 4   # restart from phase 4 (earlier outputs must exist)
python run_all.py --only 8   # run one phase
```

Or run any phase file on its own in VS Code (▶ button), in order: `01_…` to `09_…`.
**Start reading the results at `outputs/09_report/final_results_report.txt`.**

## 3. Folder structure

```
CSE490D Project/
├── config.py                  all constants from the proposal (IDs, rules, model settings)
├── run_all.py                 runs phases 1-9 in order
├── requirements.txt
├── 01_download_data.py        Phase 1  download + cache JSON (events, lineups, 360)
├── 02_eda_cleaning.py         Phase 2  EDA + cleaning: which data is used / removed
├── 03_fit_xt.py               Phase 3  xT grid (16 × 12) fitted on Euro 2020
├── 04_fit_pass_model.py       Phase 4  pass-probability model: σ, λ by maximum likelihood (Euro 2020)
├── 05_score_euro2024.py       Phase 5  p, pitch control, ΔxT, value added for Euro 2024 passes
├── 06_team_windows.py         Phase 6  10-minute team windows, the 3 verdict metrics, bootstrap CIs
├── 07_network_resilience.py   Phase 7  weighted passing networks, R_T, R_R, key players
├── 08_statistical_analysis.py Phase 8  mixed-effects models, Models 1-3, benchmarks, sensitivity
├── 09_final_report.py         Phase 9  final text report + key results table
├── src/
│   ├── utils.py               logging, plotting helpers, correlation heatmaps, pitch drawing
│   ├── preprocess.py          JSON → tables, 360 join, coverage check, exclusion funnel
│   ├── models.py              xT (Karun Singh) and the Spearman control model + calibration
│   ├── windows.py             windows, match state, window metrics, bootstrap
│   └── network.py             global efficiency, betweenness, removal ratios, Grund centralisation
├── data/
│   ├── raw/                   downloaded StatsBomb files (.json.gz)
│   └── processed/             cleaned tables (.pkl), fitted xT grid and model parameters
└── outputs/
    ├── 01_download/ … 09_report/   figures, csv tables and txt logs for every phase
```

## 4. What each phase produces

| Phase | Main outputs (in `outputs/<phase>/`) |
|---|---|
| 01 download | `file_inventory.csv`, `download_summary.csv`, size chart |
| 02 EDA and cleaning | per tournament: **`pass_exclusion_funnel.csv/.png`** (what is removed and why), `removed_passes_by_reason.png`, event / pass type and outcome bar charts, missing-value chart, histograms (pass length, duration, ball speed, nearest opponent, visible area), pressure-definition comparison, 360 coverage per match, pitch maps of where passes are assessable, **pass-feature correlation matrix + heatmap**; `data_used_vs_removed.txt`, `dataset_summary_both_tournaments.csv` |
| 03 xT | `xt_grid.csv`, component grids, convergence, pitch maps |
| 04 pass model | coarse and fine **grid-search heatmaps**, likelihood profile in λ, `fitted_parameters.json`, calibration tables and curves (raw / recalibrated / Spearman values), Brier and accuracy charts, p-feature correlation heatmap |
| 05 pass values | out-of-sample calibration on Euro 2024, p by outcome, VA / ΔxT histograms, pitch maps, top-25 pass tables, `euro2024_pass_values.csv`, correlation heatmap |
| 06 windows | eligibility funnel, **verdict counts (good / inconclusive / bad)**, forest plot of every window's pass efficiency with its CI, histograms with cut-off lines, metrics over the match, pressure scatter plots, team rankings, player per-90 tables and position box plots, **window correlation heatmap** |
| 07 network | R_T vs R_R scatter, dependence histogram, removal box plots, **Ichinose benchmark**, key-player ranking (top 20 chart), team dependence, example network on a pitch, correlation heatmap |
| 08 statistics | Analysis 1 tables and forest plots, share of windows rated good, interaction with match state, `under_pressure` benchmark, **sensitivity forest plot**, Analysis 2 table and scatter, **Models 0-3 MAE/RMSE**, Model 3 − Model 2 per fold, coefficients, predicted-vs-actual, model-feature correlation heatmap |
| 09 report | `final_results_report.txt`, `key_results.csv`, `outputs_index.csv` (list of every output file) |

The five results promised in Section 6 of the proposal are in the report:
**(1)** fitted σ and λ, calibration gap and Brier score; **(2)** efficiency under pressure and the share of windows
rated good; **(3)** targeted vs random retained efficiency and the key players; **(4)** change in xT per possession
per +10 pp of R_T; **(5)** held-out MAE and RMSE for Model 2 vs Model 3.

## 5. How the code follows the proposal

* **Cleaning (Sections 3, 4.1).** Set pieces are removed, as are outcomes a control model cannot judge
  (out, offside, unknown, injury clearance). A pass is *assessable* only if it has a 360 frame and the visible area
  covers the passer, the target and five points along the line between them. A 3 m-inside version is kept as the
  strict sensitivity. A pass is *pressured* if a visible opponent is within 2 m of the passer. Windows are 10
  minutes long in regulation time; the last window of each half includes stoppage time.
* **Pass probability (4.2).** Ball time T comes from the recorded duration, or length / 15 m/s when the duration is
  implausible. Player arrival is t_j = 0.7 + d_j / 5. P_int follows a logistic CDF with s = √3·σ/π. Control
  follows Lecture 10's Equation 5, summed over each team and stepped with an exponential update. The passer is
  excluded. σ and λ come from a coarse and then a fine NLL grid search on Euro 2020. The worked example in Figure 2
  of the proposal (p = 0.74) is reproduced at the start of phase 4 as a check.
* **xT and value added (4.3).** Karun Singh's position-based xT on a 16 × 12 grid, implemented as in the class
  notebook. VA = PC(R_f)·xT(R_f) − PC(R_i)·xT(R_i), where PC(R_i) uses T = 0 with the passer included.
* **Verdict metrics (4.4).** Σk/Σp, Σ(k−p)·ΔxT per possession, and mean VA, each with a 95% bootstrap interval
  (1,000 resamples of passes). A window is rated good or bad only when the interval excludes the cut-off.
* **Networks (4.5).** Edges are completed passes, each weighted by its p. Distance = 1/w, global efficiency uses the
  original N, and Floyd-Warshall finds the shortest paths. R_T removes the player with the highest betweenness;
  R_R is the exact average over all single removals. Two-player removal is the sensitivity check.
* **Statistics (5).** statsmodels `MixedLM` with random intercepts for team and for team-in-match. It falls back to
  OLS with match-clustered standard errors if a model does not converge, and the method used is written in every
  table. Models 1-3 use 10 × 5-fold cross-validation with whole matches held out.

## 6. Changes from the proposal, and why

1. **Recalibrating p (added).** The physics model with fitted σ and λ predicts about 73% completion on Euro 2020,
   but the actual rate is 88%, a gap of about 15 points. Lecture 10 shows the same kind of gap. Pass efficiency
   compares Σk with Σp, so with that bias almost every window would come out "good". A two-parameter logistic
   recalibration, p* = 1/(1+exp(−(a + b·logit p))), is therefore fitted **on Euro 2020 only** and applied unchanged
   to Euro 2024, where the gap falls to under 1 point. The raw-p results are reported as a sensitivity check. Turn
   the step off with `USE_RECALIBRATION = False` in `config.py`.
2. **λ is weakly identified.** The likelihood is almost flat for λ ≥ 4, so the maximum sits at the top of the grid.
   The λ profile plot shows this, and the Spearman-parameter sensitivity gives almost the same results.
3. **The "> 50% pressured" rule.** Only about 1% of windows pass it, because about 23% of passes are pressured. It is
   still reported, alongside the continuous pressure share (per +10 pp) and a median split.
4. **xT implementation.** The xT grid is built with the class-notebook implementation of Singh's method rather than
   the socceraction package. The model is the same, with no extra dependency.

## 7. Troubleshooting

* **`FileNotFoundError: ... .pkl`**: an earlier phase has not run yet. Use `python run_all.py`.
* **SSL or certificate errors when downloading**: run `pip install --upgrade certifi`, then try again.
* **Download interrupted**: rerun phase 1. Files already downloaded are skipped.
* **Changing a rule** (window length, 2 m radius, eligibility thresholds, bootstrap size …): edit `config.py`
  and rerun from the phase that uses it.

Data: Hudl StatsBomb Open Data. If you publish the work, credit StatsBomb as the data source.
