"""
PHASE 8 - Statistical analysis (Section 5).

Analysis 1 (RQ1): pressure vs pass efficiency, xT over expected, decision value
           and retained efficiency. Mixed-effects regression (random intercepts for
           team and for team-in-match), adjusted for match state, match time and pass
           volume; interaction with match state; share of windows rated good.
           Pressure is coded three ways: the proposal's majority rule (> 50 %),
           the continuous share (per +10 pp) and a median split.
Analysis 2 (RQ3): change in net xT per possession per +10 pp of targeted retained
           efficiency (95 % CI); repeated for pass efficiency and xT over expected.
Model comparison (RQ4): Models 1-3, repeated grouped cross-validation with whole
           matches held out; MAE and RMSE.
Benchmarks and sensitivities: StatsBomb under_pressure tag, strict coverage,
           path-based p, raw (uncalibrated) p, Spearman parameters, 5-minute-offset
           windows, looser/stricter eligibility.

Outputs: outputs/08_statistics/
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from src.utils import Logger, PALETTE, correlation_outputs, load_pickle, phase_dir, savefig

warnings.filterwarnings("ignore")
OUT = phase_dir("08_statistics")
TAG = C.ANALYSIS_TAG
CONTROLS = "share_leading + share_trailing + window + volume_10"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["pressure_10"] = d.pressure_share * 10           # +1 = +10 percentage points
    d["under_10"] = d.under_pressure_share * 10
    d["volume_10"] = d.n_open_play_attempts / 10
    d["high_median"] = (d.pressure_share > d.pressure_share.median()).astype(int)
    d["under_median"] = (d.under_pressure_share > d.under_pressure_share.median()).astype(int)
    if "RT_pct" in d:
        d["RT_10"] = d.RT_pct / 10
    return d


def fit(df, formula):
    """Mixed model with team and team-in-match intercepts; OLS with match-clustered SEs as fallback."""
    cols = [c for c in df.columns if c in formula]
    d = df.dropna(subset=cols)
    try:
        # team_match is a text column, so patsy treats it as a categorical factor
        md = smf.mixedlm(formula, d, groups=d["team_id"], vc_formula={"team_match": "0 + team_match"})
        res = md.fit(reml=True, method="lbfgs")
        if not res.converged or not np.all(np.isfinite(res.bse.values[:len(res.fe_params)])):
            raise RuntimeError("not converged")
        return res, "mixed effects", len(d)
    except Exception:
        res = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": d["match_id"]})
        return res, "OLS (match-clustered SE)", len(d)


def coef_row(res, term, label, method, n, **extra):
    ci = res.conf_int().loc[term]
    return {"model": label, "term": term, "estimate": res.params[term], "ci_low": ci.iloc[0],
            "ci_high": ci.iloc[1], "p_value": res.pvalues[term], "n_windows": n, "method": method, **extra}


def forest(df, title, path, xlabel="Estimate (95% CI)"):
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.45 * len(df) + 1.5)))
    y = np.arange(len(df))[::-1]
    sig = ((df.ci_low > 0) | (df.ci_high < 0)).to_numpy()
    for yi, est, lo, hi, s_ in zip(y, df.estimate, df.ci_low, df.ci_high, sig):
        ax.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="o", color="black",
                    ecolor=PALETTE["red"] if s_ else PALETTE["grey"], capsize=3)
    ax.axvline(0, color=PALETTE["grey"], ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(df.model)
    ax.set_xlabel(xlabel + "   (red = 95% CI excludes 0)")
    ax.set_title(title)
    savefig(fig, path)


# ===================================================================== analysis 1
def analysis_pressure(el, log):
    log.section("ANALYSIS 1 - PRESSURE AND EFFICIENCY (RQ1)")
    n_high = int(el.high_pressure.sum())
    log(f"Windows above the proposal's majority rule (> 50% pressured): {n_high} of {len(el)}")
    specs = [("continuous share (+10 pp)", "pressure_10"), ("median split", "high_median")]
    if n_high >= 5:
        specs.insert(0, ("majority rule (> 50%)", "high_pressure"))
    else:
        log("Too few high-pressure windows for the majority rule; continuous and median split used.")
    metrics = [("pass_eff", "pass efficiency"), ("xt_over_expected", "xT over expected"),
               ("decision_value", "decision value"), ("RT_pct", "retained efficiency R_T (%)")]
    rows = []
    for col, name in metrics:
        for slab, term in specs:
            res, meth, n = fit(el, f"{col} ~ {term} + {CONTROLS}")
            rows.append(coef_row(res, term, f"{name} | {slab}", meth, n, metric=name, pressure=slab))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "analysis1_pressure_effects.csv", index=False, float_format="%.6f")
    log(tab[["model", "estimate", "ci_low", "ci_high", "p_value", "method"]].to_string(
        index=False, float_format=lambda v: f"{v:.5f}"))
    for name in tab.metric.unique():
        sub = tab[tab.metric == name]
        forest(sub.assign(model=sub.pressure), f"Effect of pressure on {name} (adjusted)",
               OUT / f"analysis1_forest_{name.split()[0]}.png")

    # descriptive means and share rated good, by pressure group
    groups = {"median split": "high_median"}
    if n_high >= 1:
        groups["majority rule"] = "high_pressure"
    desc, good = [], []
    for gname, gcol in groups.items():
        for lev, sub in el.groupby(gcol):
            lab = f"{gname}: {'high' if lev else 'low'} (n={len(sub)})"
            desc.append({"group": lab, **{c: sub[c].mean() for c, _ in metrics}})
            good.append({"group": lab,
                         "pass efficiency good %": 100 * (sub.verdict_pass_eff == "good").mean(),
                         "xT over expected good %": 100 * (sub.verdict_xoe == "good").mean(),
                         "decision value good %": 100 * (sub.verdict_decision == "good").mean(),
                         "pass efficiency bad %": 100 * (sub.verdict_pass_eff == "bad").mean(),
                         "xT over expected bad %": 100 * (sub.verdict_xoe == "bad").mean(),
                         "decision value bad %": 100 * (sub.verdict_decision == "bad").mean()})
    pd.DataFrame(desc).to_csv(OUT / "analysis1_means_by_pressure_group.csv", index=False, float_format="%.5f")
    good = pd.DataFrame(good).set_index("group")
    good.to_csv(OUT / "analysis1_share_rated_good_by_pressure.csv", float_format="%.2f")
    log("\nShare of windows rated good / bad by pressure group (%):\n" + good.round(1).to_string())
    g = good[[c for c in good.columns if "good" in c]]
    fig, ax = plt.subplots(figsize=(10, 5))
    g.T.plot.bar(ax=ax, color=[PALETTE["blue"], PALETTE["red"], PALETTE["teal"], PALETTE["amber"]])
    ax.set_ylabel("% of windows rated good")
    ax.set_title("Share of windows rated good, by pressure group")
    plt.setp(ax.get_xticklabels(), rotation=0)
    savefig(fig, OUT / "analysis1_share_rated_good.png")

    fig, axs = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, (col, name) in zip(axs, metrics):
        ax.boxplot([el.loc[el.high_median == 0, col].dropna(), el.loc[el.high_median == 1, col].dropna()],
                   tick_labels=["low", "high"])
        ax.set_title(name)
        ax.set_xlabel("pressure (median split)")
    fig.suptitle("Window metrics by pressure group")
    savefig(fig, OUT / "analysis1_boxplots_by_pressure.png")

    # interaction with match state (continuous pressure)
    inter = []
    for col, name in metrics:
        res, meth, n = fit(el, f"{col} ~ pressure_10 * share_leading + pressure_10 * share_trailing "
                               f"+ window + volume_10")
        for term in ("pressure_10:share_leading", "pressure_10:share_trailing"):
            inter.append(coef_row(res, term, f"{name} | {term}", meth, n, metric=name))
    inter = pd.DataFrame(inter)
    inter.to_csv(OUT / "analysis1_interaction_match_state.csv", index=False, float_format="%.6f")
    log("\nDoes the pressure effect change with match state? (interaction terms)\n" +
        inter[["model", "estimate", "ci_low", "ci_high", "p_value"]].to_string(
            index=False, float_format=lambda v: f"{v:.5f}"))
    return tab


# ===================================================================== benchmarks + sensitivity
def benchmarks_and_sensitivity(el, win_all, roll, log):
    log.section("BENCHMARK (under_pressure tag) AND SENSITIVITY CHECKS")
    rows = []
    for col, name in [("pass_eff", "pass efficiency"), ("xt_over_expected", "xT over expected"),
                      ("decision_value", "decision value")]:
        for term, lab in [("pressure_10", "360 pressure share (+10 pp)"),
                          ("under_10", "under_pressure tag share (+10 pp)"),
                          ("high_median", "360 pressure, median split"),
                          ("under_median", "under_pressure tag, median split")]:
            res, meth, n = fit(el, f"{col} ~ {term} + {CONTROLS}")
            rows.append(coef_row(res, term, f"{name} | {lab}", meth, n, metric=name, definition=lab))
    bench = pd.DataFrame(rows)
    bench.to_csv(OUT / "benchmark_under_pressure_tag.csv", index=False, float_format="%.6f")
    log(bench[["model", "estimate", "ci_low", "ci_high", "p_value"]].to_string(
        index=False, float_format=lambda v: f"{v:.5f}"))
    sub = bench[bench.metric == "pass efficiency"]
    forest(sub.assign(model=sub.definition), "Pass efficiency: 360 pressure vs StatsBomb tag",
           OUT / "benchmark_under_pressure_forest.png")

    sens = []
    variants = [("main analysis", el, "pass_eff"),
                ("strict coverage (3 m inside camera view)", el, "pass_eff_strict"),
                ("path-based p (control along the path)", el, "pass_eff_path"),
                ("raw p (no recalibration)", el, "pass_eff_raw_p"),
                ("Spearman σ, λ instead of fitted", el, "pass_eff_spearman"),
                ("windows shifted by 5 minutes", prepare(roll[roll.eligible]), "pass_eff"),
                ("loose eligibility (15 / 8 / 40%)", prepare(win_all[win_all.eligible_loose]), "pass_eff"),
                ("strict eligibility (25 / 12 / 60%)", prepare(win_all[win_all.eligible_strict]), "pass_eff")]
    for lab, d, col in variants:
        res, meth, n = fit(d, f"{col} ~ pressure_10 + {CONTROLS}")
        sens.append(coef_row(res, "pressure_10", lab, meth, n, mean_metric=d[col].mean()))
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "sensitivity_pressure_on_pass_efficiency.csv", index=False, float_format="%.6f")
    log("\nSensitivity: effect of +10 pp pressure on pass efficiency\n" +
        sens[["model", "estimate", "ci_low", "ci_high", "p_value", "n_windows", "mean_metric"]].to_string(
            index=False, float_format=lambda v: f"{v:.5f}"))
    forest(sens, "Sensitivity: +10 pp pressure → pass efficiency", OUT / "sensitivity_forest.png")


# ===================================================================== analysis 2
def analysis_resilience(el, log):
    log.section("ANALYSIS 2 - RETAINED EFFICIENCY AND ATTACK (RQ3)")
    rows = []
    for col, name in [("net_xt_per_possession", "net xT per possession"),
                      ("pass_eff", "pass efficiency"), ("xt_over_expected", "xT over expected")]:
        res, meth, n = fit(el, f"{col} ~ RT_10 + pressure_10 + {CONTROLS}")
        rows.append(coef_row(res, "RT_10", f"{name} per +10 pp R_T", meth, n, outcome=name))
        (OUT / f"analysis2_full_model_{col}.txt").write_text(str(res.summary()), encoding="utf-8")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "analysis2_retained_efficiency_effects.csv", index=False, float_format="%.6f")
    log(tab[["model", "estimate", "ci_low", "ci_high", "p_value", "method", "n_windows"]].to_string(
        index=False, float_format=lambda v: f"{v:.6f}"))
    forest(tab, "Change per +10 pp targeted retained efficiency (adjusted)", OUT / "analysis2_forest.png")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(el.RT_pct, el.net_xt_per_possession, s=10, alpha=0.5, color=PALETTE["purple"])
    d = el[["RT_pct", "net_xt_per_possession"]].dropna()
    b = np.polyfit(d.RT_pct, d.net_xt_per_possession, 1)
    xs = np.linspace(d.RT_pct.min(), d.RT_pct.max(), 50)
    ax.plot(xs, np.polyval(b, xs), color=PALETTE["red"], lw=2, label=f"unadjusted slope ×10 = {10 * b[0]:.4f}")
    ax.set_xlabel("Targeted retained efficiency R_T (%)")
    ax.set_ylabel("Net xT per possession")
    ax.set_title("Retained efficiency and attacking output")
    ax.legend()
    savefig(fig, OUT / "analysis2_scatter_RT_vs_xt.png")
    return tab


# ===================================================================== model comparison
MODELS = {
    "Model 1 - match context": ["pressure_share", "share_leading", "share_trailing", "window",
                                "n_open_play_attempts"],
    "Model 2 - standard network": ["pressure_share", "share_leading", "share_trailing", "window",
                                   "n_open_play_attempts", "density", "global_efficiency"],
    "Model 3 - proposed": ["pressure_share", "share_leading", "share_trailing", "window",
                           "n_open_play_attempts", "density", "global_efficiency", "decision_value",
                           "RT_pct"],
}
TARGET = "net_xt_per_possession"


def model_comparison(el, log):
    log.section("MODEL COMPARISON (RQ4) - grouped cross-validation, whole matches held out")
    feats = sorted({f for v in MODELS.values() for f in v})
    d = el.dropna(subset=feats + [TARGET]).reset_index(drop=True)
    log(f"Windows used: {len(d)} from {d.match_id.nunique()} matches; "
        f"{C.CV_REPEATS} repeats × {C.CV_FOLDS} folds")
    correlation_outputs(d, feats + [TARGET], "Model inputs and outcome: correlation", OUT, "model_features")

    rng = np.random.default_rng(C.RANDOM_SEED)
    matches = d.match_id.unique()
    rows, oof = [], {}
    for rep in range(C.CV_REPEATS):
        perm = rng.permutation(matches)
        folds = np.array_split(perm, C.CV_FOLDS)
        for f, test_matches in enumerate(folds):
            te = d.match_id.isin(test_matches)
            tr = ~te
            y_tr, y_te = d.loc[tr, TARGET], d.loc[te, TARGET]
            base = np.full(te.sum(), y_tr.mean())
            rows.append({"repeat": rep, "fold": f, "model": "Model 0 - mean only",
                         "MAE": mean_absolute_error(y_te, base),
                         "RMSE": np.sqrt(mean_squared_error(y_te, base))})
            for name, cols in MODELS.items():
                m = make_pipeline(StandardScaler(), LinearRegression()).fit(d.loc[tr, cols], y_tr)
                pred = m.predict(d.loc[te, cols])
                rows.append({"repeat": rep, "fold": f, "model": name,
                             "MAE": mean_absolute_error(y_te, pred),
                             "RMSE": np.sqrt(mean_squared_error(y_te, pred))})
                if rep == 0:
                    oof.setdefault(name, np.full(len(d), np.nan))[te.values] = pred
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT / "model_comparison_folds.csv", index=False, float_format="%.6f")
    summ = cv.groupby("model")[["MAE", "RMSE"]].agg(["mean", "std"])
    summ.to_csv(OUT / "model_comparison_summary.csv", float_format="%.6f")
    log(summ.to_string(float_format=lambda v: f"{v:.6f}"))

    piv = cv.pivot_table(index=["repeat", "fold"], columns="model", values=["MAE", "RMSE"])
    diff = pd.DataFrame({
        "MAE_diff_M3_minus_M2": piv[("MAE", "Model 3 - proposed")] - piv[("MAE", "Model 2 - standard network")],
        "RMSE_diff_M3_minus_M2": piv[("RMSE", "Model 3 - proposed")] - piv[("RMSE", "Model 2 - standard network")]})
    diff.to_csv(OUT / "model3_minus_model2_by_fold.csv", float_format="%.6f")
    dsum = pd.DataFrame({
        "mean_difference": diff.mean(), "ci_low": diff.quantile(0.025), "ci_high": diff.quantile(0.975),
        "share_folds_model3_better": (diff < 0).mean()})
    dsum.to_csv(OUT / "model3_vs_model2_summary.csv", float_format="%.6f")
    log("\nModel 3 minus Model 2 (negative = Model 3 better):\n" + dsum.to_string(float_format=lambda v: f"{v:.6f}"))

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    order = ["Model 0 - mean only"] + list(MODELS)
    for ax, met in zip(axs, ["MAE", "RMSE"]):
        m = summ[(met, "mean")].reindex(order)
        s = summ[(met, "std")].reindex(order)
        ax.bar(range(len(order)), m, yerr=s, capsize=4,
               color=[PALETTE["grey"], PALETTE["blue"], PALETTE["amber"], PALETTE["teal"]])
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([o.replace(" - ", "\n") for o in order], fontsize=8)
        ax.set_ylim(m.min() * 0.95, (m + s).max() * 1.02)
        ax.set_title(f"Held-out {met} (mean ± SD over folds)")
    savefig(fig, OUT / "model_comparison_errors.png")

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.boxplot([diff.iloc[:, 0], diff.iloc[:, 1]], tick_labels=["MAE", "RMSE"])
    ax.axhline(0, color=PALETTE["red"], ls="--")
    ax.set_ylabel("Model 3 − Model 2 (per fold)")
    ax.set_title("Below 0 = the proposed metrics reduce error")
    savefig(fig, OUT / "model3_minus_model2_boxplot.png")

    full = make_pipeline(StandardScaler(), LinearRegression()).fit(d[MODELS["Model 3 - proposed"]], d[TARGET])
    coefs = pd.Series(full[-1].coef_, index=MODELS["Model 3 - proposed"]).sort_values()
    coefs.rename("standardised_coefficient").to_csv(OUT / "model3_standardised_coefficients.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(coefs.index, coefs.values, color=[PALETTE["teal"] if v > 0 else PALETTE["red"] for v in coefs])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Model 3: standardised coefficients (xT per possession)")
    savefig(fig, OUT / "model3_coefficients.png")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    pr = oof["Model 3 - proposed"]
    ax.scatter(d[TARGET], pr, s=10, alpha=0.5, color=PALETTE["teal"])
    lim = [min(d[TARGET].min(), np.nanmin(pr)), max(d[TARGET].max(), np.nanmax(pr))]
    ax.plot(lim, lim, ls="--", color=PALETTE["grey"])
    ax.set_xlabel("Actual net xT per possession")
    ax.set_ylabel("Predicted (held-out matches)")
    ax.set_title("Model 3: out-of-fold predictions (repeat 1)")
    savefig(fig, OUT / "model3_predicted_vs_actual.png")
    return summ, dsum


def main():
    log = Logger(OUT / "statistics_log.txt")
    log.section(f"PHASE 8 - STATISTICAL ANALYSIS ({TAG.upper()})")
    full = prepare(load_pickle(f"windows_full_{TAG}"))
    roll = load_pickle(f"windows_offset_{TAG}")
    el = full[full.eligible & full.RT.notna()].reset_index(drop=True)
    log(f"Eligible team-windows with a network: {len(el)} "
        f"({el.match_id.nunique()} matches, {el.team.nunique()} teams)")
    analysis_pressure(el, log)
    benchmarks_and_sensitivity(el, full, roll, log)
    analysis_resilience(el, log)
    model_comparison(el, log)
    log.close()


if __name__ == "__main__":
    main()
