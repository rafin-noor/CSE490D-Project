"""
PHASE 4 - Fit the pass-probability model on Euro 2020 (Section 4.2; Lectures 9-10).

For every assessable open-play Euro 2020 pass, the control model gives p, the
probability that a teammate (passer excluded) controls the ball at the pass end
location. sigma and lambda are found by grid search that minimises the negative
log-likelihood NLL = -Σ [k log p + (1-k) log(1-p)], first on a coarse grid and
then on a finer grid around the best point. The fitted values are FIXED for 2024.

Calibration is checked WITHOUT ROC/AUC: mean p vs actual completion rate,
binned calibration curve, Brier score and accuracy at 0.5 (Section 4.2).

Outputs: outputs/04_pass_model/
"""
from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from src.models import (apply_recalibration, calibration, control_probability, fit_recalibration,
                        geometry, nll, worked_example)
from src.utils import (Logger, PALETTE, correlation_outputs, load_pickle, phase_dir, savefig)

OUT = phase_dir("04_pass_model")


def grid_search(geo, k, sigmas, lambdas, log, label):
    rows = []
    t0 = time.time()
    for s in sigmas:
        for lam in lambdas:
            p = control_probability(geo, s, lam)
            rows.append({"sigma": s, "lambda": lam, "nll": nll(p, k),
                         "nll_per_pass": nll(p, k) / len(k), "brier": np.mean((p - k) ** 2),
                         "mean_p": p.mean()})
    res = pd.DataFrame(rows)
    best = res.loc[res.nll.idxmin()]
    log(f"{label}: {len(res)} parameter pairs in {time.time() - t0:.1f} s -> best sigma = "
        f"{best.sigma:.3f}, lambda = {best['lambda']:.3f} (NLL/pass {best.nll_per_pass:.4f})")
    return res, best


def heatmap(res, title, path):
    piv = res.pivot(index="sigma", columns="lambda", values="nll_per_pass")
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(piv.values, cmap="viridis_r", aspect="auto", origin="lower")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([f"{v:.2f}" for v in piv.columns], rotation=45)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([f"{v:.2f}" for v in piv.index])
    mid = np.nanmean([np.nanmin(piv.values), np.nanmax(piv.values)])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                    color="black" if v < mid else "white")
    bi, bj = np.unravel_index(np.nanargmin(piv.values), piv.shape)
    ax.add_patch(plt.Rectangle((bj - .5, bi - .5), 1, 1, fill=False, ec="red", lw=2))
    ax.set_xlabel("λ (1/s)")
    ax.set_ylabel("σ (s)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Negative log-likelihood per pass")
    savefig(fig, path)


def calibration_plot(tables: dict, title: str, path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], ls="--", color=PALETTE["grey"], label="perfect calibration")
    colors = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"], PALETTE["purple"]]
    for (label, tab), col in zip(tables.items(), colors):
        t = tab[tab.n > 0]
        ax.plot(t.mean_predicted, t.observed_rate, marker="o", color=col, label=label)
    ax.set_xlabel("Mean predicted p (bin)")
    ax.set_ylabel("Observed completion rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(loc="upper left")
    savefig(fig, path)


def p_histogram(p, k, title, path):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = np.linspace(0, 1, 26)
    ax.hist(p[k == 1], bins=bins, alpha=0.75, color=PALETTE["teal"], label="completed (k = 1)")
    ax.hist(p[k == 0], bins=bins, alpha=0.75, color=PALETTE["red"], label="failed (k = 0)")
    ax.set_xlabel("Predicted pass probability p")
    ax.set_ylabel("Passes")
    ax.set_title(title)
    ax.legend()
    savefig(fig, path)


def main():
    log = Logger(OUT / "pass_model_log.txt")
    log.section(f"PHASE 4 - FIT PASS-PROBABILITY MODEL ON {C.FIT_TAG.upper()}")
    ex = worked_example()
    log(f"Check: proposal Figure 2 worked example gives p = {ex:.3f} (proposal: 0.74)")

    passes = load_pickle(f"passes_{C.FIT_TAG}")
    ass = passes[passes.assessable].reset_index(drop=True)
    k_all = ass.completed.to_numpy(float)
    log(f"Assessable open-play passes used for fitting: {len(ass):,} "
        f"(completion rate {k_all.mean():.3f})")

    fit = ass
    if C.GRID_SEARCH_MAX_PASSES and len(ass) > C.GRID_SEARCH_MAX_PASSES:
        fit = ass.sample(C.GRID_SEARCH_MAX_PASSES, random_state=C.RANDOM_SEED)
        log(f"Grid search on a random subsample of {len(fit):,} passes")
    geo_fit = geometry(fit)
    k_fit = fit.completed.to_numpy(float)

    coarse, best = grid_search(geo_fit, k_fit, C.SIGMA_GRID, C.LAMBDA_GRID, log, "Coarse grid")
    coarse.to_csv(OUT / "grid_search_coarse.csv", index=False)
    heatmap(coarse, "Coarse grid search: NLL per pass (red = minimum)", OUT / "grid_search_coarse.png")

    # finer grid around the coarse optimum
    sg, lg = np.array(C.SIGMA_GRID), np.array(C.LAMBDA_GRID)
    i, j = int(np.where(sg == best.sigma)[0][0]), int(np.where(lg == best["lambda"])[0][0])
    s_lo, s_hi = sg[max(i - 1, 0)], sg[min(i + 1, len(sg) - 1)]
    l_lo, l_hi = lg[max(j - 1, 0)], lg[min(j + 1, len(lg) - 1)]
    fine, best = grid_search(geo_fit, k_fit, np.round(np.linspace(s_lo, s_hi, C.FINE_STEPS), 3),
                             np.round(np.linspace(l_lo, l_hi, C.FINE_STEPS), 3), log, "Fine grid")
    fine.to_csv(OUT / "grid_search_fine.csv", index=False)
    heatmap(fine, "Fine grid search: NLL per pass (red = minimum)", OUT / "grid_search_fine.png")
    sigma, lam = float(best.sigma), float(best["lambda"])

    # Profile of the likelihood in lambda at the best sigma (is lambda well identified?)
    prof = []
    for l_ in sorted(set(C.LAMBDA_GRID) | {lam}):
        p_ = control_probability(geo_fit, sigma, l_)
        prof.append({"lambda": l_, "nll_per_pass": nll(p_, k_fit) / len(k_fit)})
    prof = pd.DataFrame(prof)
    prof.to_csv(OUT / "nll_profile_lambda.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(prof["lambda"], prof.nll_per_pass, marker="o", color=PALETTE["blue"])
    ax.axvline(C.SPEARMAN_LAMBDA, ls="--", color=PALETTE["grey"], label="Spearman λ = 4.3")
    ax.set_xscale("log")
    ax.set_xlabel("λ (1/s, log scale)")
    ax.set_ylabel("NLL per pass")
    ax.set_title(f"Likelihood profile in λ at σ = {sigma:.2f}")
    ax.legend()
    savefig(fig, OUT / "nll_profile_lambda.png")
    spread = prof.loc[prof["lambda"] >= C.SPEARMAN_LAMBDA, "nll_per_pass"]
    if lam >= max(C.LAMBDA_GRID):
        log(f"Note: λ reached the top of the grid. The likelihood is almost flat for λ ≥ 4.3 "
            f"(NLL/pass varies by only {spread.max() - spread.min():.4f}), so λ is weakly "
            f"identified: once the first player arrives, control is decided quickly.")

    # ---------------------------------------------------------------- calibration on all 2020 passes
    geo = geometry(ass)
    p_raw = control_probability(geo, sigma, lam)
    p_sp = control_probability(geo, C.SPEARMAN_SIGMA, C.SPEARMAN_LAMBDA)

    # Recalibration layer (fitted on Euro 2020 only, then fixed for 2024)
    recal = fit_recalibration(p_raw, k_all) if C.USE_RECALIBRATION else None
    p_cal = apply_recalibration(p_raw, recal)
    if recal:
        log(f"\nRaw model is off by {100 * (k_all.mean() - p_raw.mean()):.1f} points on average "
            f"(Lecture 10 reports the same kind of gap).")
        log(f"Logistic recalibration fitted on Euro 2020: a = {recal['a']:.3f} (SE {recal['a_se']:.3f}), "
            f"b = {recal['b']:.3f} (SE {recal['b_se']:.3f}). p* = 1/(1+exp(-(a + b·logit(p))))")

    params = {"sigma": sigma, "lambda": lam, "reaction_time": C.REACTION_TIME,
              "max_speed": C.MAX_SPEED, "fitted_on": C.FIT_TAG, "n_passes": int(len(fit)),
              "recalibration": recal}
    (C.PROC_DIR / "pass_model_params.json").write_text(json.dumps(params, indent=2))
    (OUT / "fitted_parameters.json").write_text(json.dumps(params, indent=2))

    tab_raw, sum_raw = calibration(p_raw, k_all)
    tab_cal, sum_cal = calibration(p_cal, k_all)
    tab_sp, sum_sp = calibration(p_sp, k_all)
    tab_raw.to_csv(OUT / "calibration_table_raw_euro2020.csv", index=False)
    tab_cal.to_csv(OUT / "calibration_table_recalibrated_euro2020.csv", index=False)
    tab_sp.to_csv(OUT / "calibration_table_spearman_euro2020.csv", index=False)
    summary = pd.DataFrame({f"fitted raw (σ={sigma:.2f}, λ={lam:.2f})": sum_raw,
                            "fitted + recalibration (used)": sum_cal,
                            "Spearman et al. (σ=0.45, λ=4.30)": sum_sp})
    summary.to_csv(OUT / "calibration_summary_euro2020.csv")
    log("\nCalibration on Euro 2020 (all assessable passes):")
    log(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    calibration_plot({"fitted raw": tab_raw, "fitted + recalibration": tab_cal,
                      "Spearman values": tab_sp},
                     "Calibration on Euro 2020", OUT / "calibration_curve_euro2020.png")
    p_histogram(p_cal, k_all, "Euro 2020: predicted p by actual outcome (model used)",
                OUT / "p_by_outcome_euro2020.png")
    p_fit = p_cal

    # Benchmark bar chart: fitted vs published parameters
    comp = pd.DataFrame({"fitted": [sigma, lam], "Spearman et al. 2017": [C.SPEARMAN_SIGMA, C.SPEARMAN_LAMBDA]},
                        index=["σ (s)", "λ (1/s)"])
    comp.to_csv(OUT / "parameters_vs_spearman.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    comp.plot.bar(ax=ax, color=[PALETTE["teal"], PALETTE["grey"]])
    plt.setp(ax.get_xticklabels(), rotation=0)
    ax.set_title("Fitted parameters vs published values")
    savefig(fig, OUT / "parameters_vs_spearman.png")

    metr = summary.loc[["brier_score", "accuracy_at_0.5", "log_loss_per_pass",
                        "expected_calibration_error"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    metr.plot.bar(ax=ax, color=[PALETTE["blue"], PALETTE["teal"], PALETTE["grey"]])
    plt.setp(ax.get_xticklabels(), rotation=0)
    ax.set_title("Model checks on Euro 2020 (lower is better except accuracy)")
    savefig(fig, OUT / "model_checks_euro2020.png")

    # Correlation of p with pass features
    ass = ass.assign(p=p_fit)
    correlation_outputs(ass, ["p", "completed", "pass_length", "T_ball", "min_opp_dist",
                              "n_opp_within_5m", "n_opponents_visible", "x", "end_x"],
                        "Euro 2020: p and pass features", OUT, "p_features")
    # completion rate and mean p by pass-length band
    ass["length_band"] = pd.cut(ass.pass_length, [0, 10, 20, 30, 40, 60, 120])
    band = ass.groupby("length_band", observed=True).agg(n=("p", "size"), mean_p=("p", "mean"),
                                                         completion=("completed", "mean"))
    band.to_csv(OUT / "p_vs_completion_by_length.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(len(band))
    ax.bar(xs - 0.2, band.mean_p, 0.4, color=PALETTE["blue"], label="mean predicted p")
    ax.bar(xs + 0.2, band.completion, 0.4, color=PALETTE["teal"], label="actual completion")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(b) for b in band.index])
    ax.set_xlabel("Pass length (m)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Euro 2020: predicted vs actual completion by pass length")
    savefig(fig, OUT / "p_vs_completion_by_length.png")

    save = ass.drop(columns=["tm_xy", "op_xy"]).assign(p_raw=p_raw, p_spearman=p_sp)
    save[["id", "match_id", "team", "player", "x", "y", "end_x", "end_y", "pass_length", "T_ball",
          "completed", "p", "p_raw", "p_spearman", "min_opp_dist"]].to_csv(OUT / "euro2020_pass_probabilities.csv",
                                                                   index=False, float_format="%.4f")
    log.close()


if __name__ == "__main__":
    main()
