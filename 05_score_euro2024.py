"""
PHASE 5 - Apply the FIXED models to Euro 2024 passes (Sections 4.2-4.4).

For every assessable open-play Euro 2024 pass:
  p        = pass probability at the end location (fitted σ, λ + Euro 2020 recalibration)
  PC_start = passing team's control at the passer's location (ball already there, T = 0)
  ΔxT      = xT(end) - xT(start)              (xT grid fitted on Euro 2020)
  VA       = PC(R_f)·xT(R_f) - PC(R_i)·xT(R_i) (Lecture 11 value added; PC(R_f) = p)
  (k - p)·ΔxT  = the pass's contribution to xT over expected
Sensitivities: p from the published Spearman values, and p_path (control checked
at points along the straight path, the pass succeeds only if all are controlled).

Calibration is checked again on Euro 2024 (out of sample) - without ROC/AUC.
Outputs: outputs/05_pass_values/
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from src.models import apply_recalibration, calibration, control_probability, geometry, xt_value
from src.utils import (Logger, PALETTE, correlation_outputs, hist, load_pickle, phase_dir,
                       pitch_heatmap, save_pickle, savefig, xt_cell)

OUT = phase_dir("05_pass_values")


def calib_plot(tables, title, path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], ls="--", color=PALETTE["grey"], label="perfect")
    for (lab, t), col in zip(tables.items(), [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"],
                                              PALETTE["purple"]]):
        t = t[t.n > 0]
        ax.plot(t.mean_predicted, t.observed_rate, marker="o", color=col, label=lab)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted p")
    ax.set_ylabel("Observed completion rate")
    ax.set_title(title)
    ax.legend(loc="upper left")
    savefig(fig, path)


def zone_mean(x, y, v):
    ix, iy = xt_cell(np.asarray(x), np.asarray(y))
    s = np.zeros((C.XT_BINS_Y, C.XT_BINS_X))
    n = np.zeros_like(s)
    np.add.at(s, (iy, ix), np.asarray(v, float))
    np.add.at(n, (iy, ix), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= 15, s / n, np.nan)


def main():
    log = Logger(OUT / "pass_values_log.txt")
    log.section(f"PHASE 5 - SCORE {C.ANALYSIS_TAG.upper()} PASSES WITH THE FIXED MODELS")
    params = json.loads((C.PROC_DIR / "pass_model_params.json").read_text())
    sigma, lam, recal = params["sigma"], params["lambda"], params.get("recalibration")
    xt = np.load(C.PROC_DIR / "xt_grid.npy")
    log(f"Using σ = {sigma:.3f}, λ = {lam:.3f}, recalibration = {recal is not None} "
        f"(all fitted on {params['fitted_on']})")

    passes = load_pickle(f"passes_{C.ANALYSIS_TAG}")
    ass = passes[passes.assessable].copy()
    log(f"Assessable open-play passes: {len(ass):,} of {len(passes):,}")

    # ---------------------------------------------------------------- probabilities
    p_raw = control_probability(geometry(ass), sigma, lam)
    ass["p_raw"] = p_raw
    ass["p"] = apply_recalibration(p_raw, recal)
    ass["p_spearman"] = apply_recalibration(
        control_probability(geometry(ass), C.SPEARMAN_SIGMA, C.SPEARMAN_LAMBDA), recal)
    ass["pc_start"] = apply_recalibration(control_probability(geometry(ass, "start"), sigma, lam), recal)
    path_ps = [ass["p"].to_numpy()]
    for f in C.PATH_FRACTIONS:
        path_ps.append(apply_recalibration(control_probability(geometry(ass, "end", f), sigma, lam), recal))
    ass["p_path"] = np.min(np.vstack(path_ps), axis=0)

    # ---------------------------------------------------------------- xT values (all passes)
    has_xy = passes[["x", "y", "end_x", "end_y"]].notna().all(axis=1)
    passes["xt_start"] = np.nan
    passes["xt_end"] = np.nan
    passes.loc[has_xy, "xt_start"] = xt_value(xt, passes.loc[has_xy, "x"], passes.loc[has_xy, "y"])
    passes.loc[has_xy, "xt_end"] = xt_value(xt, passes.loc[has_xy, "end_x"], passes.loc[has_xy, "end_y"])
    passes["dxt"] = passes.xt_end - passes.xt_start
    cols = ["p_raw", "p", "p_spearman", "pc_start", "p_path"]
    passes = passes.merge(ass[["id"] + cols], on="id", how="left")
    passes["va"] = passes.p * passes.xt_end - passes.pc_start * passes.xt_start
    passes["xoe_contrib"] = (passes.completed - passes.p) * passes.dxt
    scored = passes.drop(columns=["tm_xy", "op_xy"])
    save_pickle(scored, f"passes_scored_{C.ANALYSIS_TAG}")

    # moves for net xT: successful open-play passes and all carries
    ev = load_pickle(f"events_{C.ANALYSIS_TAG}")
    carries = ev[(ev.type == "Carry") & ev.period.between(1, 4)].dropna(subset=["x", "y", "end_x", "end_y"]).copy()
    carries["dxt"] = xt_value(xt, carries.end_x, carries.end_y) - xt_value(xt, carries.x, carries.y)
    succ = scored[(scored.completed == 1) & scored.open_play].dropna(subset=["dxt"])
    moves = pd.concat([succ[["id", "match_id", "team_id", "player_id", "player", "period", "minute",
                             "t_sec", "possession", "type", "dxt"]],
                       carries[["id", "match_id", "team_id", "player_id", "player", "period", "minute",
                                "t_sec", "possession", "type", "dxt"]]], ignore_index=True)
    save_pickle(moves, f"moves_{C.ANALYSIS_TAG}")
    log(f"Successful moves with ΔxT (passes + carries): {len(moves):,}")

    # ---------------------------------------------------------------- calibration on 2024
    sc = scored[scored.assessable]
    k = sc.completed.to_numpy(float)
    tabs, sums = {}, {}
    for lab, col, mask in [("raw physics p", "p_raw", None), ("used p (recalibrated)", "p", None),
                           ("Spearman values", "p_spearman", None),
                           ("used p, strict coverage", "p", sc.assessable_strict.to_numpy())]:
        m = np.ones(len(sc), bool) if mask is None else mask
        tabs[lab], sums[lab] = calibration(sc[col].to_numpy()[m], k[m])
        tabs[lab].to_csv(OUT / f"calibration_table_{col}{'_strict' if mask is not None else ''}.csv",
                         index=False)
    for lab, mask in [("used p, pressured passes", sc.pressured_360.eq(1).to_numpy()),
                      ("used p, not pressured", sc.pressured_360.eq(0).to_numpy())]:
        _, sums[lab] = calibration(sc.p.to_numpy()[mask], k[mask])
    calsum = pd.DataFrame(sums)
    calsum.to_csv(OUT / "calibration_summary_euro2024.csv")
    log("\nOut-of-sample calibration on Euro 2024:")
    log(calsum.to_string(float_format=lambda v: f"{v:.4f}"))
    calib_plot({k_: v for k_, v in tabs.items()}, "Calibration on Euro 2024 (out of sample)",
               OUT / "calibration_curve_euro2024.png")

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = np.linspace(0, 1, 26)
    ax.hist(sc.p[k == 1], bins=bins, alpha=0.75, color=PALETTE["teal"], label="completed")
    ax.hist(sc.p[k == 0], bins=bins, alpha=0.75, color=PALETTE["red"], label="failed")
    ax.set_xlabel("p")
    ax.set_ylabel("Passes")
    ax.set_title("Euro 2024: pass probability by outcome")
    ax.legend()
    savefig(fig, OUT / "p_by_outcome_euro2024.png")
    hist(sc.va, "Euro 2024: value added (VA) per assessable pass", OUT / "hist_value_added.png",
         "VA = PC·xT(end) − PC·xT(start)", bins=60, vlines=[(0, "0")])
    hist(scored.dxt.dropna(), "Euro 2024: ΔxT per pass attempt", OUT / "hist_delta_xt.png", "ΔxT",
         bins=60, vlines=[(0, "0")])
    hist(sc.xoe_contrib, "Euro 2024: (k − p)·ΔxT per pass", OUT / "hist_xoe_contribution.png",
         "(k − p)·ΔxT", bins=60, vlines=[(0, "0")])
    pitch_heatmap(zone_mean(sc.end_x, sc.end_y, sc.p), "Euro 2024: mean p by pass END zone",
                  OUT / "pitch_mean_p_by_end_zone.png", cmap="Greens", cbar_label="mean p")
    pitch_heatmap(zone_mean(sc.x, sc.y, sc.va) * 100, "Euro 2024: mean VA ×100 by pass START zone",
                  OUT / "pitch_mean_va_by_start_zone.png", cmap="RdBu_r", fmt="{:.2f}",
                  cbar_label="mean VA × 100")

    fig, ax = plt.subplots(figsize=(8, 5))
    sample = sc.sample(min(4000, len(sc)), random_state=C.RANDOM_SEED)
    sca = ax.scatter(sample.pass_length, sample.p, c=sample.completed, cmap="RdYlGn", s=6, alpha=0.5)
    ax.set_xlabel("Pass length (m)")
    ax.set_ylabel("p")
    ax.set_title("Euro 2024: p falls with pass length (green = completed)")
    savefig(fig, OUT / "scatter_p_vs_length.png")

    correlation_outputs(sc, ["completed", "p", "p_raw", "pc_start", "p_path", "dxt", "va",
                             "xoe_contrib", "pass_length", "min_opp_dist", "pressured_360"],
                        "Euro 2024: correlation of pass-level values", OUT, "pass_values")

    keep = ["match_id", "team", "player", "minute", "x", "y", "end_x", "end_y", "pass_length",
            "completed", "p", "pc_start", "dxt", "va"]
    sc.sort_values("va", ascending=False)[keep].head(25).to_csv(OUT / "top25_value_added_passes.csv",
                                                                index=False, float_format="%.4f")
    sc[sc.completed == 1].sort_values("p")[keep].head(25).to_csv(
        OUT / "top25_hardest_completed_passes.csv", index=False, float_format="%.4f")
    sc[sc.completed == 0].sort_values("p", ascending=False)[keep].head(25).to_csv(
        OUT / "top25_easiest_failed_passes.csv", index=False, float_format="%.4f")
    sc[["id", "match_id", "team_id", "team", "player", "period", "minute", "x", "y", "end_x",
        "end_y", "pass_length", "completed", "pressured_360", "under_pressure", "p", "p_raw",
        "p_spearman", "p_path", "pc_start", "xt_start", "xt_end", "dxt", "va", "xoe_contrib"]].to_csv(
        OUT / "euro2024_pass_values.csv", index=False, float_format="%.5f")
    log(f"\nMean p = {sc.p.mean():.3f}; completion = {k.mean():.3f}; mean VA = {sc.va.mean():.5f}; "
        f"mean ΔxT = {sc.dxt.mean():.5f}")
    log.close()


if __name__ == "__main__":
    main()
