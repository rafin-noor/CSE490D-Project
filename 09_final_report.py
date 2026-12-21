"""
PHASE 9 - Final results report (Section 6: the five main results).

Reads the csv/json files written by phases 2-8 and writes
  outputs/09_report/final_results_report.txt   plain-language summary of all results
  outputs/09_report/key_results.csv            one row per headline number
  outputs/09_report/outputs_index.csv          every figure / table produced, by phase
"""
from __future__ import annotations

import json

import pandas as pd

import config as C
from src.utils import phase_dir, write_text

OUT = phase_dir("09_report")
O = C.OUT_DIR


def read(path, **kw):
    return pd.read_csv(O / path, **kw)


def pfmt(p):
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.3g}"


def ci(r, digits=4, scale=1.0):
    return (f"{r.estimate * scale:+.{digits}f} (95% CI {r.ci_low * scale:+.{digits}f} to "
            f"{r.ci_high * scale:+.{digits}f}, {pfmt(r.p_value)})")


def main():
    key, L = [], []

    def add(section, name, value):
        key.append({"section": section, "result": name, "value": value})

    L += ["FINAL RESULTS REPORT", "Pressure-Conditioned Passing Efficiency, Network Resilience,",
          "and Attacking Performance in Football (CSE490D)", "=" * 72, ""]

    # ---------------------------------------------------------------- data
    ds = read("02_eda/dataset_summary_both_tournaments.csv", index_col=0)
    fun = read("06_windows/window_eligibility_funnel.csv", index_col=0).iloc[:, 0]
    L += ["DATA", "-" * 72]
    for tag in ds.columns:
        s = ds[tag]
        L.append(f"{tag}: {s['matches']} matches, {int(float(s['passes'])):,} passes, "
                 f"{int(float(s['assessable_passes'])):,} assessable open-play passes ({s['role']})")
    L.append(f"Euro 2024 team-windows: {int(fun.iloc[0])} in total, {int(fun.iloc[-1])} eligible.")
    add("data", "eligible team-windows (Euro 2024)", int(fun.iloc[-1]))
    L.append("")

    # ---------------------------------------------------------------- 1 model
    par = json.loads((O / "04_pass_model/fitted_parameters.json").read_text())
    c20 = read("04_pass_model/calibration_summary_euro2020.csv", index_col=0)
    c24 = read("05_pass_values/calibration_summary_euro2024.csv", index_col=0)
    used20, raw20 = c20.columns[1], c20.columns[0]
    used24, raw24 = "used p (recalibrated)", "raw physics p"
    L += ["RESULT 1 - A CALIBRATED PASS-PROBABILITY MODEL", "-" * 72,
          f"Fitted on Euro 2020: σ = {par['sigma']:.3f} s, λ = {par['lambda']:.2f} 1/s "
          f"(Spearman et al. 2017: σ = 0.45 s, λ = 4.30 1/s).",
          f"Raw physics model calibration gap: {c20.loc['calibration_gap_points', raw20]:.1f} points "
          f"(Euro 2020) and {c24.loc['calibration_gap_points', raw24]:.1f} points (Euro 2024): "
          f"the raw model is too pessimistic, as Lecture 10 also found."]
    if par.get("recalibration"):
        rc = par["recalibration"]
        L.append(f"Logistic recalibration fitted on Euro 2020 (a = {rc['a']:.3f}, b = {rc['b']:.3f}) "
                 f"gives a gap of {c24.loc['calibration_gap_points', used24]:.1f} points on Euro 2024 "
                 f"(out of sample).")
    L += [f"Brier score: {c20.loc['brier_score', used20]:.4f} (Euro 2020), "
          f"{c24.loc['brier_score', used24]:.4f} (Euro 2024). Accuracy at 0.5: "
          f"{c24.loc['accuracy_at_0.5', used24]:.3f} (Euro 2024).", ""]
    add("1 model", "sigma", round(par["sigma"], 4))
    add("1 model", "lambda", round(par["lambda"], 4))
    add("1 model", "raw calibration gap Euro 2024 (points)", round(c24.loc["calibration_gap_points", raw24], 2))
    add("1 model", "used calibration gap Euro 2024 (points)", round(c24.loc["calibration_gap_points", used24], 2))
    add("1 model", "Brier score Euro 2024", round(c24.loc["brier_score", used24], 4))

    # ---------------------------------------------------------------- 2 pressure
    a1 = read("08_statistics/analysis1_pressure_effects.csv")
    good = read("08_statistics/analysis1_share_rated_good_by_pressure.csv", index_col=0)
    L += ["RESULT 2 - EFFICIENCY UNDER PRESSURE (mixed-effects, adjusted for match state, time, volume)",
          "-" * 72]
    for _, r in a1.iterrows():
        L.append(f"  {r.model:<58} {ci(r, 4)}")
        add("2 pressure", r.model, round(r.estimate, 6))
    L.append("Share of windows rated good (95% interval entirely beyond the cut-off):")
    for g, r in good.iterrows():
        L.append(f"  {g:<32} pass eff {r['pass efficiency good %']:.1f}% | xT over exp "
                 f"{r['xT over expected good %']:.1f}% | decision {r['decision value good %']:.1f}%")
    pe = a1[a1.model.str.startswith("pass efficiency | continuous")].iloc[0]
    direction = "lower" if pe.ci_high < 0 else ("higher" if pe.ci_low > 0 else "not clearly different")
    L += [f"Reading: each +10 pp of passes under pressure goes with {direction} pass efficiency "
          f"({pe.estimate:+.4f} per 10 pp). Because p already includes defender positions, a negative "
          f"value means teams execute worse under pressure than the geometry alone predicts.", ""]

    # ---------------------------------------------------------------- 3 dependence
    nd = read("07_network/network_metrics_describe.csv", index_col=0)
    bench = read("07_network/benchmark_ichinose_targeted_vs_random.csv")
    kp = read("07_network/key_player_ranking.csv").head(5)
    b1 = bench.iloc[0]
    L += ["RESULT 3 - DEPENDENCE ON KEY PLAYERS", "-" * 72,
          f"Targeted retained efficiency R_T = {nd.loc['RT_pct', 'mean']:.1f}% vs random R_R = "
          f"{nd.loc['RR_pct', 'mean']:.1f}% (gap {nd.loc['dependence_pct', 'mean']:.1f} pp).",
          f"Targeted removal was worse in {100 * b1.share_windows_targeted_worse:.1f}% of windows "
          f"(Wilcoxon {pfmt(b1.wilcoxon_p)}); same direction as Ichinose et al. (2021): "
          f"{b1.same_direction_as_ichinose_2021}.",
          f"Two-player removal: R_T2 = {nd.loc['RT2_pct', 'mean']:.1f}% vs R_R2 = {nd.loc['RR2_pct', 'mean']:.1f}%.",
          "Players whose removal costs the most efficiency (mean over ≥ 10 windows):"]
    for _, r in kp.iterrows():
        L.append(f"  {r.player} ({r.team}): {r.mean_loss_pct:.1f}% loss, top-betweenness in "
                 f"{int(r.times_top_betweenness)} of {int(r.windows)} windows")
    L.append("")
    add("3 dependence", "mean R_T (%)", round(nd.loc["RT_pct", "mean"], 2))
    add("3 dependence", "mean R_R (%)", round(nd.loc["RR_pct", "mean"], 2))
    add("3 dependence", "share of windows targeted worse", round(b1.share_windows_targeted_worse, 4))

    # ---------------------------------------------------------------- 4 attack
    a2 = read("08_statistics/analysis2_retained_efficiency_effects.csv")
    L += ["RESULT 4 - RETAINED EFFICIENCY AND ATTACKING PERFORMANCE", "-" * 72]
    for _, r in a2.iterrows():
        L.append(f"  {r.model:<42} {ci(r, 5)}")
        add("4 attack", r.model, round(r.estimate, 6))
    L.append("")

    # ---------------------------------------------------------------- 5 models
    ms = read("08_statistics/model_comparison_summary.csv", header=[0, 1], index_col=0)
    d32 = read("08_statistics/model3_vs_model2_summary.csv", index_col=0)
    L += ["RESULT 5 - VALUE ADDED BY THE PROPOSED METRICS (held-out matches)", "-" * 72]
    for m in ms.index:
        L.append(f"  {m:<30} MAE {ms.loc[m, ('MAE', 'mean')]:.5f}   RMSE {ms.loc[m, ('RMSE', 'mean')]:.5f}")
    for idx, r in d32.iterrows():
        L.append(f"  {idx}: {r.mean_difference:+.5f} (fold 2.5-97.5%: {r.ci_low:+.5f} to {r.ci_high:+.5f}); "
                 f"Model 3 better in {100 * r.share_folds_model3_better:.0f}% of folds")
        add("5 models", idx, round(r.mean_difference, 6))
    L.append("")

    # ---------------------------------------------------------------- sensitivity
    sens = read("08_statistics/sensitivity_pressure_on_pass_efficiency.csv")
    L += ["SENSITIVITY: +10 pp pressure on pass efficiency", "-" * 72]
    for _, r in sens.iterrows():
        L.append(f"  {r.model:<44} {ci(r, 4)}  (n = {r.n_windows})")
    main_est = sens.iloc[0].estimate
    flips = sens[(sens.estimate * main_est < 0) & ((sens.ci_low > 0) | (sens.ci_high < 0))]
    unclear = sens[(sens.ci_low <= 0) & (sens.ci_high >= 0)]
    if len(flips):
        L.append("  ! The sign reverses for: " + "; ".join(flips.model) +
                 ". The pressure finding depends on the model being calibrated, so report it with this caveat.")
    if len(unclear):
        L.append("  ! Not clearly different from 0 for: " + "; ".join(unclear.model) + ".")
    L += ["",
          "NOTES ON THE METHOD", "-" * 72,
          "* Euro 2020 was used only to fit the xT grid, σ, λ and the recalibration; every reported",
          "  result comes from Euro 2024.",
          "* The raw physics model under-predicts completion by about 13-15 points. Because pass",
          "  efficiency compares Σk with Σp, this bias would make almost every window look 'good'.",
          "  A two-parameter logistic recalibration fitted on Euro 2020 removes it; the raw-p",
          "  results are kept as a sensitivity check (config.USE_RECALIBRATION).",
          "* Few windows pass the proposal's '> 50% pressured' rule, so the continuous pressure",
          "  share and a median split are reported alongside it.",
          "* All results are associations from observational data, not causal effects."]
    write_text(OUT / "final_results_report.txt", "\n".join(L))
    pd.DataFrame(key).to_csv(OUT / "key_results.csv", index=False)

    idx = [{"phase": p.parent.relative_to(O).as_posix(), "file": p.name, "type": p.suffix[1:]}
           for p in sorted(O.rglob("*")) if p.is_file() and p.suffix in (".png", ".csv", ".txt", ".json")]
    pd.DataFrame(idx).to_csv(OUT / "outputs_index.csv", index=False)
    print("\n".join(L))
    print(f"\nWrote {OUT / 'final_results_report.txt'} and an index of {len(idx)} output files.")


if __name__ == "__main__":
    main()
