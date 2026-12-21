"""
PHASE 6 - Team windows and the three verdict metrics (Sections 4.1, 4.4 and 4.6).

One row per team per 10-minute regulation window of Euro 2024 with
  * eligibility (>= 20 completed open-play passes, >= 10 assessable, >= 50 % with a frame)
  * pressure share (360 rule) and the StatsBomb under_pressure share
  * match state shares (leading / drawing / trailing)
  * pass efficiency  = Σk / Σp            (good if 95 % CI > 1)
  * xT over expected = Σ(k-p)·ΔxT / possessions  (good if CI > 0)
  * decision value   = mean VA            (good if CI > 0)
  * net xT per possession, final-third entries, shot possessions
plus per-player per-90 tables (compared within position groups) and a
rolling-window (5-minute offset) version for the sensitivity check.

Outputs: outputs/06_windows/
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from src.utils import (Logger, PALETTE, bar_chart, correlation_outputs, hist, load_pickle,
                       phase_dir, save_pickle, savefig)
from src.windows import build_windows

OUT = phase_dir("06_windows")
TAG = C.ANALYSIS_TAG


def player_table(passes, minutes):
    reg = passes[passes.period.isin([1, 2]) & passes.assessable]
    agg = reg.groupby(["player_id", "player"]).agg(
        team=("team", "first"), n_assessable=("p", "size"), sum_k=("completed", "sum"),
        sum_p=("p", "sum"), xoe_total=("xoe_contrib", "sum"), va_mean=("va", "mean"),
        va_total=("va", "sum"), pressure_share=("pressured_360", "mean")).reset_index()
    mins = minutes.groupby("player_id").agg(minutes=("minutes", "sum"),
                                            position_group=("position_group",
                                                            lambda s: s.mode().iat[0]))
    agg = agg.merge(mins, on="player_id", how="left")
    agg["pass_eff"] = agg.sum_k / agg.sum_p
    agg["xoe_per90"] = agg.xoe_total * 90 / agg.minutes
    agg["va_per90"] = agg.va_total * 90 / agg.minutes
    agg["passes_per90"] = agg.n_assessable * 90 / agg.minutes
    agg = agg[(agg.minutes >= C.MIN_PLAYER_MINUTES) & (agg.n_assessable >= 30)]
    # rank within position group (VAEP reading: compare players within positions)
    for col in ("pass_eff", "xoe_per90", "va_per90"):
        agg[f"{col}_rank_in_position"] = agg.groupby("position_group")[col].rank(ascending=False)
    return agg.sort_values(["position_group", "pass_eff"], ascending=[True, False])


def main():
    log = Logger(OUT / "windows_log.txt")
    log.section(f"PHASE 6 - TEAM WINDOWS AND VERDICT METRICS ({TAG.upper()})")
    passes = load_pickle(f"passes_scored_{TAG}")
    moves = load_pickle(f"moves_{TAG}")
    poss = load_pickle(f"possessions_{TAG}")
    goals = load_pickle(f"goals_{TAG}")
    matches = load_pickle(f"matches_{TAG}")
    events = load_pickle(f"events_{TAG}")
    minutes = load_pickle(f"minutes_{TAG}")

    win = build_windows(passes, moves, poss, goals, matches, events)
    save_pickle(win, f"windows_{TAG}")
    win.to_csv(OUT / "team_windows_all.csv", index=False, float_format="%.5f")
    roll = build_windows(passes, moves, poss, goals, matches, events,
                         offset_min=C.ROLLING_OFFSET_MINUTES, bootstrap=False)
    save_pickle(roll, f"windows_offset_{TAG}")
    roll.to_csv(OUT / "team_windows_offset5_sensitivity.csv", index=False, float_format="%.5f")

    # ---------------------------------------------------------------- eligibility funnel
    n = len(win)
    f1 = win.n_completed_open_play >= C.MIN_COMPLETED_PASSES
    f2 = f1 & (win.n_assessable >= C.MIN_ASSESSABLE_PASSES)
    f3 = f2 & (win.frame_share >= C.MIN_FRAME_SHARE)
    funnel = pd.Series({"all team-windows": n,
                        f"≥ {C.MIN_COMPLETED_PASSES} completed passes": int(f1.sum()),
                        f"+ ≥ {C.MIN_ASSESSABLE_PASSES} assessable": int(f2.sum()),
                        f"+ ≥ {int(C.MIN_FRAME_SHARE * 100)}% with frame (eligible)": int(f3.sum())})
    funnel.rename("windows").to_csv(OUT / "window_eligibility_funnel.csv")
    bar_chart(funnel, "Euro 2024: team-windows kept by each eligibility rule",
              OUT / "window_eligibility_funnel.png", ylabel="Team-windows", color=PALETTE["teal"])
    sens = pd.Series({r: int(win[f"eligible_{r}"].sum()) for r in C.ELIGIBILITY_SENSITIVITY})
    sens.rename("eligible_windows").to_csv(OUT / "eligibility_threshold_sensitivity.csv")
    log("Eligibility funnel:\n" + funnel.to_string())
    log("Eligible windows under each threshold set:\n" + sens.to_string())

    el = win[win.eligible].copy()
    el.to_csv(OUT / "team_windows_eligible.csv", index=False, float_format="%.5f")
    log(f"\nEligible windows: {len(el)} from {el.match_id.nunique()} matches and {el.team.nunique()} teams")
    log(f"High-pressure windows (> {C.HIGH_PRESSURE_SHARE:.0%} of passes pressured): "
        f"{int(el.high_pressure.sum())}; median pressure share = {el.pressure_share.median():.3f}")

    # ---------------------------------------------------------------- descriptive table
    metrics = ["pass_eff", "xt_over_expected", "decision_value", "net_xt_per_possession",
               "pressure_share", "under_pressure_share", "completion_rate", "mean_p",
               "n_open_play_attempts", "n_assessable", "n_possessions", "final_third_entry_pct",
               "shot_possession_pct", "share_leading", "share_trailing"]
    desc = el[metrics].describe().T
    desc.to_csv(OUT / "window_metrics_describe.csv", float_format="%.5f")
    log("\n" + desc[["mean", "std", "min", "50%", "max"]].to_string(float_format=lambda v: f"{v:.4f}"))

    # ---------------------------------------------------------------- verdicts
    vt = pd.DataFrame({name: el[col].value_counts() for name, col in
                       [("pass efficiency", "verdict_pass_eff"), ("xT over expected", "verdict_xoe"),
                        ("decision value", "verdict_decision")]}).fillna(0).astype(int)
    vt = vt.reindex(["good", "inconclusive", "bad", "not computed"]).dropna(how="all").fillna(0)
    vt.to_csv(OUT / "verdict_counts.csv")
    log("\nVerdicts (95 % bootstrap interval vs cut-off):\n" + vt.to_string())
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(vt.shape[1])
    for lab, col in zip(vt.index, [PALETTE["teal"], PALETTE["grey"], PALETTE["red"], "#cccccc"]):
        ax.bar(vt.columns, vt.loc[lab], bottom=bottom, color=col, label=lab)
        bottom += vt.loc[lab].values
    ax.set_ylabel("Eligible team-windows")
    ax.set_title("Verdicts: good / inconclusive / bad (95% bootstrap interval)")
    ax.legend()
    savefig(fig, OUT / "verdict_counts.png")

    # ---------------------------------------------------------------- distributions
    hist(el.pass_eff, "Pass efficiency Σk / Σp per team-window", OUT / "hist_pass_efficiency.png",
         "Pass efficiency", vlines=[(1, "cut-off = 1")])
    hist(el.xt_over_expected, "xT over expected per possession", OUT / "hist_xt_over_expected.png",
         "Σ(k−p)·ΔxT / possessions", vlines=[(0, "cut-off = 0")])
    hist(el.decision_value, "Decision value (mean VA)", OUT / "hist_decision_value.png",
         "Mean VA", vlines=[(0, "cut-off = 0")])
    hist(el.net_xt_per_possession, "Net xT per possession", OUT / "hist_net_xt_per_possession.png",
         "Net xT per possession", vlines=[(0, "0")])
    hist(el.pressure_share, "Share of assessable passes under 360 pressure (≤ 2 m)",
         OUT / "hist_pressure_share.png", "Pressure share",
         vlines=[(C.HIGH_PRESSURE_SHARE, "high-pressure rule"), (el.pressure_share.median(), "median")])

    # Forest plot: pass efficiency with its interval, sorted
    s = el.sort_values("pass_eff").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = s.verdict_pass_eff.map({"good": PALETTE["teal"], "bad": PALETTE["red"]}).fillna(PALETTE["grey"])
    ax.vlines(range(len(s)), s.pass_eff_lo, s.pass_eff_hi, color=colors, lw=0.8)
    ax.scatter(range(len(s)), s.pass_eff, s=4, color="black")
    ax.axhline(1, color=PALETTE["red"], ls="--")
    ax.set_xlabel("Team-windows (sorted)")
    ax.set_ylabel("Pass efficiency with 95% CI")
    ax.set_title("Every eligible window's pass efficiency (green = good, red = bad)")
    savefig(fig, OUT / "forest_pass_efficiency.png")

    # Over the match
    by_w = el.groupby("window")[["pass_eff", "xt_over_expected", "decision_value",
                                 "pressure_share"]].agg(["mean", "sem"])
    by_w.to_csv(OUT / "metrics_by_window_index.csv", float_format="%.5f")
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (col, cut) in zip(axs.ravel(), [("pass_eff", 1), ("xt_over_expected", 0),
                                            ("decision_value", 0), ("pressure_share", None)]):
        m, se = by_w[(col, "mean")], by_w[(col, "sem")]
        ax.errorbar(m.index * 10, m, yerr=1.96 * se, marker="o", color=PALETTE["blue"], capsize=3)
        if cut is not None:
            ax.axhline(cut, color=PALETTE["red"], ls="--", lw=1)
        ax.set_title(col)
        ax.set_xlabel("Window start (0 = kick-off, 50 = 2nd half)")
    fig.suptitle("Mean (95% CI) by match window")
    savefig(fig, OUT / "metrics_by_window_index.png")

    # Pressure vs metrics
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (col, cut) in zip(axs, [("pass_eff", 1), ("xt_over_expected", 0), ("decision_value", 0)]):
        ax.scatter(el.pressure_share, el[col], s=10, alpha=0.5, color=PALETTE["blue"])
        ok = el[["pressure_share", col]].dropna()
        b = np.polyfit(ok.pressure_share, ok[col], 1)
        xs = np.linspace(ok.pressure_share.min(), ok.pressure_share.max(), 50)
        ax.plot(xs, np.polyval(b, xs), color=PALETTE["red"], lw=2, label=f"slope {b[0]:.3f}")
        ax.axhline(cut, color=PALETTE["grey"], ls="--")
        ax.set_xlabel("Pressure share")
        ax.set_ylabel(col)
        ax.legend()
    fig.suptitle("Verdict metrics against defensive pressure (eligible windows)")
    savefig(fig, OUT / "scatter_metrics_vs_pressure.png")

    # Team ranking
    team = el.groupby("team").agg(windows=("pass_eff", "size"), pass_eff=("pass_eff", "mean"),
                                  xt_over_expected=("xt_over_expected", "mean"),
                                  decision_value=("decision_value", "mean"),
                                  net_xt_per_possession=("net_xt_per_possession", "mean"),
                                  pressure_share=("pressure_share", "mean")).sort_values("pass_eff",
                                                                                          ascending=False)
    team.to_csv(OUT / "team_summary.csv", float_format="%.5f")
    for col, cut, fmt in [("pass_eff", 1, "{:.3f}"), ("xt_over_expected", 0, "{:.4f}"),
                          ("decision_value", 0, "{:.4f}")]:
        s = team[col].sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.barh(s.index[::-1], s.values[::-1],
                color=[PALETTE["teal"] if v > cut else PALETTE["red"] for v in s.values[::-1]])
        ax.axvline(cut, color="black", lw=1)
        ax.set_xlim(left=min(s.min(), cut) - abs(s.max() - s.min()) * 0.05) if col == "pass_eff" else None
        ax.set_title(f"Euro 2024 teams: mean {col} over eligible windows")
        savefig(fig, OUT / f"team_ranking_{col}.png")

    # Correlation of window variables
    correlation_outputs(el, ["pass_eff", "xt_over_expected", "decision_value", "net_xt_per_possession",
                             "pressure_share", "under_pressure_share", "completion_rate", "mean_p",
                             "n_open_play_attempts", "n_possessions", "final_third_entry_pct",
                             "shot_possession_pct", "share_leading", "share_trailing", "window"],
                        "Euro 2024 team-windows: correlation of variables", OUT, "window_metrics")

    # ---------------------------------------------------------------- players
    players = player_table(passes, minutes)
    players.to_csv(OUT / "player_metrics_per90.csv", index=False, float_format="%.4f")
    log(f"\nPlayers with ≥ {C.MIN_PLAYER_MINUTES} minutes and ≥ 30 assessable passes: {len(players)}")
    groups = [g for g in ["DEF", "MID", "FWD"] if g in set(players.position_group)]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, (col, cut) in zip(axs, [("pass_eff", 1), ("xoe_per90", 0), ("va_per90", 0)]):
        data = [players.loc[players.position_group == g, col].dropna() for g in groups]
        ax.boxplot(data, tick_labels=groups)
        ax.axhline(cut, color=PALETTE["red"], ls="--")
        ax.set_title(col)
    fig.suptitle("Player metrics by position group (compare players only within a group)")
    savefig(fig, OUT / "player_metrics_by_position.png")
    for g in groups:
        top = players[players.position_group == g].nlargest(10, "pass_eff").set_index("player")["pass_eff"]
        bar_chart(top, f"Top 10 {g} by pass efficiency (≥{C.MIN_PLAYER_MINUTES} min)",
                  OUT / f"top10_pass_efficiency_{g}.png", horizontal=True, ylabel="Pass efficiency",
                  fmt="{:.3f}", color=PALETTE["teal"])
    correlation_outputs(players, ["pass_eff", "xoe_per90", "va_per90", "va_mean", "passes_per90",
                                  "pressure_share", "minutes"],
                        "Player metrics: correlation", OUT, "player_metrics")
    log.close()


if __name__ == "__main__":
    main()
