"""
PHASE 2 - Exploratory data analysis and cleaning (Section 3 and 4.1).

For each tournament this script
  1. flattens events, lineups and 360 freeze frames into tables (metres),
  2. explores the data (event types, pass types, outcomes, lengths, ball speed,
     360 coverage, defensive distance, missing values, correlations),
  3. applies the cleaning rules and shows WHICH DATA IS USED AND WHICH IS REMOVED
     (an exclusion funnel with the reason for every removed pass),
  4. saves the cleaned tables to data/processed/ for the next phases.

Outputs: outputs/02_eda/  (png figures, csv tables, data_used_vs_removed.txt)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from src import preprocess as P
from src.utils import (Logger, PALETTE, bar_chart, correlation_outputs, draw_pitch, hist,
                       phase_dir, pitch_heatmap, save_pickle, savefig, write_text, xt_cell)

OUT = phase_dir("02_eda")


def eda_tournament(tag: str, log: Logger) -> dict:
    role = C.TOURNAMENTS[tag]["role"]
    log.section(f"{tag.upper()} ({role})")
    d = OUT / tag
    d.mkdir(exist_ok=True)

    # ---------------------------------------------------------------- load
    matches = P.load_matches(tag)
    events, missing_ev = P.load_events(tag, matches)
    log(f"Matches in match list: {len(matches)}; with events: {events.match_id.nunique()}"
        + (f"; missing events for {missing_ev}" if missing_ev else ""))
    log(f"Events loaded: {len(events):,}  |  columns: {events.shape[1]}")

    # ---------------------------------------------------------------- matches
    matches["total_goals"] = matches.home_score + matches.away_score
    matches.to_csv(d / "matches_overview.csv", index=False)
    bar_chart(matches.stage.value_counts(), f"{tag}: matches per tournament stage",
              d / "matches_per_stage.png", ylabel="Matches")
    bar_chart(matches.total_goals.value_counts().sort_index(), f"{tag}: goals per match",
              d / "goals_per_match.png", xlabel="Goals in the match", ylabel="Matches")

    # ---------------------------------------------------------------- events
    et = events.type.value_counts()
    et.rename("count").to_csv(d / "event_type_counts.csv")
    bar_chart(et.head(20), f"{tag}: 20 most common event types", d / "event_types_top20.png",
              horizontal=True, ylabel="Events")
    period_counts = events.period.value_counts().sort_index()
    period_counts.index = period_counts.index.map(
        {1: "1st half", 2: "2nd half", 3: "ET 1", 4: "ET 2", 5: "Penalties"})
    bar_chart(period_counts, f"{tag}: events per period", d / "events_per_period.png",
              ylabel="Events", color=PALETTE["grey"])

    # ---------------------------------------------------------------- passes + 360
    log("Building pass table and joining 360 freeze frames ...")
    passes = P.build_pass_table(tag, events, matches)
    log(f"Passes (periods 1-4): {len(passes):,}")

    bar_chart(passes.pass_type.fillna("Open play (no type)").value_counts(),
              f"{tag}: pass types", d / "pass_types.png", horizontal=True, ylabel="Passes")
    bar_chart(passes.pass_outcome.fillna("Completed").value_counts(),
              f"{tag}: pass outcomes", d / "pass_outcomes.png", ylabel="Passes",
              color=PALETTE["teal"])
    bar_chart(passes.pass_height.value_counts(), f"{tag}: pass height", d / "pass_height.png",
              ylabel="Passes", color=PALETTE["purple"])

    # Missing values in the fields the study needs
    key = ["x", "y", "end_x", "end_y", "duration", "player_id", "pass_height",
           "recipient_id", "min_opp_dist", "visible_area_m2"]
    miss = (passes[key].isna().mean() * 100).sort_values(ascending=False)
    miss.rename("missing_pct").to_csv(d / "missing_values_pct.csv")
    bar_chart(miss, f"{tag}: missing values in pass fields (%)", d / "missing_values.png",
              ylabel="% of passes missing", fmt="{:.1f}", color=PALETTE["amber"])

    # ---------------------------------------------------------------- funnel
    funnel = P.funnel_table(passes)
    funnel.to_csv(d / "pass_exclusion_funnel.csv", index=False)
    log("\nPass exclusion funnel (first rule each pass fails):")
    log(funnel.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    labels = [s.replace("remove: ", "– ") for s in funnel.step]
    colors = [PALETTE["grey"]] + [PALETTE["red"]] * (len(funnel) - 2) + [PALETTE["teal"]]
    ax.barh(labels[::-1], funnel.remaining[::-1], color=colors[::-1])
    for i, (v, pct) in enumerate(zip(funnel.remaining[::-1], funnel.remaining_pct[::-1])):
        ax.text(v, i, f" {v:,} ({pct:.0f}%)", va="center", fontsize=8)
    ax.set_xlabel("Passes remaining after the step")
    ax.set_title(f"{tag}: which passes are used and which are removed")
    savefig(fig, d / "pass_exclusion_funnel.png")
    removed = passes.loc[~passes.assessable, "exclusion_reason"].value_counts()
    bar_chart(removed, f"{tag}: removed passes by reason", d / "removed_passes_by_reason.png",
              horizontal=True, ylabel="Passes removed", color=PALETTE["red"])

    # ---------------------------------------------------------------- distributions
    hist(passes.pass_length, f"{tag}: pass length", d / "hist_pass_length.png", "Pass length (m)")
    hist(passes.duration.clip(upper=6), f"{tag}: recorded pass duration (clipped at 6 s)",
         d / "hist_pass_duration.png", "Duration (s)")
    hist(passes.implied_ball_speed.clip(upper=60), f"{tag}: implied ball speed",
         d / "hist_ball_speed.png", "Length / duration (m/s)",
         vlines=[(C.MIN_BALL_SPEED, "min plausible"), (C.MAX_BALL_SPEED, "max plausible"),
                 (C.BALL_SPEED, "15 m/s fallback")])
    fr = passes[passes.has_frame]
    hist(fr.min_opp_dist.clip(upper=25), f"{tag}: distance from passer to nearest visible opponent",
         d / "hist_nearest_opponent.png", "Metres (clipped at 25)", bins=50,
         vlines=[(C.PRESSURE_RADIUS, "2 m pressure line")])
    hist(fr.n_opponents_visible, f"{tag}: visible opponents per freeze frame",
         d / "hist_visible_opponents.png", "Opponents visible", bins=np.arange(0, 13) - 0.5)
    hist(fr.visible_area_m2, f"{tag}: camera visible area per freeze frame",
         d / "hist_visible_area.png", "Visible area (m²)")

    # Pressure definitions compared (360 distance vs StatsBomb tag)
    ass = passes[passes.assessable].copy()
    ct = pd.crosstab(ass.under_pressure, ass.pressured_360.astype(bool),
                     rownames=["StatsBomb under_pressure"], colnames=["360: opponent within 2 m"])
    ct.to_csv(d / "pressure_definitions_crosstab.csv")
    comp = pd.Series({"360 opponent within 2 m": ass.pressured_360.astype(float).mean() * 100,
                      "StatsBomb under_pressure tag": ass.under_pressure.mean() * 100})
    bar_chart(comp, f"{tag}: share of assessable passes under pressure (%)",
              d / "pressure_share_definitions.png", ylabel="% of passes", fmt="{:.1f}",
              color=PALETTE["amber"])
    comp_rate = ass.groupby(ass.pressured_360.astype(bool)).completed.mean() * 100
    comp_rate.index = comp_rate.index.map({False: "Not pressured", True: "Pressured (≤2 m)"})
    bar_chart(comp_rate, f"{tag}: completion rate by 360 pressure", d / "completion_by_pressure.png",
              ylabel="Completion %", fmt="{:.1f}", color=PALETTE["teal"])

    # Per-match 360 coverage
    op = passes[passes.open_play]
    cov = op.groupby("match_id").agg(frame_share=("has_frame", "mean"),
                                     assessable_share=("assessable", "mean"))
    cov.to_csv(d / "coverage_by_match.csv")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(range(len(cov)), cov.frame_share * 100, color=PALETTE["grey"], label="has 360 frame")
    ax.bar(range(len(cov)), cov.assessable_share * 100, color=PALETTE["teal"], label="assessable")
    ax.set_xlabel("Match (sorted by match_id)")
    ax.set_ylabel("% of open-play passes")
    ax.set_title(f"{tag}: 360 coverage of open-play passes per match")
    ax.legend()
    savefig(fig, d / "coverage_by_match.png")

    # Pitch maps: where passes start, and where they are assessable (camera bias)
    ix, iy = xt_cell(op.x.fillna(0), op.y.fillna(0))
    cnt = np.zeros((C.XT_BINS_Y, C.XT_BINS_X))
    good = np.zeros_like(cnt)
    np.add.at(cnt, (iy, ix), 1)
    np.add.at(good, (iy, ix), op.assessable.values)
    pitch_heatmap(cnt, f"{tag}: open-play pass starts (count)", d / "pitch_pass_starts.png",
                  cmap="Blues", fmt="{:.0f}", cbar_label="Passes")
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(cnt > 0, good / cnt * 100, np.nan)
    pitch_heatmap(share, f"{tag}: % of passes assessable by start zone (camera coverage)",
                  d / "pitch_assessable_share.png", cmap="Greens", fmt="{:.0f}",
                  cbar_label="% assessable")

    # Correlations among pass-level features (assessable passes)
    num = ["completed", "pass_length", "duration", "implied_ball_speed", "T_ball", "x", "end_x",
           "min_opp_dist", "n_opp_within_5m", "n_teammates_visible", "n_opponents_visible",
           "visible_area_m2", "under_pressure", "pressured_360"]
    correlation_outputs(ass.assign(under_pressure=ass.under_pressure.astype(int),
                                   pressured_360=ass.pressured_360.astype(float)),
                        num, f"{tag}: correlation of pass features (assessable passes)", d,
                        "pass_features")
    ass[num].describe().T.to_csv(d / "pass_features_describe.csv", float_format="%.3f")

    # ---------------------------------------------------------------- other tables
    possessions = P.build_possessions(events)
    goals = P.build_goals(events)
    minutes = P.load_minutes(tag, matches, events)
    pp = possessions.play_pattern.value_counts()
    bar_chart(pp, f"{tag}: possessions by play pattern (green = counted in xT per possession)",
              d / "possessions_play_pattern.png", horizontal=True, ylabel="Possessions",
              color=[PALETTE["teal"] if v in C.ELIGIBLE_POSSESSION_PATTERNS else PALETTE["grey"]
                     for v in pp.index])
    log(f"Possessions: {len(possessions):,} (eligible for xT per possession: "
        f"{possessions.eligible.sum():,}); goals: {len(goals)}; player-match rows: {len(minutes)}")

    # ---------------------------------------------------------------- save
    for name, df in [("matches", matches), ("events", events), ("passes", passes),
                     ("possessions", possessions), ("goals", goals), ("minutes", minutes)]:
        save_pickle(df, f"{name}_{tag}")
    log(f"Saved cleaned tables to data/processed/*_{tag}.pkl")

    return {
        "tournament": tag, "role": role, "matches": len(matches),
        "matches_with_360": int(passes.groupby("match_id").has_frame.any().sum()),
        "events": len(events), "passes": len(passes),
        "open_play_passes": int(passes.open_play.sum()),
        "passes_with_frame": int(passes.has_frame.sum()),
        "assessable_passes": int(passes.assessable.sum()),
        "assessable_strict": int(passes.assessable_strict.sum()),
        "completion_rate_assessable_pct": round(ass.completed.mean() * 100, 1),
        "pressured_360_pct": round(ass.pressured_360.astype(float).mean() * 100, 1),
        "under_pressure_tag_pct": round(ass.under_pressure.mean() * 100, 1),
        "possessions": len(possessions), "eligible_possessions": int(possessions.eligible.sum()),
        "goals": len(goals),
    }


def main():
    log = Logger(OUT / "eda_log.txt")
    log.section("PHASE 2 - EXPLORATORY DATA ANALYSIS AND CLEANING")
    summaries = [eda_tournament(tag, log) for tag in C.TOURNAMENTS]
    summ = pd.DataFrame(summaries).set_index("tournament")
    summ.T.to_csv(OUT / "dataset_summary_both_tournaments.csv")

    # Side-by-side comparison chart
    cols = ["passes", "open_play_passes", "passes_with_frame", "assessable_passes"]
    fig, ax = plt.subplots(figsize=(9, 5))
    summ[cols].T.plot.bar(ax=ax, color=[PALETTE["amber"], PALETTE["blue"]])
    ax.set_ylabel("Passes")
    ax.set_title("Passes kept at each stage: Euro 2020 (fitting) vs Euro 2024 (analysis)")
    plt.setp(ax.get_xticklabels(), rotation=0)
    savefig(fig, OUT / "passes_by_stage_both_tournaments.png")

    # Plain-language summary of what is used and removed
    lines = ["DATA USED AND DATA REMOVED", "=" * 60, ""]
    for tag, s in summ.iterrows():
        f = pd.read_csv(OUT / tag / "pass_exclusion_funnel.csv")
        lines += [f"{tag.upper()} - role: {s.role}",
                  f"  Matches: {s.matches} (with 360 data: {s.matches_with_360})",
                  f"  Events: {s.events:,}", f"  Passes (periods 1-4): {s.passes:,}", ""]
        for _, r in f.iterrows():
            if r.step.startswith("remove"):
                lines.append(f"  {r.step:<70} -{r.removed:>7,}  -> {r.remaining:>7,} left")
        lines += [f"  USED (assessable open-play passes): {s.assessable_passes:,} "
                  f"({100 * s.assessable_passes / s.passes:.1f}% of all passes)",
                  f"  Strict-coverage subset (sensitivity): {s.assessable_strict:,}",
                  f"  Completion rate of used passes: {s.completion_rate_assessable_pct}%",
                  f"  Pressured by 360 rule (<=2 m): {s.pressured_360_pct}% | "
                  f"StatsBomb under_pressure tag: {s.under_pressure_tag_pct}%", ""]
    lines += ["Why passes are removed:",
              "  * Set pieces (corners, free kicks, throw-ins, kick-offs, goal kicks) are not open play.",
              "  * Out / offside / unknown / injury-clearance outcomes cannot be judged by a control model.",
              "  * Without a 360 frame there are no defender positions, so p cannot be computed.",
              "  * If the camera did not see the passer, path and target, unseen defenders could",
              "    have intercepted, so the pass is not assessable (Section 4.1).",
              "  * A frame with no visible teammate besides the passer is treated as a camera gap.",
              "", "Other data used:",
              "  * Euro 2020 is used ONLY to fit the xT grid and the pass-probability parameters.",
              "  * Euro 2024 windows use regulation time (periods 1-2); extra time is excluded.",
              f"  * Possessions counted for xT per possession: play patterns {C.ELIGIBLE_POSSESSION_PATTERNS}.",
              "  * Penalty shoot-outs (period 5) are excluded everywhere."]
    write_text(OUT / "data_used_vs_removed.txt", "\n".join(lines))
    log("\n" + "\n".join(lines))
    log.close()


if __name__ == "__main__":
    main()
