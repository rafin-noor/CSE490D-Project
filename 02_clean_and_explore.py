"""
PHASE 2 - Clean the data and look at it.

Builds the tables that every later phase uses, and shows which passes are kept, which are
removed and why, and how the receiver of each pass is found.

Results: outputs/02_eda/
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from src import data
from src.utils import (BLUE, ORANGE, TAG_COLOR, Logger, bar_chart, correlation_outputs, draw_pitch,
                       histogram, label, phase_dir, save_table, savefig)

OUT = phase_dir("02_eda")
EVENT_COLUMNS = ["id", "match_id", "period", "clock", "minute", "type", "team", "player", "x", "y", "end_x",
                 "end_y", "outcome", "pass_type", "shot_type", "xg"]


def build(tag: str):
    """Clean tables of one tournament, saved in data/processed/."""
    matches = data.load_matches(tag)
    events, passes, runs = [], [], []
    for match_id in matches.match_id:
        ev = data.load_events(tag, match_id)
        events.append(ev)
        passes.append(data.build_passes(tag, ev, match_id))
        runs.append(data.build_runs(ev))
    events, passes = pd.concat(events, ignore_index=True), pd.concat(passes, ignore_index=True)
    runs = pd.concat(runs, ignore_index=True)
    save_table(matches, f"matches_{tag}")
    save_table(events[EVENT_COLUMNS], f"events_{tag}")
    save_table(passes, f"passes_{tag}")
    save_table(runs, f"runs_{tag}")
    return matches, events, passes, runs


def cleaning_figure(tables: dict):
    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 3.9), sharey=True)
    for ax, (tag, t) in zip(axes, tables.items()):
        y = np.arange(len(t))[::-1]
        ax.barh(y, t.left_pct, height=0.62, color=BLUE)
        ax.barh(y, 100 - t.left_pct, left=t.left_pct, height=0.62, color="#e9e9e9")
        for yi, left in zip(y, t.left):
            ax.text(2, yi, f"{left:,}", va="center", color="white", fontsize=9)
        ax.set_yticks(y, ["all passes"] + ["without: " + s for s in t.step[1:]])
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of all passes still in use")
        ax.tick_params(axis="y", length=0)
        ax.set_title(label(tag))
    savefig(fig, OUT / "cleaning_steps.png")


def receiver_check(tables: dict, log) -> None:
    """How do we know which team-mate a pass was meant for? For failed passes with a recorded receiver we
    can test the rule for the others: does the line of the kick lead to the same team-mate?"""
    rows = []
    for tag, p in tables.items():
        k = p[p.kept]
        known = k[k.receiver_from == "recorded"]
        guess = np.array([m[data.nearest_to_kick(m, np.array([x, y]), np.array([ex, ey]))] for m, x, y, ex, ey in
                          zip(known.mates, known.x, known.y, known.end_x, known.end_y)])
        same = (guess == known[["receiver_x", "receiver_y"]].to_numpy()).all(axis=1)
        n = k.receiver_from.value_counts()
        rows.append({"tournament": label(tag), "completed_passes": n["completed pass"], "failed_receiver_recorded": n["recorded"],
                     "failed_line_of_the_kick": n["line of the kick"], "line_finds_recorded_receiver_pct": 100 * same.mean(),
                     "ball_lost_m_before_receiver": (np.hypot(known.aim_x - known.x, known.aim_y - known.y) - known.length).median()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "how_the_receiver_is_found.csv", index=False, float_format="%.1f")
    log("\nWho was each pass meant for? (passes in use)")
    log.table(t[["tournament", "completed_passes", "failed_receiver_recorded", "failed_line_of_the_kick"]], 0)
    log("   Failed passes: StatsBomb records the intended receiver for most of them. For the others we take the\n"
        "   team-mate closest to the line of the kick. Where we can check it, that rule finds the recorded receiver in "
        + ", ".join(f"{v:.0f}%" for v in t.line_finds_recorded_receiver_pct) + "\n   of the passes (same order of tournaments).")


def completion_by_distance(tables: dict):
    edges = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15]
    rows = []
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for tag, p in tables.items():
        k = p[p.kept]
        g = k.groupby(pd.cut(k.rival_distance, edges), observed=True)
        t = g.agg(passes=("completed", "size"), distance=("rival_distance", "mean"),
                  completed_pct=("completed", lambda s: 100 * s.mean())).reset_index(drop=True)
        rows.append(t.assign(tournament=label(tag)))
        ax.plot(t.distance, t.completed_pct, marker="o", ms=6, mec="white", color=TAG_COLOR[tag], label=label(tag))
    ax.grid(axis="y")
    ax.set_xlabel("distance from the passer to the nearest opponent (m)")
    ax.set_ylabel("% of passes completed")
    ax.set_title("Passes fail more often when an opponent is close")
    ax.legend()
    savefig(fig, OUT / "completion_by_opponent_distance.png")
    pd.concat(rows).to_csv(OUT / "completion_by_opponent_distance.csv", index=False, float_format="%.2f")


def pass_map(p: pd.DataFrame):
    """A random sample of final-third passes: completed against failed."""
    s = p[p.kept & (p.end_x > C.PITCH_LENGTH * 2 / 3)].sample(300, random_state=C.SEED)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    draw_pitch(ax)
    for done, color, name in ((1, BLUE, "completed"), (0, ORANGE, "failed")):
        q = s[s.completed == done]
        ax.quiver(q.x, q.y, q.end_x - q.x, q.end_y - q.y, angles="xy", scale_units="xy", scale=1,
                  width=0.0022, color=color, alpha=0.75, label=f"{name} ({len(q)})", zorder=3)
    ax.legend(loc="lower left", ncol=2)
    ax.set_title(f"300 random passes into the final third, {label(C.MAIN_TAG)}")
    savefig(fig, OUT / "pass_map_final_third.png")


def main():
    log = Logger(OUT / "eda_log.txt", "PHASE 2 - CLEAN THE DATA AND LOOK AT IT")
    passes, cleaning, summary, photos = {}, {}, [], []
    for tag in C.TOURNAMENTS:
        matches, events, p, runs = build(tag)
        passes[tag], cleaning[tag] = p, data.cleaning_table(p)
        log(f"\n{label(tag)}: {len(matches)} matches, {len(events):,} events, {len(p):,} passes, "
            f"{len(runs):,} runs with the ball")
        log.table(cleaning[tag], 1)
        k = p[p.kept]
        summary.append({"tournament": label(tag), "matches": len(matches), "events": len(events), "passes": len(p),
                        "passes_kept": len(k), "completed_pct": 100 * k.completed.mean(),
                        "median_length_m": k.length.median(), "median_travel_time_s": k.travel_time.median(),
                        "median_nearest_opponent_m": k.rival_distance.median()})
        photos.append({"tournament": label(tag), "pass_photos": int(p.has_photo.sum()),
                       "passer_within_1m_of_event_pct": 100 * (p.actor_error[p.has_photo] <= 1).mean()})
        if tag == C.MAIN_TAG:
            bar_chart(events.type.value_counts().head(15), f"Events by type, {label(tag)}", OUT / "events_by_type.png")
            events.type.value_counts().rename_axis("type").to_csv(OUT / "events_by_type.csv", header=["events"])

    pd.concat([t.assign(tournament=label(k)) for k, t in cleaning.items()]).to_csv(
        OUT / "cleaning_steps.csv", index=False, float_format="%.1f")
    pd.DataFrame(summary).to_csv(OUT / "tournament_summary.csv", index=False, float_format="%.2f")
    pd.DataFrame(photos).to_csv(OUT / "photo_check.csv", index=False, float_format="%.2f")
    log("\nPhoto check: does the player marked in the photo stand where the event says?")
    log.table(pd.DataFrame(photos), 2)

    main_passes = passes[C.MAIN_TAG]
    missing = main_passes[["x", "end_x", "duration", "height", "outcome", "recipient", "rival_distance", "photo_gap"]]
    missing = missing.isna().sum().rename("missing").to_frame().assign(pct=lambda d: 100 * d.missing / len(main_passes))
    missing.to_csv(OUT / "missing_values.csv", index_label="column", float_format="%.1f")
    k = main_passes[main_passes.kept]
    numbers = ["length", "forward", "travel_time", "rival_distance", "n_mates", "n_rivals", "completed"]
    k[numbers].describe().T.to_csv(OUT / "pass_summary_statistics.csv", float_format="%.3f")

    receiver_check(passes, log)
    cleaning_figure(cleaning)
    completion_by_distance(passes)
    pass_map(main_passes)
    histogram(k.length.clip(upper=60), f"Pass length, {label(C.MAIN_TAG)}", OUT / "pass_length.png",
              "metres (longer passes are counted at 60)")
    histogram(k.travel_time.clip(upper=4), f"Time from the kick to the ball's arrival, {label(C.MAIN_TAG)}",
              OUT / "ball_travel_time.png", "seconds (longer times are counted at 4)")
    correlation_outputs(k[numbers].assign(under_pressure_tag=k.under_pressure, start_x=k.x, end_x=k.end_x),
                        f"Pass features, {label(C.MAIN_TAG)}", OUT, "pass_features")
    log.close()


if __name__ == "__main__":
    main()
