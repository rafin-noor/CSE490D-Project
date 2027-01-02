"""
PHASE 9 - THE TWO OUTPUTS AND THE FINAL VERDICT.

  Output 1 decides: is the team's passing GOOD or BAD? It is the score that follows results (phase 8 C).
  Output 2 warns:   does the team depend on one player? It shows a risk and does not change the verdict.

Everything a reader needs is in outputs/FINAL/ :
  OUTPUT_1_passing_under_pressure   table (csv) and figure (png)
  OUTPUT_2_network_resilience       table (csv) and figure (png)
  final_verdict                     both outputs side by side (csv), in words (txt) and as a map (png)
  answers_to_the_research_questions the four questions of the proposal (txt, png), made by phase 10
  how_safe_are_the_verdicts         every verdict tested in 16 ways (csv, txt, png), made by phase 11
The same files about the verdicts of the second test tournament are in outputs/FINAL/world_cup_2022/.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import config as C
from src.utils import INK, MUTED, label, load_values, savefig, text_table
from src.verdict import COLORS, LEVELS, verdict_figure

output1 = importlib.import_module("06_output1_passing_under_pressure")
ONE, TWO = "OUTPUT_1_passing_under_pressure", "OUTPUT_2_network_resilience"
WARNING = {"GOOD": "can play without its key player", "PROBABLY GOOD": "can probably play without its key player",
           "AVERAGE": "", "PROBABLY BAD": "probably depends on its key player", "BAD": "depends on its key player"}
MARKER = {"GOOD": "^", "PROBABLY GOOD": "^", "AVERAGE": "o", "PROBABLY BAD": "v", "BAD": "v"}


# ------------------------------------------------------------------ map
def label_points(ax, t: pd.DataFrame) -> None:
    """Write every team's name next to its dot. A name must be closer to its own dot than to any other
    dot and must not cover anything. If there is no room, it moves away and a thin line leads to the dot."""
    fig = ax.figure
    fig.canvas.draw()
    pixel = fig.dpi / 72                                          # offsets are in points, boxes in pixels
    dots = ax.transData.transform(t[["output_1", "output_2"]].to_numpy())
    frame = ax.get_window_extent()
    bold = t.final_verdict.isin(["GOOD", "BAD"]).to_numpy()
    named = t.final_verdict.ne("AVERAGE").to_numpy()
    sizes = []
    for i, team in enumerate(t.team):
        text = ax.text(0, 0, team, fontsize=9 if named[i] else 7.5, fontweight="bold" if bold[i] else "normal")
        box = text.get_window_extent()
        sizes.append((box.width, box.height))
        text.remove()
    angles = np.deg2rad(np.arange(0, 360, 22.5))
    spots = [(r * np.cos(a), r * np.sin(a), r) for r in (8, 15, 24, 34) for a in angles]

    def box_at(i, spot):
        w, h = sizes[i]
        x, y = dots[i] + np.array(spot[:2]) * pixel
        left = x if spot[0] > 1 else x - w if spot[0] < -1 else x - w / 2
        bottom = y - h / 2 + h / 2 * np.sign(round(spot[1], 6)) * min(1, abs(spot[1]) / 6)
        return left, bottom, left + w, bottom + h

    def gaps(box):                                                # from every dot to the box
        dx = np.maximum(np.maximum(box[0] - dots[:, 0], dots[:, 0] - box[2]), 0)
        dy = np.maximum(np.maximum(box[1] - dots[:, 1], dots[:, 1] - box[3]), 0)
        return np.hypot(dx, dy)

    def cost(i, spot, boxes):
        box = box_at(i, spot)
        far = gaps(box)
        total = spot[2] * 2.0 + (0 if spot[0] > 1 else 3)          # near is better, right of the dot is better
        others = np.delete(far, i)
        total += 60 * (others < 7 * pixel).sum()                   # covers or touches another dot
        total += 200 * (others.min() < far[i] + 2 * pixel) * (spot[2] < 20)        # looks like another dot's name
        for j, b in boxes.items():
            if j != i:
                wide, high = min(box[2], b[2]) - max(box[0], b[0]), min(box[3], b[3]) - max(box[1], b[1])
                total += 400 * (wide > -3 * pixel and high > -1 * pixel)
        total += 500 * (box[0] < frame.x0 or box[2] > frame.x1 + 40 * pixel or box[1] < frame.y0 or box[3] > frame.y1)
        return total

    order, boxes, chosen = np.argsort(~named, kind="stable"), {}, {}
    for _ in range(4):                                            # go round until the names have settled
        for i in order:
            chosen[i] = min(spots, key=lambda s: cost(i, s, boxes))
            boxes[i] = box_at(i, chosen[i])
    for i in order:
        left, bottom, right, top = boxes[i]
        if chosen[i][2] >= 20:
            end = (np.clip(dots[i][0], left, right), np.clip(dots[i][1], bottom, top))
            a, b = ax.transData.inverted().transform([dots[i], end])
            ax.plot(*zip(a, b), color="#9a9a9a", lw=0.8, zorder=2)
        x, y = ax.transData.inverted().transform((left, bottom))
        ax.text(x, y, t.team.iloc[i], fontsize=9 if named[i] else 7.5, color=INK if named[i] else MUTED,
                fontweight="bold" if bold[i] else "normal", va="bottom", ha="left", zorder=5)


def verdict_map(t: pd.DataFrame, title: str, path: Path) -> None:
    """Both scores in one picture: colour = output 1 (the verdict), shape = output 2 (the warning)."""
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    ax.axvline(1, color="#bdbdbd", lw=1, zorder=1)
    ax.axhline(1, color="#bdbdbd", lw=1, zorder=1)
    for r in t.itertuples():
        ax.plot(r.output_1, r.output_2, MARKER[r.verdict_2], ms=10, color=COLORS[r.final_verdict], mec="white", mew=1.3, zorder=4)
    ax.margins(0.1)
    low, high = ax.get_xlim()
    ax.set_xlim(low, high + 0.05 * (high - low))                  # room for names on the right
    ax.set_xlabel("Output 1, passing under pressure  (1.00 = like the other teams, right is better)")
    ax.set_ylabel("Output 2, network resilience  (1.00 = like the other teams, up is better)")
    ax.set_title(title)
    colours = [Line2D([], [], ls="", marker="o", ms=9, color=COLORS[v], label=v) for v in LEVELS]
    shapes = [Line2D([], [], ls="", marker=m, ms=9, color=MUTED, label=text) for m, text in (
        ("^", "can (probably) play\nwithout its key player"), ("o", "like the other teams"), ("v", "(probably) depends on\nits key player"))]
    first = ax.legend(handles=colours, title="passing (output 1)", loc="upper left", bbox_to_anchor=(1.01, 1), alignment="left")
    ax.add_artist(first)
    ax.legend(handles=shapes, title="network (output 2)", loc="upper left", bbox_to_anchor=(1.01, 0.66), alignment="left")
    fig.tight_layout()
    fig.canvas.draw()
    label_points(ax, t)
    savefig(fig, path)


# ------------------------------------------------------------------ text
def listing(t: pd.DataFrame, start: str = "") -> list[str]:
    lines = []
    for level in LEVELS:
        q = t[t[start + "verdict"] == level].sort_values(start + "score", ascending="BAD" in level)
        names = ", ".join(f"{r.team} ({r[start + 'score']:.3f})" for _, r in q.iterrows()) or "none"
        lines.append(f"    {level + ':':<15} {f'{len(q)} teams' if level == 'AVERAGE' else names}")
    return lines


def warning(r) -> str:
    text = WARNING[r.verdict_2]
    if text and r.key_in_matches > 1 and "depends" in text:
        text += f" (most often {r.key_player}, {r.key_in_matches} of {r.matches} matches)"
    return text


def final(tag: str, folder: Path) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    one = pd.read_csv(C.OUT_DIR / "06_output1" / f"teams_{tag}.csv")
    two = pd.read_csv(C.OUT_DIR / "07_output2" / f"teams_{tag}.csv")
    one[["team", "matches", "passes", "pressured_pct", "completed", "expected", "extra_passes_per_match", "score", "by_luck_pct", "verdict",
         "pressured_passes", "pressured_score", "pressured_by_luck_pct", "pressured_verdict"]].to_csv(folder / f"{ONE}.csv", index=False, float_format="%.3f")
    two[["team", "matches", "key_player", "key_in_matches", "left_pct", "expected_pct", "score", "by_luck_pct", "verdict"]].to_csv(
        folder / f"{TWO}.csv", index=False, float_format="%.3f")
    output1.figure(one, tag, folder / f"{ONE}.png")
    verdict_figure(two, f"Output 2. Network resilience, {label(tag)}",
                   [("", "How much is left without the key player, compared with the other teams", "left / expected   (1.00 = like the other teams)")],
                   folder / f"{TWO}.png")

    both = one[["team", "matches", "score", "verdict"]].rename(columns={"score": "output_1", "verdict": "verdict_1"}).merge(
        two[["team", "score", "verdict", "key_player", "key_in_matches"]].rename(columns={"score": "output_2", "verdict": "verdict_2"}), on="team")
    both["final_verdict"] = both.verdict_1
    both["warning"] = [warning(r) for r in both.itertuples()]
    both = both.sort_values(["final_verdict", "output_1"], key=lambda s: s.map(LEVELS.index) if s.name == "final_verdict" else -s, ignore_index=True)
    shown = both[["team", "output_1", "verdict_1", "output_2", "verdict_2", "final_verdict", "warning"]]
    shown.to_csv(folder / "final_verdict.csv", index=False, float_format="%.3f")
    verdict_map(both, f"The two outputs together, {label(tag)}", folder / "final_verdict_map.png")

    metres = load_values("measured_values")["pressure_distance"]
    share = 100 * one.pressured_passes.sum() / one.passes.sum()
    lines = [
        f"FINAL VERDICT, {label(tag).upper()}", "=" * 78,
        "Is a team's passing good or bad? Two outputs help to decide.",
        "  Output 1 decides GOOD or BAD. It is the score that goes together with results.",
        "  Output 2 is a warning: does the team depend on one player? It does not change the verdict.", "",
        "Each output is a score, actual / expected. 1.00 = like the other teams of the tournament,",
        "above is better, below is worse. Scores go up and down from match to match by luck, so:", "",
        "  GOOD / BAD                    luck alone would give such a score less than 1 time in 100",
        "  PROBABLY GOOD / PROBABLY BAD  less than 5 times in 100",
        "  AVERAGE                       luck alone could easily give such a score", "",
        "OUTPUT 1. PASSING UNDER PRESSURE = completed passes / expected completions",
        "  Expected: what the other teams would complete with the same passes under the same pressure.", "",
        "  All passes, each judged at its own level of pressure (this is the verdict, because luck moves it less):",
        *listing(one), "",
        f"  Only the passes made under pressure (an opponent within {metres:.1f} m, {share:.0f}% of all passes):",
        *listing(one, "pressured_"), "",
        "OUTPUT 2. NETWORK RESILIENCE = network left without the key player / network expected to be left",
        "  Expected: what the other teams would keep with the same number of passes per player.",
        *listing(two), "",
        "FINAL VERDICT", "=" * 78,
        text_table(shown[["team", "output_1", "output_2", "final_verdict", "warning"]]), "",
        "Not every verdict is equally safe: see how_safe_are_the_verdicts.txt (phase 11 makes it)."]
    return "\n".join(lines)


def background() -> str:
    """The supporting facts, read from the files of phases 3, 4 and 8."""
    def read(folder, name, index):
        return pd.read_csv(C.OUT_DIR / folder / name).set_index(index)

    values = pd.read_csv(C.OUT_DIR / "03_measured_values" / "measured_values.csv")
    brier = read("04_pass_model", "model_comparison.csv", "model").pivot(columns="tournament", values="brier")[label(C.MAIN_TAG)]
    a, b = read("08_supporting", "A_pressure_effect.csv", "tournament"), read("08_supporting", "B_choice_under_pressure.csv", "tournament")
    c = read("08_supporting", "C_scores_and_results_per_match.csv", ["score", "compared_with"])
    t = read("08_supporting", "C_which_score_follows_results.csv", "score")
    d = read("08_supporting", "D_same_teams_in_other_tournaments.csv", "score").average
    main = label(C.MAIN_TAG)
    known = read("02_eda", "how_the_receiver_is_found.csv", "tournament")
    known = 100 * known.failed_receiver_recorded / (known.failed_receiver_recorded + known.failed_line_of_the_kick)
    lines = ["", "", "WHAT STANDS BEHIND THIS", "=" * 78,
             "Passes under pressure succeed less often. Completed per 100 equally difficult passes, under pressure",
             "minus free:"]
    lines += [f"  {n}: {r.difference_points:+.1f} (95% range {r.low_95:+.1f} to {r.high_95:+.1f})" for n, r in a.iterrows()]
    lines += [f"Under pressure players also choose safer passes: {b.forward_pressured_pct[main]:.0f}% go forward, "
              f"against {b.forward_free_pct[main]:.0f}% when free ({main}).", "",
              f"Why output 1 decides ({int(t.teams.iloc[0])} teams of the two unseen tournaments, correlation with expected goals for minus against):",
              *(f"  {n:<20} {t.correlation_xg_difference[n]:+.2f}" for n in ("output 1", "output 2", "both, equal weight")),
              f"  In {c.better_score_had_more_pct[('output 1', 'goals')]:.0f}% of matches with a winner, the team with the better output 1 scored more goals.",
              f"Same teams in another tournament: output 1 repeats (average correlation {d['output 1']:.2f}), output 2 hardly does ({d['output 2']:.2f}).", "",
              f"VALUES MEASURED FROM {label(C.FIT_TAG).upper()}, NONE TYPED IN"]
    lines += [f"  {r.value:<32} {r.measured:5.2f} {r.unit:<4} (95% range {r.low_95:.2f} to {r.high_95:.2f})" for r in values.itertuples()]
    lines += [f"Error of the pass model on {main} (Brier score, lower is better):",
              *(f"  {n:<32} {brier[n]:.4f}" for n in ("average completion rate", "positions, textbook values", "positions, measured values",
                                                      "+ pressure (the model we use)", "machine learning, everything")), "",
              "LIMITS",
              "  Photos show only the players in the camera view, and give no speeds.",
              f"  The intended receiver is recorded for only {known.min():.0f} to {known.max():.0f}% of the failed passes ({known[main]:.0f}% in {main}). For the others",
              "  he is the team-mate closest to the line of the kick.",
              "  A verdict is about one tournament. Teams play only 3 to 7 matches and meet different opponents.",
              "  With 24 teams, one PROBABLY verdict per output can still be luck.",
              "  Output 2 hardly repeats from one tournament to the next, so it describes this tournament only.",
              "  Shuffled networks ignore positions on the pitch."]
    return "\n".join(lines)


def main():
    text = final(C.MAIN_TAG, C.FINAL_DIR) + background()
    (C.FINAL_DIR / "final_verdict.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    for tag in C.TEST_TAGS:
        if tag != C.MAIN_TAG:
            folder = C.FINAL_DIR / label(tag).lower().replace(" ", "_")
            extra = final(tag, folder)
            (folder / "final_verdict.txt").write_text(extra + "\n", encoding="utf-8")
    print(f"\nSaved in {C.FINAL_DIR.relative_to(C.ROOT)}/")


if __name__ == "__main__":
    main()
