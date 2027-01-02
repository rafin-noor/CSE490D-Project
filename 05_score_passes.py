"""
PHASE 5 - Give every pass its expected completion and its value.

  expected    chance that the OTHER teams of the same tournament complete this pass
  if_free     the same chance if the passer had the space of a typical free pass
  choice      value of the chosen pass = if_free * xT at the receiver - xT at the start

A team is never compared with itself: for each team the last step of the model is fitted on
the passes of all other teams. Speed, reaction times, spread and pressure distance stay as
measured on Euro 2020. xT (expected threat) says how much having the ball in a zone is worth;
its grid is fitted on Euro 2020 too.

Results: outputs/05_scored_passes/
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from src import model as M
from src import xt
from src.utils import (BLUE, INK, ORANGE, SEQUENTIAL, Logger, correlation_outputs, draw_pitch, label, load_table,
                       load_values, phase_dir, save_table, savefig)

OUT = phase_dir("05_scored_passes")


def xt_figure(grid: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    im = ax.imshow(100 * grid, extent=[0, C.PITCH_LENGTH, 0, C.PITCH_WIDTH], origin="lower", cmap=SEQUENTIAL,
                   vmin=0, aspect="auto")
    draw_pitch(ax)
    for iy in range(C.XT_BINS_Y):
        for ix in range(C.XT_BINS_X):
            v = 100 * grid[iy, ix]
            ax.text((ix + 0.5) * C.PITCH_LENGTH / C.XT_BINS_X, (iy + 0.5) * C.PITCH_WIDTH / C.XT_BINS_Y, f"{v:.1f}",
                    ha="center", va="center", fontsize=7, color="white" if v > 0.55 * 100 * grid.max() else INK)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="goals per 100 possessions from here")
    ax.set_title(f"Expected threat: what the ball is worth in each zone ({label(C.FIT_TAG)}, attack to the right)")
    savefig(fig, OUT / "xt_grid.png")


def score(tag: str, grid: np.ndarray, v: dict) -> pd.DataFrame:
    p = load_table(f"passes_{tag}")
    p = p[p.kept].reset_index(drop=True).drop(columns=["mates_moved", "rivals_moved"])
    p["p_positions"] = M.positions(M.situation(p, v["ball_time"]), v)
    p["pressured"] = M.pressured(p, v["pressure_distance"]).astype(int)
    p["space"] = M.space(p)

    X = M.inputs(p, p.p_positions, p.space)
    free = M.inputs(p, p.p_positions, np.full(len(p), p.space[p.pressured == 0].median()))
    standards = M.fit_on_other_teams(X, p.completed.to_numpy(float), p.team, p.match_id)
    p["expected"], p["if_free"] = M.expect(X, p.team, standards), M.expect(free, p.team, standards)

    p["xt_start"], p["xt_end"] = xt.value(grid, p.x, p.y), xt.value(grid, p.receiver_x, p.receiver_y)
    p["choice"] = p.if_free * p.xt_end - p.xt_start
    save_table(p.drop(columns=["mates", "rivals"]), f"scored_{tag}")
    pd.to_pickle(standards, C.PROC_DIR / f"standards_{tag}.pkl")
    return p


def main():
    log = Logger(OUT / "scoring_log.txt", "PHASE 5 - SCORE EVERY PASS")
    v = load_values("measured_values")
    grid, steps = xt.fit_xt(load_table(f"events_{C.FIT_TAG}"))
    pd.DataFrame(grid).to_csv(OUT / "xt_grid.csv", index=False, header=False, float_format="%.5f")
    xt_figure(grid)
    log(f"\nxT grid fitted on {label(C.FIT_TAG)} (settled after {steps} rounds). "
        f"Best zone: {100 * grid.max():.0f} goals per 100 possessions.")

    rows = []
    for tag in C.TOURNAMENTS:
        p = score(tag, grid, v)
        rows.append({"tournament": label(tag), "passes": len(p), "pressured_pct": 100 * p.pressured.mean(),
                     "completed_pct": 100 * p.completed.mean(), "expected_pct": 100 * p.expected.mean(),
                     "completed_when_pressured_pct": 100 * p.completed[p.pressured == 1].mean(),
                     "completed_when_free_pct": 100 * p.completed[p.pressured == 0].mean()})
        if tag == C.MAIN_TAG:
            main_passes = p
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "summary.csv", index=False, float_format="%.1f")
    log("\n" + t.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    p = main_passes
    keep = ["match_id", "minute", "team", "player", "recipient", "x", "y", "end_x", "end_y", "receiver_x", "receiver_y",
            "receiver_from", "to_receiver", "height", "space", "pressured", "completed", "p_positions", "expected", "choice"]
    p[keep].to_csv(OUT / f"scored_passes_{C.MAIN_TAG}.csv", index=False, float_format="%.3f")
    p[p.completed == 1].nsmallest(20, "expected")[keep].to_csv(OUT / "hardest_completed_passes.csv", index=False, float_format="%.3f")
    p[p.completed == 0].nlargest(20, "expected")[keep].to_csv(OUT / "easiest_failed_passes.csv", index=False, float_format="%.3f")

    fig, ax = plt.subplots(figsize=(7.5, 4))
    bins = np.linspace(0, 100, 26)
    for done, color, name in ((1, BLUE, "completed"), (0, ORANGE, "failed")):
        q = 100 * p.expected[p.completed == done]
        ax.hist(q, bins=bins, weights=np.full(len(q), 100 / len(q)), histtype="step", lw=2, color=color, label=f"{name} passes")
    ax.grid(axis="y")
    ax.set_xlabel("expected completion (%)")
    ax.set_ylabel("% of these passes")
    ax.set_title(f"Expected completion of completed and failed passes, {label(C.MAIN_TAG)}")
    ax.legend(loc="upper left")
    savefig(fig, OUT / "expected_by_result.png")
    correlation_outputs(p[["completed", "expected", "p_positions", "pressured", "space", "to_receiver",
                           "xt_start", "xt_end", "choice"]],
                        f"Scored passes, {label(C.MAIN_TAG)}", OUT, "scored_passes")
    log.close()


if __name__ == "__main__":
    main()
