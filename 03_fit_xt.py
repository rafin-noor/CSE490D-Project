"""
PHASE 3 - Fit the expected-threat (xT) grid on Euro 2020 (Section 4.3; Lectures 7-8).

Method: Karun Singh's position-based xT, as in the class notebook
"ExpectedThreat-PositionBased": a 16 x 12 grid, move / shot / goal probabilities,
a zone-to-zone transition matrix, and iteration until the values stop changing.
The grid is then FIXED and applied to Euro 2024 in phase 5.

Outputs: outputs/03_xt/  (xt_grid.csv, component grids, convergence, pitch maps)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from src.models import fit_xt
from src.utils import Logger, PALETTE, load_pickle, phase_dir, pitch_heatmap, savefig

OUT = phase_dir("03_xt")


def main():
    log = Logger(OUT / "xt_log.txt")
    log.section(f"PHASE 3 - FIT xT GRID ON {C.FIT_TAG.upper()} (fitting data only)")
    events = load_pickle(f"events_{C.FIT_TAG}")
    xt, parts, history = fit_xt(events)

    np.savetxt(OUT / "xt_grid.csv", xt, delimiter=",", fmt="%.6f",
               header="rows = 12 y-bins (0 at bottom), columns = 16 x-bins (attacking left to right)")
    np.save(C.PROC_DIR / "xt_grid.npy", xt)
    history.to_csv(OUT / "xt_convergence.csv", index=False)
    for name, arr in parts.items():
        np.savetxt(OUT / f"component_{name}.csv", arr, delimiter=",", fmt="%.6f")

    log(f"Moves (passes + carries): {int(parts['move_count'].sum()):,}")
    log(f"Shots (non-penalty): {int(parts['shot_count'].sum()):,}; goals: {int(parts['goal_count'].sum())}")
    log(f"Converged after {len(history)} iterations (last max change {history.max_change.iloc[-1]:.2e})")
    log(f"xT range: {xt.min():.4f} to {xt.max():.4f}; mean {xt.mean():.4f}")
    top = np.dstack(np.unravel_index(np.argsort(xt.ravel())[::-1][:5], xt.shape))[0]
    for iy, ix in top:
        log(f"  high-threat zone x-bin {ix}, y-bin {iy}: xT = {xt[iy, ix]:.4f}")

    # ---------------------------------------------------------------- plots
    pitch_heatmap(parts["move_count"], "Euro 2020: moving actions per zone", OUT / "pitch_move_count.png",
                  cmap="Blues", fmt="{:.0f}", cbar_label="Passes + carries")
    pitch_heatmap(parts["shot_count"], "Euro 2020: shots per zone", OUT / "pitch_shot_count.png",
                  cmap="Greens", fmt="{:.0f}", cbar_label="Shots")
    pitch_heatmap(parts["p_shot"], "P(shot | zone)", OUT / "pitch_p_shot.png", cmap="Greens",
                  cbar_label="Probability")
    pitch_heatmap(parts["p_goal"], "P(goal | shot from zone)", OUT / "pitch_p_goal.png", cmap="Reds",
                  cbar_label="Probability")
    pitch_heatmap(xt, "Expected threat (xT) fitted on Euro 2020", OUT / "pitch_xt_grid.png",
                  cmap="Oranges", fmt="{:.3f}", cbar_label="xT")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(history.iteration, history.max_change, marker="o", color=PALETTE["blue"])
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Largest change in any zone (log)")
    ax.set_title("xT convergence")
    savefig(fig, OUT / "xt_convergence.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot((np.arange(C.XT_BINS_X) + 0.5) * C.PITCH_LENGTH / C.XT_BINS_X, xt.max(0), marker="o",
            color=PALETTE["amber"], label="max over width")
    ax.plot((np.arange(C.XT_BINS_X) + 0.5) * C.PITCH_LENGTH / C.XT_BINS_X, xt.mean(0), marker="s",
            color=PALETTE["blue"], label="mean over width")
    ax.set_xlabel("Distance from own goal line (m)")
    ax.set_ylabel("xT")
    ax.set_title("xT rises towards the opponent's goal")
    ax.legend()
    savefig(fig, OUT / "xt_by_pitch_length.png")
    log.close()


if __name__ == "__main__":
    main()
