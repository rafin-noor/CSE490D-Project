"""Expected threat, xT (Karun Singh, 2018): how much is having the ball in each zone worth?

    xT = P(shoot) * P(goal | shoot) + P(move) * sum over zones of P(move there) * xT(there)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C


def cell(x, y):
    """Column and row of the grid for positions in metres."""
    ix = np.clip((np.asarray(x, float) / C.PITCH_LENGTH * C.XT_BINS_X).astype(int), 0, C.XT_BINS_X - 1)
    iy = np.clip((np.asarray(y, float) / C.PITCH_WIDTH * C.XT_BINS_Y).astype(int), 0, C.XT_BINS_Y - 1)
    return ix, iy


def fit_xt(events: pd.DataFrame):
    """Fit the grid. Goals are rare, so every action is also counted mirrored left to right."""
    moves = events[events.type.isin(["Pass", "Carry"])].dropna(subset=["x", "y", "end_x", "end_y"])
    shots = events[(events.type == "Shot") & (events.shot_type != "Penalty")]
    mirror = lambda d, cols: pd.concat([d, d.assign(**{c: C.PITCH_WIDTH - d[c] for c in cols})])
    moves, shots = mirror(moves, ["y", "end_y"]), mirror(shots, ["y"])
    n = C.XT_BINS_X * C.XT_BINS_Y

    def flat(x, y):
        ix, iy = cell(x, y)
        return iy * C.XT_BINS_X + ix

    start, shot = flat(moves.x, moves.y), flat(shots.x, shots.y)
    n_move = np.bincount(start, minlength=n).astype(float)
    n_shot = np.bincount(shot, minlength=n).astype(float)
    n_goal = np.bincount(shot[shots.outcome.eq("Goal").to_numpy()], minlength=n).astype(float)
    total = np.maximum(n_move + n_shot, 1)
    score = n_goal / total                                    # shoot and score
    ok = (moves.type.eq("Carry") | moves.outcome.isna()).to_numpy()
    move_to = np.zeros((n, n))                                # successful moves between zones
    np.add.at(move_to, (start[ok], flat(moves.end_x, moves.end_y)[ok]), 1)
    move_to /= total[:, None]
    xt, steps = np.zeros(n), 0
    while True:                                               # repeat until nothing changes any more
        new, steps = score + move_to @ xt, steps + 1
        if np.abs(new - xt).max() < 1e-9 or steps > 1000:
            break
        xt = new
    return new.reshape(C.XT_BINS_Y, C.XT_BINS_X), steps


def value(grid: np.ndarray, x, y) -> np.ndarray:
    ix, iy = cell(x, y)
    return grid[iy, ix]
