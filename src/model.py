"""The pass model: how likely is each pass to be completed?

Every pass is judged by what the passer faced at the moment of the kick: the team-mate the pass
was meant for, the opponents around that team-mate, the type of pass and the nearest opponent.
Nothing depends on how the pass ended, so a bad pass is not excused by the place where it was lost.

Step 1, positions. A player needs  reaction time + distance / running speed  to reach the
ball. Arrival times are uncertain, so the chance that he is there when the ball arrives is an
S-curve (Spearman et al., 2017):

    chance = 1 / (1 + exp(-pi * (travel time - needed time) / (sqrt(3) * spread)))

    p_positions = (sum of chances, passing team) / (sum of chances, both teams)

Step 2, pass type and pressure. High passes, passes to a team-mate close to the opponents' goal
and passes with an opponent close to the passer fail more often than positions explain. A
logistic regression learns by how much. Pressure goes in as the distance from the nearest
opponent to the passer, in metres. The regression is fitted separately for ground, low and high
passes, because positions and pressure do not matter equally for a ball on the ground and a ball
in the air.

No number in either step is typed in: step 1 is measured on Euro 2020, step 2 is fitted.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit

import config as C


# ------------------------------------------------------------------ running speed
def top_speed(runs: pd.DataFrame, percentile=C.TOP_SPEED_PERCENTILE, min_run=C.MIN_RUN_METRES) -> float:
    """Speed = distance / time of each run with the ball; the top speed is a high percentile.
    The maximum itself is useless: one wrong time stamp gives hundreds of metres per second."""
    return float(np.percentile(runs.speed[runs.distance >= min_run], percentile))


# ------------------------------------------------------------------ the ball
def fit_ball_time(passes: pd.DataFrame) -> dict:
    """How long does a ball need for a distance?  seconds = a * metres ** b , one pair (a, b) for
    each pass height, fitted on completed passes."""
    law = {}
    for height, q in passes[passes.completed == 1].groupby("height"):
        b, log_a = np.polyfit(np.log(q.length), np.log(q.travel_time), 1)
        law[height] = [float(np.exp(log_a)), float(b)]
    return law


def ball_time(law: dict, height, metres) -> np.ndarray:
    a = pd.Series(height).map({h: v[0] for h, v in law.items()}).to_numpy(float)
    b = pd.Series(height).map({h: v[1] for h, v in law.items()}).to_numpy(float)
    return a * np.maximum(np.asarray(metres, float), 0.1) ** b


# ------------------------------------------------------------------ step 1: positions
def distances(players, x, y) -> np.ndarray:
    """One row per pass: how far is each visible player from the place (x, y)?"""
    out = np.full((len(players), max(len(p) for p in players)), np.inf)
    for i, (p, px, py) in enumerate(zip(players, x, y)):
        if len(p):
            out[i, :len(p)] = np.hypot(p[:, 0] - px, p[:, 1] - py)
    return out


def geometry(passes: pd.DataFrame) -> dict:
    """For MEASURING: the place where the ball really arrived, and the time it really took."""
    return {"time": passes.travel_time.to_numpy(float),
            "own": distances(list(passes.mates), passes.end_x, passes.end_y),
            "opp": distances(list(passes.rivals), passes.end_x, passes.end_y)}


def situation(passes: pd.DataFrame, law: dict) -> dict:
    """For JUDGING: the place of the team-mate the pass was meant for, at the moment of the kick,
    and the time a ball usually needs to get there."""
    return {"time": ball_time(law, passes.height, passes.to_receiver),
            "own": distances(list(passes.mates), passes.receiver_x, passes.receiver_y),
            "opp": distances(list(passes.rivals), passes.receiver_x, passes.receiver_y)}


def spare_time(geo: dict, side: str, speed: float) -> np.ndarray:
    """Ball travel time minus running time of the nearest player of one team (reaction not counted)."""
    return geo["time"] - geo[side].min(axis=1) / speed


def p_positions(geo: dict, speed: float, react_own: float, react_opp: float, spread: float) -> np.ndarray:
    """Step 1. Worked out with logarithms so that very small chances do not become zero."""
    steep = np.pi / (np.sqrt(3) * spread)

    def log_sum_of_chances(distance, react):
        log_chance = log_expit(steep * (geo["time"][:, None] - react - distance / speed))
        top = log_chance.max(axis=1)
        with np.errstate(invalid="ignore"):
            return top + np.log(np.exp(log_chance - top[:, None]).sum(axis=1))

    own = log_sum_of_chances(geo["own"], react_own)
    opp = log_sum_of_chances(geo["opp"], react_opp)
    return expit(np.where(np.isfinite(opp), own - opp, 50.0))      # no opponent in view: almost certain


def positions(geo: dict, v: dict) -> np.ndarray:
    return p_positions(geo, v["speed"], v["react_own"], v["react_opp"], v["spread"])


def log_loss(p, completed, weight=None) -> float:
    """Average surprise per pass (lower is better). Fitting means making this as small as possible."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.average(-np.where(completed == 1, np.log(p), np.log1p(-p)), weights=weight))


def brier(p, completed) -> float:
    """Average squared error between the chance and what happened (lower is better)."""
    return float(np.mean((np.asarray(p) - np.asarray(completed)) ** 2))


def fit_reaction(geo: dict, completed, speed: float, weight=None, start=None, tol=1e-5) -> dict:
    """Find the two reaction times and the spread that best explain who got the ball."""
    def loss(react_own, react_opp, spread):
        return log_loss(p_positions(geo, speed, react_own, react_opp, spread), completed, weight)

    if start is None:        # first try many combinations; the values to try come from the ball's travel times
        times = np.quantile(geo["time"], [0.05, 0.25, 0.5, 0.75, 0.95])
        spreads = np.std(geo["time"]) * np.array([0.25, 0.5, 1.0])
        start = min(product(times, times, spreads), key=lambda v: loss(*v))
    res = minimize(lambda v: loss(v[0], v[1], np.exp(v[2])), [start[0], start[1], np.log(start[2])],
                   method="Nelder-Mead", options={"xatol": tol, "fatol": tol * 1e-3, "maxiter": 2000})
    return {"react_own": float(res.x[0]), "react_opp": float(res.x[1]),
            "spread": float(np.exp(res.x[2])), "log_loss": float(res.fun)}


# ------------------------------------------------------------------ step 2: pass type and pressure
HEIGHTS = ["Ground Pass", "Low Pass", "High Pass"]
PARTS = ["constant", "positions", "closeness to the goal", "each metre of space for the passer"]


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def closeness(x, y) -> np.ndarray:
    """How close is a place to the opponents' goal? log(35 / metres to the middle of the goal), and 0 from 35 m
    (the depth of the final third) onwards. Close to the goal every metre counts more: 35 m is 0, 17.5 m is 0.7,
    8.75 m is 1.4."""
    metres = np.hypot(C.PITCH_LENGTH - np.asarray(x, float), C.PITCH_WIDTH / 2 - np.asarray(y, float))
    return np.log(np.maximum(C.PITCH_LENGTH / 3 / np.maximum(metres, 1), 1))


def space(passes: pd.DataFrame) -> np.ndarray:
    """Pressure on the passer as a number: metres to the nearest opponent (nobody in view: the largest distance seen)."""
    return passes.rival_distance.fillna(passes.rival_distance.max()).to_numpy(float)


def pressured(passes: pd.DataFrame, distance: float) -> np.ndarray:
    """Pressure as yes or no: 1 if the nearest opponent is within the measured pressure distance of the passer."""
    return (passes.rival_distance.fillna(np.inf).to_numpy(float) <= distance).astype(float)


def inputs(passes: pd.DataFrame, p1: np.ndarray, pressure=None) -> np.ndarray:
    """The columns of step 2: for each pass height the PARTS, zero for passes of another height.
    pressure: normally space(passes), or None to leave it out."""
    parts = [np.ones(len(passes)), logit(p1), closeness(passes.receiver_x, passes.receiver_y)]
    parts = np.column_stack(parts if pressure is None else [*parts, pressure]).astype(float)
    return np.column_stack([parts * passes.height.eq(h).to_numpy(float)[:, None] for h in HEIGHTS])


def fit_logistic(X: np.ndarray, y: np.ndarray, start=None) -> np.ndarray:
    """Logistic regression by Newton's method (X already has its constant)."""
    beta = np.zeros(X.shape[1]) if start is None else start
    for _ in range(50):
        p = expit(X @ beta)
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p))
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            break
    return beta


def uncertainty(X: np.ndarray, y: np.ndarray, beta: np.ndarray, groups) -> np.ndarray:
    """Covariance of the coefficients, allowing for passes of one group being alike."""
    p = expit(X @ beta)
    bread = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)
    _, where = np.unique(groups, return_inverse=True)
    total = np.zeros((where.max() + 1, X.shape[1]))
    np.add.at(total, where, X * (y - p)[:, None])
    return bread @ (total.T @ total) @ bread


def fit_on_other_teams(X: np.ndarray, y: np.ndarray, team, match) -> dict:
    """The standard for the verdicts: for every team, step 2 fitted on the passes of all OTHER teams."""
    team, match = np.asarray(team), np.asarray(match).astype(str)
    out = {}
    for name in np.unique(team):
        others = team != name
        beta = fit_logistic(X[others], y[others])
        out[name] = {"beta": beta, "cov": uncertainty(X[others], y[others], beta, np.char.add(match[others], team[others].astype(str)))}
    return out


def expect(X: np.ndarray, team, standards: dict) -> np.ndarray:
    """Chance of every pass if one of the other teams had played it."""
    team, out = np.asarray(team), np.empty(len(X))
    for name, s in standards.items():
        mine = team == name
        out[mine] = expit(X[mine] @ s["beta"])
    return out


def resampled_matches(match_ids, n: int = C.N_RESAMPLES, seed: int = C.SEED) -> pd.DataFrame:
    """Draw whole matches with replacement, n times. One row per resample, one column per match:
    how often that match was drawn. Refitting on each row shows how certain the values are."""
    ids = np.unique(np.asarray(match_ids))
    rng = np.random.default_rng(seed)
    return pd.DataFrame([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
                         for _ in range(n)], columns=ids)
