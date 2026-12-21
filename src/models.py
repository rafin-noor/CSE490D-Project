"""Expected threat (Karun Singh, Lectures 7-8) and the pass-probability / pitch-control
model of Spearman et al. (2017) used in Lectures 9-11."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from src.utils import xt_cell

# =====================================================================
# Expected threat (xT) on a 16 x 12 grid
# =====================================================================


def fit_xt(events: pd.DataFrame):
    """Fit xT exactly as in the class notebook / Karun Singh's blog.

    moves  = passes and carries (successful + unsuccessful)
    P(shot | zone)  = shots / (moves + shots)
    P(move | zone)  = moves / (moves + shots)
    P(goal | shot)  = goals / shots
    T[z -> z']      = successful moves from z ending in z' / all moves from z
    xT = P(shot)·P(goal|shot) + P(move)·Σ T·xT      (iterated to convergence)
    """
    ev = events[events.period.between(1, 4)]
    moves = ev[ev.type.isin(["Pass", "Carry"])].dropna(subset=["x", "y", "end_x", "end_y"])
    shots = ev[(ev.type == "Shot") & (ev.shot_type != "Penalty")].dropna(subset=["x", "y"])
    goals = shots[shots.shot_outcome == "Goal"]

    ny, nx = C.XT_BINS_Y, C.XT_BINS_X
    nz = nx * ny

    def counts(df):
        ix, iy = xt_cell(df.x, df.y)
        a = np.zeros((ny, nx))
        np.add.at(a, (iy, ix), 1)
        return a

    move_c, shot_c, goal_c = counts(moves), counts(shots), counts(goals)
    with np.errstate(divide="ignore", invalid="ignore"):
        tot = move_c + shot_c
        p_shot = np.where(tot > 0, shot_c / tot, 0.0)
        p_move = np.where(tot > 0, move_c / tot, 0.0)
        p_goal = np.where(shot_c > 0, goal_c / shot_c, 0.0)

    success = moves.type.eq("Carry") | moves.pass_outcome.isna()
    sx, sy = xt_cell(moves.x, moves.y)
    ex, ey = xt_cell(moves.end_x, moves.end_y)
    start_z = (sy * nx + sx)
    end_z = (ey * nx + ex)
    trans = np.zeros((nz, nz))
    np.add.at(trans, (start_z[success.values], end_z[success.values]), 1)
    starts = np.bincount(start_z, minlength=nz).astype(float)
    trans = np.divide(trans, starts[:, None], out=np.zeros_like(trans), where=starts[:, None] > 0)

    xt = np.zeros(nz)
    history = []
    for it in range(C.XT_MAX_ITER):
        new = (p_shot * p_goal).ravel() + p_move.ravel() * (trans @ xt)
        delta = np.abs(new - xt).max()
        xt = new
        history.append({"iteration": it + 1, "max_change": delta, "max_xT": xt.max(),
                        "mean_xT": xt.mean()})
        if delta < C.XT_TOL:
            break
    parts = {"move_count": move_c, "shot_count": shot_c, "goal_count": goal_c,
             "p_shot": p_shot, "p_move": p_move, "p_goal": p_goal}
    return xt.reshape(ny, nx), parts, pd.DataFrame(history)


def xt_value(grid: np.ndarray, x, y) -> np.ndarray:
    ix, iy = xt_cell(np.asarray(x, float), np.asarray(y, float))
    return grid[iy, ix]


# =====================================================================
# Pass probability / pitch control  (Spearman et al. 2017; Lecture 10)
# =====================================================================

def _pad(list_of_arrays, target_xy) -> np.ndarray:
    """Distances from each pass target to each player, padded with NaN -> (n, k)."""
    k = max((len(a) for a in list_of_arrays), default=0)
    out = np.full((len(list_of_arrays), max(k, 1)), np.nan, dtype=np.float32)
    for i, (pl, tgt) in enumerate(zip(list_of_arrays, target_xy)):
        if len(pl):
            out[i, :len(pl)] = np.hypot(pl[:, 0] - tgt[0], pl[:, 1] - tgt[1])
    return out


def geometry(passes: pd.DataFrame, target: str = "end", fraction: float = 1.0) -> dict:
    """Arrival-time inputs for the control model.

    target = "end"   -> ball travels to the pass end location (passer excluded)
    target = "start" -> ball already at the passer's feet, T = 0 (passer included)
    fraction         -> point part-way along the pass (path sensitivity)
    """
    start = passes[["x", "y"]].to_numpy(float)
    end = passes[["end_x", "end_y"]].to_numpy(float)
    tm = list(passes["tm_xy"])
    op = list(passes["op_xy"])
    if target == "start":
        tgt = start
        T = np.zeros(len(passes), dtype=np.float32)
        tm = [np.vstack([s[None, :], a]) if len(a) else s[None, :] for s, a in zip(start, tm)]
    else:
        tgt = start + fraction * (end - start)
        T = (passes["T_ball"].to_numpy(float) * fraction).astype(np.float32)
    return {"T": T, "d_att": _pad(tm, tgt), "d_def": _pad(op, tgt)}


def control_probability(geo: dict, sigma: float, lam: float,
                        dt: float = C.INTEGRATION_DT, horizon: float = C.INTEGRATION_HORIZON):
    """Probability that the passing team gains control at the target.

    Lecture 10, Equation 5:  dP_j/dt = (1 - Σ_k P_k) · P_int,j(t) · λ,   t ≥ T
    with P_int,j(t) = 1 / (1 + exp(-(t - t_j)/s)),  s = √3·σ/π,
    t_j = reaction time + distance / max speed (Lecture 9).
    Summing over a team gives dP_team/dt = (1 - P_att - P_def)·λ·Σ_team P_int,j,
    integrated with an exponential step so probabilities never overshoot.
    Returns p = P_att / (P_att + P_def).
    """
    s = np.float32(np.sqrt(3) * sigma / np.pi)
    T = geo["T"].astype(np.float32)
    t_att = (C.REACTION_TIME + geo["d_att"] / C.MAX_SPEED).astype(np.float32)
    t_def = (C.REACTION_TIME + geo["d_def"] / C.MAX_SPEED).astype(np.float32)
    t_att = np.where(np.isnan(t_att), np.float32(1e6), t_att)
    t_def = np.where(np.isnan(t_def), np.float32(1e6), t_def)

    n = len(T)
    A = np.zeros(n, np.float32)
    D = np.zeros(n, np.float32)
    rem = np.ones(n, np.float32)
    active = np.arange(n)
    steps = int(round(horizon / dt))
    for k in range(steps + 1):
        if len(active) == 0:
            break
        t = (T[active] + k * dt)[:, None]
        za = np.clip((t - t_att[active]) / s, -40, 40)
        zd = np.clip((t - t_def[active]) / s, -40, 40)
        Sa = (1.0 / (1.0 + np.exp(-za))).sum(1)
        Sd = (1.0 / (1.0 + np.exp(-zd))).sum(1)
        tot = Sa + Sd
        dec = rem[active] * (1.0 - np.exp(-lam * tot * dt))
        frac_a = np.divide(Sa, tot, out=np.zeros_like(Sa), where=tot > 0)
        A[active] += dec * frac_a
        D[active] += dec * (1.0 - frac_a) * (tot > 0)
        rem[active] -= dec
        active = active[rem[active] > 1e-4]
    total = A + D
    p = np.divide(A, total, out=np.zeros_like(A), where=total > 0)
    return p.astype(float)


def nll(p: np.ndarray, k: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.sum(k * np.log(p) + (1 - k) * np.log(1 - p)))


def calibration(p: np.ndarray, k: np.ndarray, bins: int = C.CALIBRATION_BINS):
    """Binned calibration table + summary metrics (no ROC/AUC, as the proposal requires)."""
    p = np.asarray(p, float)
    k = np.asarray(k, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                     "mean_predicted": p[m].mean() if m.any() else np.nan,
                     "observed_rate": k[m].mean() if m.any() else np.nan})
    table = pd.DataFrame(rows)
    summary = {
        "n_passes": len(p),
        "mean_predicted_p": p.mean(),
        "actual_completion_rate": k.mean(),
        "calibration_gap_points": 100 * (k.mean() - p.mean()),
        "brier_score": np.mean((p - k) ** 2),
        "accuracy_at_0.5": np.mean((p >= 0.5) == (k == 1)),
        "log_loss_per_pass": nll(p, k) / len(p),
        "mean_p_completed": p[k == 1].mean() if (k == 1).any() else np.nan,
        "mean_p_incomplete": p[k == 0].mean() if (k == 0).any() else np.nan,
        "expected_calibration_error": np.nansum(
            table.n * (table.mean_predicted - table.observed_rate).abs()) / len(p),
    }
    return table, summary


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_recalibration(p_raw: np.ndarray, k: np.ndarray) -> dict:
    """Logistic recalibration p* = 1 / (1 + exp(-(a + b·logit(p))))  fitted by maximum
    likelihood on the FITTING tournament only. It removes the systematic gap between
    mean predicted p and the actual completion rate while keeping the ranking of passes."""
    import statsmodels.api as sm
    X = sm.add_constant(_logit(p_raw))
    res = sm.Logit(np.asarray(k, float), X).fit(disp=0)
    a, b = res.params
    return {"a": float(a), "b": float(b), "a_se": float(res.bse[0]), "b_se": float(res.bse[1])}


def apply_recalibration(p_raw: np.ndarray, cal: dict | None) -> np.ndarray:
    if not cal:
        return np.asarray(p_raw, float)
    return 1.0 / (1.0 + np.exp(-(cal["a"] + cal["b"] * _logit(p_raw))))


def worked_example(sigma=C.SPEARMAN_SIGMA, lam=C.SPEARMAN_LAMBDA) -> float:
    """Proposal Figure 2: ball 20 m at 15 m/s, teammate 6 m and opponent 8 m from target."""
    geo = {"T": np.array([20 / 15], np.float32), "d_att": np.array([[6.0]], np.float32),
           "d_def": np.array([[8.0]], np.float32)}
    return float(control_probability(geo, sigma, lam, dt=0.001)[0])
