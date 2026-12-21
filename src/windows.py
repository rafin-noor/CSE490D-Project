"""10-minute team windows, match state, window metrics and bootstrap intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

HALF_START = {1: 0, 2: 45 * 60}


def assign_window(period, t_sec, offset_min: int = 0) -> np.ndarray:
    """Window index 0-9 for regulation time (0-4 first half, 5-9 second half).

    offset_min = 0 : [0,10), [10,20), [20,30), [30,40), [40, end of half incl. stoppage]
    offset_min = 5 : [5,15), [15,25), [25,35), [35, end of half]   (first 5 minutes dropped)
    """
    period = np.asarray(period)
    t = np.asarray(t_sec, float)
    base = np.where(period == 1, 0, 45 * 60)
    rel = t - base - offset_min * 60
    k = np.floor(rel / (C.WINDOW_MINUTES * 60))
    last = 4 if offset_min == 0 else 3
    k = np.minimum(k, last)
    per_half = last + 1
    w = np.where(period == 1, k, k + per_half)
    valid = np.isin(period, [1, 2]) & (rel >= 0)
    return np.where(valid, w, np.nan)


def window_bounds(w: int, period_end: dict, offset_min: int = 0):
    """(period, start_sec, end_sec) of window w."""
    per_half = 5 if offset_min == 0 else 4
    period = 1 if w < per_half else 2
    k = w if period == 1 else w - per_half
    start = HALF_START[period] + offset_min * 60 + k * C.WINDOW_MINUTES * 60
    end = start + C.WINDOW_MINUTES * 60 if k < per_half - 1 else period_end[period]
    return period, start, max(end, start + 1)


def match_state_shares(goals_match: pd.DataFrame, team_id, period, start, end):
    """Share of [start, end) spent leading / drawing / trailing for team_id."""
    g = goals_match
    sign = np.where(g.team_id == team_id, 1, -1)
    before = (g.period < period) | ((g.period == period) & (g.t_sec < start))
    diff = int(sign[before.values].sum())
    inside = g[(g.period == period) & (g.t_sec >= start) & (g.t_sec < end)]
    times = [start] + list(inside.t_sec) + [end]
    signs = [0] + list(np.where(inside.team_id == team_id, 1, -1))
    lead = draw = trail = 0.0
    for i in range(len(times) - 1):
        diff += signs[i]
        dur = times[i + 1] - times[i]
        if diff > 0:
            lead += dur
        elif diff < 0:
            trail += dur
        else:
            draw += dur
    tot = max(end - start, 1)
    return lead / tot, draw / tot, trail / tot


def bootstrap_window(k, p, contrib, va, n_poss, reps, rng):
    """Percentile intervals for pass efficiency, xT over expected and decision value."""
    n = len(k)
    if n == 0:
        return [np.nan] * 6
    idx = rng.integers(0, n, size=(reps, n))
    sp = p[idx].sum(1)
    pe = np.divide(k[idx].sum(1), sp, out=np.full(reps, np.nan), where=sp > 0)
    xoe = contrib[idx].sum(1) / max(n_poss, 1)
    dv = va[idx].mean(1)
    a = (1 - C.CI_LEVEL) / 2 * 100
    out = []
    for arr in (pe, xoe, dv):
        out += list(np.nanpercentile(arr, [a, 100 - a]))
    return out


def verdict(lo, hi, cut):
    if pd.isna(lo) or pd.isna(hi):
        return "not computed"
    if lo > cut:
        return "good"
    if hi < cut:
        return "bad"
    return "inconclusive"


def eligible(df: pd.DataFrame, rule=("main",)) -> pd.Series:
    comp, ass, share = C.ELIGIBILITY_SENSITIVITY[rule[0] if isinstance(rule, tuple) else rule]
    return (df.n_completed_open_play >= comp) & (df.n_assessable >= ass) & (df.frame_share >= share)


def build_windows(passes: pd.DataFrame, moves: pd.DataFrame, possessions: pd.DataFrame,
                  goals: pd.DataFrame, matches: pd.DataFrame, events: pd.DataFrame,
                  offset_min: int = 0, bootstrap: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(C.RANDOM_SEED)
    pas = passes[passes.period.isin([1, 2]) & passes.open_play].copy()
    pas["window"] = assign_window(pas.period, pas.t_sec, offset_min)
    pos = possessions[possessions.period.isin([1, 2]) & possessions.eligible].copy()
    pos["window"] = assign_window(pos.period, pos.t_sec, offset_min)
    mv = moves.merge(pos[["match_id", "possession", "team_id", "window"]],
                     on=["match_id", "possession", "team_id"], how="inner")

    n_windows = 10 if offset_min == 0 else 8
    rows = []
    for m in matches.itertuples(index=False):
        ev_m = events[(events.match_id == m.match_id)]
        pend = {per: ev_m.loc[ev_m.period == per, "t_sec"].max() for per in (1, 2)}
        g_m = goals[goals.match_id == m.match_id]
        for team_id, team, opp_id, opp in [(m.home_team_id, m.home_team, m.away_team_id, m.away_team),
                                           (m.away_team_id, m.away_team, m.home_team_id, m.home_team)]:
            P_t = pas[(pas.match_id == m.match_id) & (pas.team_id == team_id)]
            Q_t = pos[(pos.match_id == m.match_id) & (pos.team_id == team_id)]
            M_t = mv[(mv.match_id == m.match_id) & (mv.team_id == team_id)]
            for w in range(n_windows):
                period, start, end = window_bounds(w, pend, offset_min)
                P = P_t[P_t.window == w]
                A = P[P.assessable]
                Q = Q_t[Q_t.window == w]
                lead, draw, trail = match_state_shares(g_m, team_id, period, start, end)
                n_poss = len(Q)
                k = A.completed.to_numpy(float)
                p = A.p.to_numpy(float)
                r = {
                    "match_id": m.match_id, "team_id": team_id, "team": team,
                    "opponent_id": opp_id, "opponent": opp, "stage": m.stage,
                    "window": w, "period": period, "minute_start": start / 60,
                    "window_minutes": (end - start) / 60,
                    "share_leading": lead, "share_drawing": draw, "share_trailing": trail,
                    "n_open_play_attempts": len(P),
                    "n_completed_open_play": int(P.completed.sum()),
                    "completion_rate": P.completed.mean() if len(P) else np.nan,
                    "n_with_frame": int(P.has_frame.sum()),
                    "frame_share": P.has_frame.mean() if len(P) else 0.0,
                    "n_assessable": len(A), "n_assessable_strict": int(A.assessable_strict.sum()),
                    "pressure_share": A.pressured_360.mean() if len(A) else np.nan,
                    "under_pressure_share": A.under_pressure.mean() if len(A) else np.nan,
                    "n_possessions": n_poss,
                    "final_third_entry_pct": 100 * Q.final_third_entry.mean() if n_poss else np.nan,
                    "shot_possession_pct": 100 * Q.has_shot.mean() if n_poss else np.nan,
                    "net_xt": M_t.loc[M_t.window == w, "dxt"].sum(),
                    "sum_k": k.sum(), "sum_p": p.sum(),
                    "pass_eff": k.sum() / p.sum() if p.sum() > 0 else np.nan,
                    "xt_over_expected": A.xoe_contrib.sum() / n_poss if n_poss else np.nan,
                    "decision_value": A.va.mean() if len(A) else np.nan,
                    "mean_p": p.mean() if len(A) else np.nan,
                }
                r["net_xt_per_possession"] = r["net_xt"] / n_poss if n_poss else np.nan
                # sensitivities
                S = A[A.assessable_strict]
                r["pass_eff_strict"] = S.completed.sum() / S.p.sum() if S.p.sum() > 0 else np.nan
                r["pass_eff_path"] = k.sum() / A.p_path.sum() if len(A) and A.p_path.sum() > 0 else np.nan
                r["pass_eff_raw_p"] = k.sum() / A.p_raw.sum() if len(A) and A.p_raw.sum() > 0 else np.nan
                r["pass_eff_spearman"] = (k.sum() / A.p_spearman.sum()
                                          if len(A) and A.p_spearman.sum() > 0 else np.nan)
                if bootstrap:
                    ci = bootstrap_window(k, p, A.xoe_contrib.to_numpy(float), A.va.to_numpy(float),
                                          n_poss, C.BOOTSTRAP_REPS, rng)
                    (r["pass_eff_lo"], r["pass_eff_hi"], r["xoe_lo"], r["xoe_hi"],
                     r["dv_lo"], r["dv_hi"]) = ci
                rows.append(r)
    df = pd.DataFrame(rows)
    df["high_pressure"] = (df.pressure_share > C.HIGH_PRESSURE_SHARE).astype(int)
    df["high_under_pressure_tag"] = (df.under_pressure_share > C.HIGH_PRESSURE_SHARE).astype(int)
    for rule in C.ELIGIBILITY_SENSITIVITY:
        df[f"eligible_{rule}"] = eligible(df, rule)
    df["eligible"] = df["eligible_main"]
    if bootstrap:
        df["verdict_pass_eff"] = [verdict(a, b, 1.0) for a, b in zip(df.pass_eff_lo, df.pass_eff_hi)]
        df["verdict_xoe"] = [verdict(a, b, 0.0) for a, b in zip(df.xoe_lo, df.xoe_hi)]
        df["verdict_decision"] = [verdict(a, b, 0.0) for a, b in zip(df.dv_lo, df.dv_hi)]
    df["team_match"] = df.match_id.astype(str) + "_" + df.team_id.astype(str)
    return df
