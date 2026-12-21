"""Turn raw StatsBomb JSON into clean tables (events, passes, possessions, goals, lineups)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

import config as C
from src.utils import read_json_gz, to_metres

# ---------------------------------------------------------------- matches


def load_matches(tag: str) -> pd.DataFrame:
    raw = read_json_gz(C.RAW_DIR / tag / "matches.json.gz")
    rows = []
    for m in raw:
        rows.append({
            "match_id": m["match_id"],
            "match_date": m.get("match_date"),
            "stage": (m.get("competition_stage") or {}).get("name"),
            "home_team_id": m["home_team"]["home_team_id"],
            "home_team": m["home_team"]["home_team_name"],
            "away_team_id": m["away_team"]["away_team_id"],
            "away_team": m["away_team"]["away_team_name"],
            "home_score": m.get("home_score"),
            "away_score": m.get("away_score"),
        })
    return pd.DataFrame(rows).sort_values("match_id").reset_index(drop=True)


# ---------------------------------------------------------------- events

def _name(d, key):
    v = d.get(key)
    return v.get("name") if isinstance(v, dict) else None


def _xy(loc):
    if isinstance(loc, (list, tuple)) and len(loc) >= 2:
        x, y = to_metres(loc[:2])
        return float(x), float(y)
    return np.nan, np.nan


def flatten_events(raw_events: list, match_id: int) -> pd.DataFrame:
    rows = []
    for e in raw_events:
        x, y = _xy(e.get("location"))
        r = {
            "id": e["id"], "match_id": match_id, "index": e.get("index"),
            "period": e.get("period"), "minute": e.get("minute"), "second": e.get("second"),
            "type": _name(e, "type"), "team_id": (e.get("team") or {}).get("id"),
            "team": _name(e, "team"), "player_id": (e.get("player") or {}).get("id"),
            "player": _name(e, "player"), "position": _name(e, "position"),
            "possession": e.get("possession"),
            "possession_team_id": (e.get("possession_team") or {}).get("id"),
            "play_pattern": _name(e, "play_pattern"), "x": x, "y": y,
            "under_pressure": bool(e.get("under_pressure", False)),
            "duration": e.get("duration"),
        }
        if "pass" in e:
            p = e["pass"]
            ex, ey = _xy(p.get("end_location"))
            r.update({"end_x": ex, "end_y": ey,
                      "pass_height": _name(p, "height"), "pass_type": _name(p, "type"),
                      "pass_outcome": _name(p, "outcome"),
                      "recipient_id": (p.get("recipient") or {}).get("id"),
                      "recipient": _name(p, "recipient"),
                      "pass_length_sb": p.get("length")})
        elif "carry" in e:
            ex, ey = _xy(e["carry"].get("end_location"))
            r.update({"end_x": ex, "end_y": ey})
        elif "shot" in e:
            s = e["shot"]
            r.update({"shot_outcome": _name(s, "outcome"), "shot_type": _name(s, "type"),
                      "shot_xg": s.get("statsbomb_xg")})
        rows.append(r)
    df = pd.DataFrame(rows)
    df["t_sec"] = df["minute"] * 60 + df["second"]
    return df


def load_events(tag: str, matches: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    frames, missing = [], []
    for mid in matches.match_id:
        p = C.RAW_DIR / tag / "events" / f"{mid}.json.gz"
        if not p.exists():
            missing.append(mid)
            continue
        frames.append(flatten_events(read_json_gz(p), mid))
    events = pd.concat(frames, ignore_index=True)
    return events, missing


# ---------------------------------------------------------------- 360 frames

def load_frames(tag: str, match_id: int) -> dict:
    """event_uuid -> dict(visible polygon, teammates, opponents, actor), all in metres."""
    p = C.RAW_DIR / tag / "three-sixty" / f"{match_id}.json.gz"
    if not p.exists():
        return {}
    out = {}
    for fr in read_json_gz(p):
        va = np.asarray(fr.get("visible_area") or [], dtype=float).reshape(-1, 2)
        va = to_metres(va) if len(va) else va
        tm, op, actor = [], [], None
        for pl in fr.get("freeze_frame") or []:
            xy = to_metres(pl["location"][:2])
            if pl.get("actor"):
                actor = xy
            elif pl.get("teammate"):
                tm.append(xy)
            else:
                op.append(xy)
        out[fr["event_uuid"]] = {
            "visible": va,
            "tm": np.asarray(tm, dtype=float).reshape(-1, 2),
            "op": np.asarray(op, dtype=float).reshape(-1, 2),
            "actor": actor,
        }
    return out


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _dist_to_boundary(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Shortest distance from each point to the polygon's edges."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    denom = np.maximum((ab ** 2).sum(1), 1e-12)
    d = np.full(len(points), np.inf)
    for i in range(len(a)):
        t = np.clip(((points - a[i]) @ ab[i]) / denom[i], 0, 1)
        proj = a[i] + t[:, None] * ab[i]
        d = np.minimum(d, np.hypot(*(points - proj).T))
    return d


def coverage_flags(start, end, poly):
    """(covered, covered_strict): passer, target and the line between are inside the visible area."""
    if poly is None or len(poly) < 3:
        return False, False
    f = np.linspace(0, 1, C.COVERAGE_SAMPLES)
    pts = np.outer(1 - f, start) + np.outer(f, end)
    inside = MplPath(poly).contains_points(pts, radius=1e-6)
    covered = bool(inside.all())
    strict = covered and bool((_dist_to_boundary(pts, poly) >= C.STRICT_COVERAGE_MARGIN).all())
    return covered, strict


# ---------------------------------------------------------------- passes

def build_pass_table(tag: str, events: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """All passes (periods 1-4) with 360 features and an exclusion reason."""
    passes = events[(events["type"] == "Pass") & (events["period"].between(1, 4))].copy()
    records = []
    for mid, grp in passes.groupby("match_id"):
        frames = load_frames(tag, mid)
        for row in grp.itertuples(index=False):
            fr = frames.get(row.id)
            rec = {"id": row.id, "has_frame": fr is not None}
            start = np.array([row.x, row.y])
            end = np.array([row.end_x, row.end_y])
            if fr is not None:
                cov, strict = coverage_flags(start, end, fr["visible"])
                op, tm = fr["op"], fr["tm"]
                d_op = np.hypot(*(op - start).T) if len(op) else np.array([])
                rec.update({
                    "covered": cov, "covered_strict": strict,
                    "visible_area_m2": polygon_area(fr["visible"]),
                    "n_teammates_visible": len(tm), "n_opponents_visible": len(op),
                    "min_opp_dist": float(d_op.min()) if len(d_op) else np.nan,
                    "n_opp_within_5m": int((d_op <= 5).sum()),
                    "tm_xy": tm, "op_xy": op,
                })
            records.append(rec)
    feat = pd.DataFrame(records)
    df = passes.merge(feat, on="id", how="left")

    # ---- derived pass features
    df["pass_length"] = np.hypot(df.end_x - df.x, df.end_y - df.y)
    df["completed"] = df["pass_outcome"].isna().astype(int)
    df["is_set_piece"] = df["pass_type"].isin(C.SET_PIECE_PASS_TYPES)
    df["open_play"] = ~df["is_set_piece"]
    df["judgeable"] = ~df["pass_outcome"].isin(C.UNJUDGEABLE_OUTCOMES)
    speed = df["pass_length"] / df["duration"]
    df["implied_ball_speed"] = speed.replace([np.inf, -np.inf], np.nan)
    ok = df["duration"].gt(0) & df["implied_ball_speed"].between(C.MIN_BALL_SPEED, C.MAX_BALL_SPEED)
    df["duration_ok"] = ok
    df["T_ball"] = np.where(ok, df["duration"], df["pass_length"] / C.BALL_SPEED)
    df["T_ball"] = df["T_ball"].clip(lower=0.05)
    for c in ("covered", "covered_strict"):
        df[c] = df[c].fillna(False).astype(bool)
    # 1.0 = visible opponent within 2 m, 0.0 = none, NaN = no frame
    df["pressured_360"] = np.where(df.has_frame,
                                   (df["min_opp_dist"] <= C.PRESSURE_RADIUS).astype(float), np.nan)

    # ---- exclusion funnel: first rule a pass fails
    reason = pd.Series("assessable", index=df.index)
    rules = [
        ("set-piece pass", df.is_set_piece),
        ("outcome not judgeable (out/offside/unknown/injury)", ~df.judgeable),
        ("missing start or end location", df[["x", "y", "end_x", "end_y"]].isna().any(axis=1)
         | (df.pass_length <= 0)),
        ("no 360 freeze frame", ~df.has_frame),
        ("visible area does not cover passer, path and target", ~df.covered),
        ("no visible teammate besides the passer", df.n_teammates_visible.fillna(0) < 1),
    ]
    for label, mask in reversed(rules):   # reversed so the FIRST failing rule wins
        reason[mask.fillna(False).astype(bool)] = label
    df["exclusion_reason"] = reason
    df["assessable"] = reason.eq("assessable")
    df["assessable_strict"] = df.assessable & df.covered_strict
    df["tournament"] = tag
    return df.reset_index(drop=True)


FUNNEL_ORDER = [
    "all passes (periods 1-4)",
    "set-piece pass",
    "outcome not judgeable (out/offside/unknown/injury)",
    "missing start or end location",
    "no 360 freeze frame",
    "visible area does not cover passer, path and target",
    "no visible teammate besides the passer",
    "assessable",
]


def funnel_table(passes: pd.DataFrame) -> pd.DataFrame:
    counts = passes["exclusion_reason"].value_counts()
    rows, remaining = [], len(passes)
    rows.append({"step": FUNNEL_ORDER[0], "removed": 0, "remaining": remaining})
    for step in FUNNEL_ORDER[1:-1]:
        removed = int(counts.get(step, 0))
        remaining -= removed
        rows.append({"step": "remove: " + step, "removed": removed, "remaining": remaining})
    rows.append({"step": "USED: assessable open-play passes", "removed": 0,
                 "remaining": int(counts.get("assessable", 0))})
    out = pd.DataFrame(rows)
    out["remaining_pct"] = 100 * out["remaining"] / len(passes)
    return out


# ---------------------------------------------------------------- possessions, goals

def build_possessions(events: pd.DataFrame) -> pd.DataFrame:
    ev = events[events.period.between(1, 4)].sort_values(["match_id", "index"])
    rows = []
    for (mid, pos), g in ev.groupby(["match_id", "possession"], sort=False):
        team = g["possession_team_id"].iloc[0]
        own = g[g.team_id == team]
        start_x = own["x"].dropna().iloc[0] if own["x"].notna().any() else np.nan
        moves = own[own.type.isin(["Pass", "Carry"])]
        succ = moves[(moves.type == "Carry") | moves["pass_outcome"].isna()]
        reached = (succ["end_x"] >= C.FINAL_THIRD_X).any() or (own["x"] >= C.FINAL_THIRD_X).any()
        rows.append({
            "match_id": mid, "possession": pos, "team_id": team,
            "play_pattern": g["play_pattern"].iloc[0], "period": g["period"].iloc[0],
            "minute": g["minute"].iloc[0], "t_sec": g["t_sec"].iloc[0],
            "start_x": start_x, "n_events": len(g),
            "final_third_entry": bool(start_x < C.FINAL_THIRD_X and reached) if pd.notna(start_x) else False,
            "has_shot": bool((own.type == "Shot").any()),
        })
    pos = pd.DataFrame(rows)
    pos["eligible"] = pos.play_pattern.isin(C.ELIGIBLE_POSSESSION_PATTERNS)
    return pos


def build_goals(events: pd.DataFrame) -> pd.DataFrame:
    shots = events[(events.type == "Shot") & (events.shot_outcome == "Goal") & events.period.between(1, 4)]
    og = events[(events.type == "Own Goal For") & events.period.between(1, 4)]
    goals = pd.concat([shots, og])[["match_id", "team_id", "period", "t_sec", "type"]]
    return goals.sort_values(["match_id", "period", "t_sec"]).reset_index(drop=True)


# ---------------------------------------------------------------- lineups / minutes

def _clock(s):
    if not s:
        return None
    mm, ss = s.split(":")[:2]
    return int(mm) * 60 + int(ss)


def position_group(pos: str | None) -> str:
    if not pos:
        return "Unknown"
    p = pos.lower()
    if "goalkeeper" in p:
        return "GK"
    if "back" in p:
        return "DEF"
    if "forward" in p or "striker" in p or "wing" in p and "back" not in p:
        return "FWD"
    if "midfield" in p:
        return "MID"
    return "Other"


def load_minutes(tag: str, matches: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Minutes per player per match in regulation time (periods 1-2) from the lineups."""
    rows = []
    for mid in matches.match_id:
        p = C.RAW_DIR / tag / "lineups" / f"{mid}.json.gz"
        if not p.exists():
            continue
        ev = events[(events.match_id == mid) & events.period.between(1, 2)]
        end = {per: ev.loc[ev.period == per, "t_sec"].max() for per in (1, 2)}
        start = {1: 0, 2: 45 * 60}
        for team in read_json_gz(p):
            for pl in team["lineup"]:
                secs, first_pos = 0.0, None
                for sp in pl.get("positions", []):
                    first_pos = first_pos or sp.get("position")
                    fp, tp = sp.get("from_period"), sp.get("to_period") or 2
                    f, t = _clock(sp.get("from")), _clock(sp.get("to"))
                    for per in (1, 2):
                        if fp is None or per < fp or per > tp:
                            continue
                        a = f if per == fp and f is not None else start[per]
                        b = t if per == tp and t is not None else end[per]
                        if pd.notna(a) and pd.notna(b):
                            secs += max(0.0, min(b, end[per]) - max(a, start[per]))
                rows.append({"match_id": mid, "team_id": team["team_id"], "team": team["team_name"],
                             "player_id": pl["player_id"], "player": pl["player_name"],
                             "position": first_pos, "position_group": position_group(first_pos),
                             "minutes": secs / 60})
    return pd.DataFrame(rows)
