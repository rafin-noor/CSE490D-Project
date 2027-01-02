"""Turn raw StatsBomb files into clean tables of matches, events, runs and passes.

A 360 "photo" (StatsBomb calls it a freeze frame) shows where the visible players stand at
the moment of one event. Photos give positions only: no speeds and no names, except for the
one player who performs the event.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon
from scipy.optimize import linear_sum_assignment

import config as C
from src.utils import read_json_gz, to_metres


# ------------------------------------------------------------------ matches and events
def load_matches(tag: str) -> pd.DataFrame:
    rows = [{"match_id": m["match_id"], "date": m.get("match_date"),
             "stage": (m.get("competition_stage") or {}).get("name"),
             "home_team": m["home_team"]["home_team_name"], "away_team": m["away_team"]["away_team_name"],
             "home_score": m.get("home_score"), "away_score": m.get("away_score")}
            for m in read_json_gz(C.RAW_DIR / tag / "matches.json.gz")]
    return pd.DataFrame(rows).sort_values("match_id").reset_index(drop=True)


def load_names(tag: str, match_id: int) -> dict:
    """player id -> the name people know him by (Pepe, not Kléper Laveran Lima Ferreira)."""
    path = C.RAW_DIR / tag / "lineups" / f"{match_id}.json.gz"
    if not path.exists():
        return {}
    return {p["player_id"]: p.get("player_nickname") or p["player_name"]
            for team in read_json_gz(path) for p in team["lineup"]}


def _name(d: dict, key: str):
    v = d.get(key)
    return v.get("name") if isinstance(v, dict) else None


def _xy(d: dict, key: str):
    loc = d.get(key)
    return tuple(to_metres(loc[:2])) if loc else (np.nan, np.nan)


def _seconds(clock: str) -> float:
    """'00:12:34.567' to seconds since the start of the half, to the millisecond."""
    h, m, s = clock.split(":")
    return 3600 * int(h) + 60 * int(m) + float(s)


def load_events(tag: str, match_id: int) -> pd.DataFrame:
    raw = read_json_gz(C.RAW_DIR / tag / "events" / f"{match_id}.json.gz")
    names = load_names(tag, match_id)

    def player(d: dict, key: str):
        who = d.get(key) or {}
        return who.get("id"), names.get(who.get("id"), who.get("name"))

    # A "ball receipt" belongs to the (intended) receiver of a pass, also when the pass fails.
    receipts = {e["id"]: e for e in raw if _name(e, "type") == "Ball Receipt*"}
    rows = []
    for e in raw:
        if e["period"] > 4:          # penalty shoot-out
            continue
        x, y = _xy(e, "location")
        player_id, player_name = player(e, "player")
        r = {"id": e["id"], "match_id": match_id, "index": e["index"], "period": e["period"],
             "clock": _seconds(e["timestamp"]), "minute": e["minute"], "type": _name(e, "type"),
             "team": _name(e, "team"), "player_id": player_id, "player": player_name, "x": x, "y": y,
             "duration": e.get("duration"), "under_pressure": bool(e.get("under_pressure", False))}
        if "pass" in e:
            p = e["pass"]
            r["end_x"], r["end_y"] = _xy(p, "end_location")
            r["recipient_id"], r["recipient"] = player(p, "recipient")
            r.update(height=_name(p, "height"), pass_type=_name(p, "type"), outcome=_name(p, "outcome"))
            receipt = next((receipts[i] for i in e.get("related_events", []) if i in receipts), {})
            r["aim_x"], r["aim_y"] = _xy(receipt, "location")      # the (intended) receiver, when the ball arrived or was lost
        elif "carry" in e:
            r["end_x"], r["end_y"] = _xy(e["carry"], "end_location")
        elif "shot" in e:
            r.update(outcome=_name(e["shot"], "outcome"), shot_type=_name(e["shot"], "type"),
                     xg=e["shot"].get("statsbomb_xg"))
        rows.append(r)
    return pd.DataFrame(rows)


def build_runs(events: pd.DataFrame) -> pd.DataFrame:
    """Runs with the ball: where each one starts, where it ends and how long it takes."""
    runs = events[(events.type == "Carry") & (events.duration > 0)].copy()
    runs["distance"] = np.hypot(runs.end_x - runs.x, runs.end_y - runs.y)
    runs["speed"] = runs.distance / runs.duration      # metres per second
    return runs[["match_id", "player", "distance", "duration", "speed"]].reset_index(drop=True)


# ------------------------------------------------------------------ 360 photos
def load_photos(tag: str, match_id: int) -> dict:
    """event id -> photo, with all positions in metres."""
    path = C.RAW_DIR / tag / "three-sixty" / f"{match_id}.json.gz"
    if not path.exists():
        return {}
    photos = {}
    for f in read_json_gz(path):
        people = f["freeze_frame"]
        photos[f["event_uuid"]] = {
            "xy": to_metres(np.array([p["location"][:2] for p in people], float).reshape(-1, 2)),
            "teammate": np.array([p["teammate"] for p in people], bool),
            "actor": np.array([p["actor"] for p in people], bool),
            "view": to_metres(np.array(f.get("visible_area") or [], float).reshape(-1, 2))}
    return photos


def in_view(start, end, view) -> bool:
    """Is the whole line from start to end inside the camera view?"""
    if len(view) < 3 or np.isnan(end).any():
        return False
    line = np.linspace(start, end, 5)
    return bool(Polygon(view).contains_points(line, radius=1e-6).all())


def match_players(now: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Photos have no names, so pair up the dots of two photos with the least total movement.
    Returns how far each dot in `now` has moved (not-a-number if it has no partner)."""
    moved = np.full_like(now, np.nan)
    if len(now) and len(before):
        i, j = linear_sum_assignment(((now[:, None] - before[None]) ** 2).sum(2))
        moved[i] = now[i] - before[j]
    return moved


# ------------------------------------------------------------------ the receiver
def nearest(players: np.ndarray, place) -> int:
    return int(np.hypot(*(players - place).T).argmin())


def nearest_to_kick(players: np.ndarray, start, end) -> int:
    """The player closest to the line of the kick, from the place where the ball was lost onwards."""
    length = np.hypot(*(end - start))
    way = (end - start) / length if length else np.array([1.0, 0.0])
    along = (players - start) @ way
    aside = (players - start) @ np.array([-way[1], way[0]])
    return int(np.hypot(np.minimum(along - length, 0), aside).argmin())


def receiver(mates: np.ndarray, start, end, aim, completed: bool) -> tuple[np.ndarray, str]:
    """Which team-mate was the pass meant for? Returns where he stood at the moment of the kick.

    completed pass         the one nearest to the place where the ball was received
    failed, recorded       StatsBomb records the intended receiver and where he was when the ball was
                           lost (63 to 81% of the failed passes): the one nearest to that place
    failed, not recorded   the one nearest to the line of the kick
    """
    if completed:
        return mates[nearest(mates, end)], "completed pass"
    if not np.isnan(aim).any():
        return mates[nearest(mates, aim)], "recorded"
    return mates[nearest_to_kick(mates, start, end)], "line of the kick"


# ------------------------------------------------------------------ passes
RULES = ["set-piece pass", "offside, unknown or injury", "no location or zero length",
         "no 360 photo", "not fully in camera view", "no team-mate in view"]


def build_passes(tag: str, events: pd.DataFrame, match_id: int) -> pd.DataFrame:
    """Every pass of one match, with what its photo shows and why it is kept or removed."""
    photos = load_photos(tag, match_id)
    last = []           # recent photos in which the marked player stands where the event says
    rows = []
    for e in events.itertuples(index=False):
        photo = photos.get(e.id)
        here = np.array([e.x, e.y])
        if e.type == "Pass":
            r = {"id": e.id, "has_photo": photo is not None}
            if photo is not None:
                xy, own = photo["xy"], photo["teammate"]
                mates, rivals = xy[own & ~photo["actor"]], xy[~own]
                d = np.hypot(*(rivals - here).T) if len(rivals) else np.array([])
                end, aim, completed = np.array([e.end_x, e.end_y]), np.array([e.aim_x, e.aim_y]), pd.isna(e.outcome)
                meant = end if completed or np.isnan(aim).any() else aim
                r.update(in_view=in_view(here, meant, photo["view"]), ball_in_view=in_view(here, end, photo["view"]),
                         actor_error=float(np.hypot(*(xy[photo["actor"]][0] - here))) if photo["actor"].any() else np.nan,
                         n_mates=len(mates), n_rivals=len(rivals),
                         rival_distance=float(d.min()) if len(d) else np.nan, mates=mates, rivals=rivals)
                if len(mates) and not np.isnan(end).any():
                    place, r["receiver_from"] = receiver(mates, here, end, aim, completed)
                    r["receiver_x"], r["receiver_y"] = place
                earlier = [q for q in last if q["period"] == e.period
                           and C.PHOTO_GAP[0] <= e.clock - q["clock"] <= C.PHOTO_GAP[1]]
                if earlier:      # how far has everybody moved since the previous photo?
                    q = earlier[-1]
                    old, old_own = q["xy"], q["teammate"]
                    if q["team"] != e.team:      # photo taken from the other team's side: turn it round
                        old, old_own = np.array([C.PITCH_LENGTH, C.PITCH_WIDTH]) - old, ~old_own
                    r.update(photo_gap=e.clock - q["clock"],
                             mates_moved=match_players(np.vstack([mates, here]), old[old_own])[:-1],
                             rivals_moved=match_players(rivals, old[~old_own]))
            rows.append(r)
        if photo is not None and photo["actor"].sum() == 1 \
                and np.hypot(*(photo["xy"][photo["actor"]][0] - here)) <= 1:
            last = last[-9:] + [{**photo, "period": e.period, "clock": e.clock, "team": e.team}]

    df = events[events.type == "Pass"].merge(pd.DataFrame(rows), on="id", how="left")
    for c in ("in_view", "ball_in_view", "n_mates", "photo_gap", "mates_moved", "rivals_moved", "receiver_x", "receiver_y", "receiver_from"):
        if c not in df:
            df[c] = np.nan
    df["in_view"], df["ball_in_view"] = df.in_view.eq(True), df.ball_in_view.eq(True)
    df["length"] = np.hypot(df.end_x - df.x, df.end_y - df.y)
    df["forward"] = df.end_x - df.x
    df["to_receiver"] = np.hypot(df.receiver_x - df.x, df.receiver_y - df.y)
    df["travel_time"] = df.duration                      # seconds from the kick to the ball's arrival
    df["completed"] = df.outcome.isna().astype(int)
    df["open_play"] = ~df.pass_type.isin(C.SET_PIECES)

    fails = [~df.open_play, df.outcome.isin(C.NOT_JUDGEABLE),
             df[["x", "y", "end_x", "end_y"]].isna().any(axis=1) | ~(df.length > 0) | ~(df.travel_time > 0),
             ~df.has_photo, ~df.in_view, ~(df.n_mates >= 1)]
    df["removed_because"] = "kept"
    for rule, mask in reversed(list(zip(RULES, fails))):      # the first rule a pass fails wins
        df.loc[mask.to_numpy(bool), "removed_because"] = rule
    df["kept"] = df.removed_because.eq("kept")
    # Speeds and reaction times are measured where the ball really arrived, so that place must be in view.
    fails[4] = ~df.ball_in_view
    df["measure"] = ~np.logical_or.reduce([m.to_numpy(bool) for m in fails]) & df.outcome.ne(C.OUT_OF_PLAY).to_numpy()
    return df


def cleaning_table(passes: pd.DataFrame) -> pd.DataFrame:
    left = len(passes)
    rows = [{"step": "all passes", "removed": 0, "left": left}]
    for rule in RULES:
        gone = int(passes.removed_because.eq(rule).sum())
        left -= gone
        rows.append({"step": rule, "removed": gone, "left": left})
    out = pd.DataFrame(rows)
    out["left_pct"] = 100 * out.left / len(passes)
    return out
