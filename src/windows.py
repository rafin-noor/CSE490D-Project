"""10-minute windows for the four research questions: one row per team and window of regulation time.

    pass efficiency        completed passes / completions expected if nobody were close to the passer
    xT over expected       sum of (completed - expected) * threat the pass adds, per possession
    decision value         expected completion * threat at the receiver - threat at the start, average per pass
    net xT                 threat gained by completed passes and runs with the ball, per possession
    retained efficiency    % of the passing network's efficiency that is left without its most central player

"Expected" is if_free of phase 5. It knows the receiver, the opponents around him and the type of pass, but not
how close an opponent is to the passer. If pass efficiency falls in windows with more pressure, teams pass worse
than the situation allows. Every pass is valued at the player it was meant for, not at the place where it ended.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

import config as C
from src import network as N
from src import xt
from src.utils import load_table, read_json_gz

KEYS = ["match_id", "team", "window"]
HALF_STARTS = {1: 0, 2: 45 * 60, 3: 90 * 60, 4: 105 * 60}          # the clock in the line-up files does not restart


# ------------------------------------------------------------------ time
def window_of(period, clock, shift: int = 0) -> np.ndarray:
    """0 to 4 in the first half, 5 to 9 in the second half, -1 outside. The last window of a half includes the added
    time. shift: start the windows that many minutes later (then each half has four)."""
    period, last = np.asarray(period), 3 if shift else 4
    n = np.minimum((np.asarray(clock, float) - 60 * shift) // (60 * C.WINDOW_MINUTES), last)
    return np.where(np.isin(period, [1, 2]) & (n >= 0), n + (last + 1) * (period == 2), -1).astype(int)


def story(tag: str) -> dict:
    """What the clean tables do not hold: the possessions, the goals, the length of every half and the possession
    to which every pass and every run with the ball belongs."""
    possessions, goals, length, belongs = [], [], {}, {}
    for match_id in load_table(f"matches_{tag}").match_id:
        seen = set()
        for e in read_json_gz(C.RAW_DIR / tag / "events" / f"{match_id}.json.gz"):
            if e["period"] > 4:                                    # penalty shoot-out
                continue
            h, m, s = e["timestamp"].split(":")
            clock, kind = 3600 * int(h) + 60 * int(m) + float(s), e["type"]["name"]
            length[match_id, e["period"]] = max(length.get((match_id, e["period"]), 0), clock)
            if e["possession"] not in seen:
                seen.add(e["possession"])
                possessions.append({"match_id": match_id, "possession": e["possession"], "team": e["possession_team"]["name"],
                                    "began": e["play_pattern"]["name"], "period": e["period"], "clock": clock})
            if kind in ("Pass", "Carry"):
                belongs[e["id"]] = e["possession"]
            if kind == "Own Goal For" or (kind == "Shot" and e["shot"]["outcome"]["name"] == "Goal"):
                goals.append({"match_id": match_id, "team": e["team"]["name"], "period": e["period"], "clock": clock})
    return {"possessions": pd.DataFrame(possessions), "goals": pd.DataFrame(goals), "length": length, "belongs": belongs}


def match_state(goals: pd.DataFrame, team: str, period: int, start: float, end: float) -> tuple[float, float]:
    """Share of the window in which the team is ahead, and in which it is behind."""
    sign = np.where(goals.team == team, 1, -1)
    lead = int(sign[((goals.period < period) | ((goals.period == period) & (goals.clock < start))).to_numpy()].sum())
    inside = ((goals.period == period) & (goals.clock >= start) & (goals.clock < end)).to_numpy()
    ahead = behind = 0.0
    times = [start, *goals.clock[inside], end]
    for i, change in enumerate([0, *sign[inside]]):
        lead += change
        ahead += (times[i + 1] - times[i]) * (lead > 0)
        behind += (times[i + 1] - times[i]) * (lead < 0)
    return ahead / (end - start), behind / (end - start)


# ------------------------------------------------------------------ network
def centrality(W: np.ndarray) -> np.ndarray:
    """Betweenness: on how many of the shortest paths between two other players does each player lie? If there are
    several equally short paths between two players, each counts for its share."""
    n, i = len(W), np.arange(len(W))

    def same(a, b):
        return np.isfinite(b) & (np.abs(a - b) <= 1e-12 * np.maximum(b, 1))

    with np.errstate(divide="ignore", invalid="ignore"):
        link = 1.0 / W
        D = link.copy()
        D[i, i] = 0
        for k in range(n):
            D = np.minimum(D, D[:, k, None] + D[None, k, :])
        last = same(D[:, :, None] + link[None], D[:, None, :]).astype(float)      # [s, k, t]: link k-t ends a shortest path from s to t
        paths = np.eye(n)                                                         # how many shortest paths lead from s to t?
        for _ in range(n - 1):
            paths = np.eye(n) + np.einsum("sk,skt->st", paths, last)
        through = np.where(same(D[:, :, None] + D[None], D[:, None, :]), paths[:, :, None] * paths[None] / paths[:, None, :], 0)
    through[i, i, :] = through[:, i, i] = through[i, :, i] = 0
    return through.sum((0, 2))


def network_facts(links: pd.DataFrame, two: bool = True) -> tuple[dict, list[dict]]:
    """One passing network: how much is left without the most central player, and without an average player?
    two: also take out two players. The second list holds the loss for every player."""
    players, where = np.unique(np.r_[links.player_id, links.recipient_id], return_inverse=True)
    n = len(players)
    W = N.network(where[:len(links)], where[len(links):], links.weight.to_numpy(float), n)
    full, left = N.efficiency(W)[0], 100 * N.share_kept(W)[0]
    top = int(centrality(W[0]).argmax())
    facts = {"players": n, "density": (W > 0).sum() / (n * (n - 1)), "efficiency": full / (n * (n - 1)),
             "retained": left[top], "retained_random": left.mean()}
    if two:
        def without(gone):
            keep = np.setdiff1d(np.arange(n), gone)
            return 100 * N.efficiency(W[:, keep][:, :, keep])[0] / full

        rest = np.delete(np.arange(n), top)                        # who is the most central one after he has gone?
        facts["retained_two"] = without([top, rest[centrality(W[0][np.ix_(rest, rest)]).argmax()]])
        facts["retained_two_random"] = np.mean([without(pair) for pair in combinations(range(n), 2)])
    return facts, [{"player_id": p, "loss": 100 - x, "most_central": i == top} for i, (p, x) in enumerate(zip(players, left))]


# ------------------------------------------------------------------ one row per team and window
def build(tag: str, s: dict, links: pd.DataFrame, grid: np.ndarray, shift: int = 0, two: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """s = story(tag), links = the completed passes of phase 7 with their weights, grid = expected threat."""
    def windows(d):
        d = d.assign(window=window_of(d.period, d.clock, shift))
        return d[d.window >= 0]

    passes = load_table(f"passes_{tag}").drop(columns=["mates", "rivals", "mates_moved", "rivals_moved"])
    t = windows(passes[passes.open_play]).groupby(KEYS).agg(
        attempts=("completed", "size"), all_completed=("completed", "sum"), photos=("has_photo", "mean"))

    p = windows(load_table(f"scored_{tag}"))
    gain = p.xt_end - p.xt_start
    p = p.assign(over=(p.completed - p.if_free) * gain, near_2m=(p.rival_distance <= 2).astype(float), tagged=p.under_pressure.astype(float),
                 choice_end=p.if_free * xt.value(grid, p.end_x, p.end_y) - p.xt_start)      # as in the first version, for one test only
    t = t.join(p.groupby(KEYS).agg(
        passes=("completed", "size"), completed=("completed", "sum"), expected=("if_free", "sum"), over=("over", "sum"),
        decision_value=("choice", "mean"), decision_value_end=("choice_end", "mean"), pressure=("pressured", "mean"),
        pressure_2m=("near_2m", "mean"), pressure_tag=("tagged", "mean")))

    attacks = windows(s["possessions"][s["possessions"].began.isin(C.ATTACKS)])            # a possession counts where it starts
    t["possessions"] = attacks.groupby(KEYS).size()
    e = load_table(f"events_{tag}")
    moves = e[e.type.isin(["Pass", "Carry"]) & e.outcome.isna() & ~e.pass_type.isin(C.SET_PIECES)].dropna(subset=["x", "y", "end_x", "end_y"])
    moves = moves.assign(possession=moves.id.map(s["belongs"]), gain=xt.value(grid, moves.end_x, moves.end_y) - xt.value(grid, moves.x, moves.y))
    t["gained"] = moves.merge(attacks[["possession", *KEYS]], on=["match_id", "team", "possession"]).groupby(KEYS).gain.sum()

    nets, losses = {}, []
    for key, g in windows(links).groupby(KEYS):
        if pd.concat([g.player_id, g.recipient_id]).nunique() >= 4:
            nets[key], out = network_facts(g, two)
            losses += [{**dict(zip(KEYS, key)), **x} for x in out]
    t = t.join(pd.DataFrame.from_dict(nets, orient="index").rename_axis(KEYS)).reset_index()

    rival = {(m.match_id, a): b for m in load_table(f"matches_{tag}").itertuples()
             for a, b in ((m.home_team, m.away_team), (m.away_team, m.home_team))}
    goals, state = dict(list(s["goals"].groupby("match_id"))), []
    for match_id, team, w in t[KEYS].itertuples(index=False):
        half = 4 if shift else 5
        period, start = 1 + w // half, 60 * (shift + C.WINDOW_MINUTES * (w % half))
        end = max(s["length"][match_id, period], start + 1) if w % half == half - 1 else start + 60 * C.WINDOW_MINUTES
        state.append(match_state(goals.get(match_id, s["goals"][:0]), team, period, start, end))
    t["ahead"], t["behind"] = np.array(state).T
    t.insert(2, "opponent", [rival[m, a] for m, a in zip(t.match_id, t.team)])
    t["pass_efficiency"] = t.completed / t.expected
    t["xt_over_expected"], t["net_xt"] = t.over / t.possessions, t.gained.fillna(0) / t.possessions
    return t, pd.DataFrame(losses)


def enough(t: pd.DataFrame, rule: tuple = C.ENOUGH) -> pd.DataFrame:
    """The windows with enough passes and photos."""
    return t[(t.all_completed >= rule[0]) & (t.passes >= rule[1]) & (t.photos >= rule[2]) & t.possessions.notna()
             & t.retained.notna()].reset_index(drop=True)


# ------------------------------------------------------------------ players
def minutes(tag: str, s: dict) -> pd.DataFrame:
    """Minutes on the pitch, main position and team of every player, from the line-ups."""
    def seconds(clock):
        m, sec = clock.split(":")
        return 60 * int(m) + int(sec)

    def group(position):
        return next((name for word, name in (("Goalkeeper", "goalkeeper"), ("Back", "defender"), ("Midfield", "midfielder")) if word in position), "forward")

    rows = []
    for match_id in load_table(f"matches_{tag}").match_id:
        periods = [p for p in HALF_STARTS if (match_id, p) in s["length"]]
        for side in read_json_gz(C.RAW_DIR / tag / "lineups" / f"{match_id}.json.gz"):
            for who in side["lineup"]:
                for x in who["positions"]:
                    first, last = x["from_period"], x["to_period"] or periods[-1]
                    time = 0.0
                    for p in periods:
                        if first <= p <= last:
                            start = seconds(x["from"]) if p == first else HALF_STARTS[p]
                            end = seconds(x["to"]) if x["to"] and p == last else HALF_STARTS[p] + s["length"][match_id, p]
                            time += max(0.0, end - start) / 60
                    rows.append({"player_id": who["player_id"], "player": who["player_nickname"] or who["player_name"],
                                 "team": side["team_name"], "position": group(x["position"]), "minutes": time})
    t = pd.DataFrame(rows)
    main = t.groupby(["player_id", "position"]).minutes.sum().reset_index().sort_values("minutes").drop_duplicates("player_id", keep="last")
    return t.groupby(["player_id", "player", "team"]).minutes.sum().reset_index().merge(main[["player_id", "position"]], on="player_id")
