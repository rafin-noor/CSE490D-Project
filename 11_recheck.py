"""
PHASE 11 - RECHECK EVERYTHING.

1. Checks the data, the measured values, the two outputs and the answers to the research questions in other
   ways than the project itself works them out. Every line says PASS or FAIL.
2. Works out every verdict again with one thing changed, 16 times per tournament. A verdict is safe if the
   team stays on the same side (good or bad).

Results: outputs/11_recheck/ and outputs/FINAL/how_safe_are_the_verdicts (csv, txt, png)
"""
from __future__ import annotations

import ast
import importlib
import math
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.sparse.csgraph import shortest_path
from scipy.special import expit
from scipy.stats import pearsonr
from scipy.stats import t as student

import config as C
from src import model as M
from src import network as N
from src import stress_test as stress
from src import windows as W
from src.utils import Logger, label, load_table, load_values, phase_dir, read_json_gz, text_table, zone
from src.verdict import false_verdicts, judge

OUT = phase_dir("11_recheck")
output1 = importlib.import_module("06_output1_passing_under_pressure")
output2 = importlib.import_module("07_output2_network_resilience")
support = importlib.import_module("08_supporting_results")
questions = importlib.import_module("10_research_questions")
FOLDERS = {C.MAIN_TAG: C.FINAL_DIR, "wc2022": C.FINAL_DIR / "world_cup_2022"}
results = []


def check(name: str, ok: bool, detail: str, log) -> None:
    results.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    log(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {detail}")


# ------------------------------------------------------------------ data
def check_data(v: dict, log) -> None:
    log("\nDATA")
    n = {label(t): (len(load_table(f"matches_{t}")), *(len(list((C.RAW_DIR / t / k).glob("*.json.gz"))) for k in ("events", "three-sixty", "lineups")))
         for t in C.TOURNAMENTS}
    check("Every match has its events, its 360 photos and its line-ups", all(len(set(x)) == 1 for x in n.values()),
          ", ".join(f"{k}: {x[0]} matches" for k, x in n.items()), log)
    passes = pd.concat([load_table(f"passes_{t}").drop(columns=["mates", "rivals", "mates_moved", "rivals_moved"]) for t in C.TOURNAMENTS])
    error = passes.actor_error.dropna()
    check("The passer in the photo stands where the event says he does", (error <= 1).mean() > 0.999,
          f"{100 * (error <= 1).mean():.2f}% of {len(error):,} photos agree within 1 m", log)
    kept = pd.concat([load_table(f"scored_{t}") for t in C.TOURNAMENTS])
    bad = kept[["space", "to_receiver", "expected", "if_free", "xt_start", "xt_end"]].isna().any(axis=1).sum()
    check("No pass in use has a missing value", bad == 0 and kept.id.is_unique, f"{len(kept):,} passes, {bad} with a gap", log)
    done = kept[(kept.completed == 1) & kept.measure & (kept.travel_time >= 0.5)]
    speed = np.hypot(done.end_x - done.receiver_x, done.end_y - done.receiver_y) / done.travel_time
    check("The receiver we pick in the photo can be the man who gets the ball", (speed <= v["speed"]).mean() > 0.95,
          f"in {100 * (speed <= v['speed']).mean():.1f}% of {len(done):,} completed passes he can run to the ball in time (at most {v['speed']:.1f} m/s)", log)


# ------------------------------------------------------------------ measured values
def typed_in_values(files) -> list[str]:
    """Search the code for speeds, reaction times and so on that are set to a plain number."""
    word = re.compile(r"speed|veloc|react|spread|sigma|lambda|pressure|ball_time|travel", re.I)

    def is_number(node):
        node = node.operand if isinstance(node, ast.UnaryOp) else node
        return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)

    found = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            pairs = []
            if isinstance(node, ast.Assign):                       # speed = 5
                for t in node.targets:
                    both = zip(t.elts, node.value.elts) if isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple) else [(t, node.value)]
                    pairs += [(getattr(a, "id", getattr(a, "attr", "")), x) for a, x in both]
            elif isinstance(node, ast.Dict):                       # {"speed": 5}
                pairs = [(getattr(k, "value", ""), x) for k, x in zip(node.keys, node.values)]
            elif isinstance(node, ast.Call):                       # f(speed=5)
                pairs = [(k.arg or "", k.value) for k in node.keywords]
            elif isinstance(node, ast.arguments):                  # def f(speed=5)
                pairs = [(a.arg, d) for a, d in zip(node.args[len(node.args) - len(node.defaults):], node.defaults)]
            found += [f"{path.name}: {name} = {ast.unparse(x)}" for name, x in pairs
                      if isinstance(name, str) and word.search(name) and "percentile" not in name.lower() and is_number(x)]
    return found


def check_values(fit: dict, v: dict, log) -> None:
    log("\nMEASURED, NOT TYPED IN")
    found = typed_in_values([p for p in [*C.ROOT.glob("*.py"), *(C.ROOT / "src").glob("*.py")]
                             if p.name not in ("textbook_values.py", "11_recheck.py")])     # one comparison table, this test
    check("No speed, reaction time, spread or pressure distance is typed into the code", not found,
          "nothing found in any file" if not found else "; ".join(found), log)

    events = load_table(f"events_{C.FIT_TAG}")
    arrival = events[events.type == "Ball Receipt*"][["match_id", "period", "player", "clock"]].assign(arrives=lambda d: d.clock)
    kick = fit["p"][fit["p"].completed == 1][["match_id", "period", "recipient", "clock", "travel_time"]].rename(columns={"recipient": "player"})
    both = pd.merge_asof(kick.dropna().sort_values("clock"), arrival.sort_values("clock"), on="clock", by=["match_id", "period", "player"],
                         direction="forward").dropna()
    same = ((both.arrives - both.clock - both.travel_time).abs() < 0.05).mean()
    check("Ball travel time = time between the kick photo and the arrival photo", same > 0.98,
          f"the same within 0.05 s for {100 * same:.1f}% of {len(both):,} completed passes", log)

    runs = load_table(f"runs_{C.FIT_TAG}")
    slow = M.top_speed(runs.assign(speed=runs.distance / (2 * runs.duration)))
    check("The running speed follows the data", math.isclose(slow, v["speed"] / 2, rel_tol=1e-9),
          f"{v['speed']:.2f} m/s. If every run had taken twice as long, it would be {slow:.2f} m/s", log)

    known = {"react_own": 0.60, "react_opp": 1.10, "spread": 0.35}
    p = M.p_positions(fit["geo"], v["speed"], *known.values())
    made_up = (np.random.default_rng(C.SEED).random(len(p)) < p).astype(float)
    back = M.fit_reaction(fit["geo"], made_up, v["speed"])
    check("The method finds reaction times that we know", all(abs(back[k] - known[k]) < 0.06 for k in known),
          "made-up results with " + ", ".join(f"{known[k]:.2f}" for k in known) + " s gave back "
          + ", ".join(f"{back[k]:.2f}" for k in known) + " s", log)

    saved = M.log_loss(M.positions(fit["geo"], v), fit["done"])
    starts = [[0.2, 0.2, 0.2], [1.0, 3.0, 0.5], [2.0, 2.0, 0.2], [0.5, 0.5, 2.0], [3.0, 1.0, 1.0], [2.0, 0.0, 1.0]]
    again = [M.fit_reaction(fit["geo"], fit["done"], v["speed"], start=s) for s in starts]
    same = [a for a in again if all(abs(a[k] - v[k]) < 0.01 for k in known)]
    better = [a for a in again if a["log_loss"] < saved - 1e-7]
    check("No other starting point gives a better fit", not better and len(same) >= 3,
          f"{len(same)} of {len(starts)} other starts end at the same values, {len(starts) - len(same)} at a worse fit, {len(better)} at a better one", log)

    p = load_table(f"scored_{C.MAIN_TAG}")
    team = p.team.iloc[0]
    others = (p.team != team).to_numpy()
    X = M.inputs(p, p.p_positions, p.space)[others]
    other = sm.Logit(p.completed.to_numpy(float)[others], X).fit(disp=0, cov_type="cluster", cov_kwds={
        "groups": pd.factorize(p.match_id[others].astype(str) + p.team[others])[0], "use_correction": False})
    mine = load_table(f"standards_{C.MAIN_TAG}")[team]
    gap = max(np.abs(other.params - mine["beta"]).max(), np.abs(np.asarray(other.cov_params()) - mine["cov"]).max())
    check("Another program fits the same model without the team that is judged", gap < 1e-6,
          f"{team}: fitted on the {others.sum():,} passes of the other teams, largest difference to statsmodels {gap:.0e}", log)


# ------------------------------------------------------------------ output 1
def count_by_hand(tag: str, team: str, v: dict, b: list, most_space: float) -> tuple[int, int, float]:
    """Output 1 once more, with plain loops straight from the raw files. Uses no project code."""
    passes = completed = 0
    expected = 0.0
    raw = C.RAW_DIR / tag
    far = lambda a, c: math.hypot(a[0] - c[0], a[1] - c[1])
    metres = lambda place: (place[0] * 0.875, place[1] * 0.85)
    for m in read_json_gz(raw / "matches.json.gz"):
        if team not in (m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]):
            continue
        photos = {f["event_uuid"]: f for f in read_json_gz(raw / "three-sixty" / f"{m['match_id']}.json.gz")}
        events = read_json_gz(raw / "events" / f"{m['match_id']}.json.gz")
        receipts = {e["id"]: metres(e["location"]) for e in events if e["type"]["name"] == "Ball Receipt*"}
        for e in events:
            if e["type"]["name"] != "Pass" or e["team"]["name"] != team or e["period"] > 4 or e["id"] not in photos:
                continue
            q = e["pass"]
            result = q.get("outcome", {}).get("name")
            if q.get("type", {}).get("name") in ("Corner", "Free Kick", "Throw-in", "Kick Off", "Goal Kick") \
                    or result in ("Unknown", "Injury Clearance", "Pass Offside") or not e.get("duration"):
                continue
            start, end = metres(e["location"]), metres(q["end_location"])
            if start == end:
                continue
            aim = next((receipts[i] for i in e.get("related_events", []) if i in receipts), None)
            meant = end if result is None or aim is None else aim
            corners = [metres(c) for c in zip(*[iter(photos[e["id"]]["visible_area"])] * 2)]

            def inside(px, py):           # on the same side of every edge of the camera view
                side = [(bx - ax) * (py - ay) - (by - ay) * (px - ax)
                        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1])]
                return all(s >= -1e-4 for s in side) or all(s <= 1e-4 for s in side)

            people = [x for x in photos[e["id"]]["freeze_frame"] if not x["actor"]]
            mates = [metres(x["location"]) for x in people if x["teammate"]]
            rivals = [metres(x["location"]) for x in people if not x["teammate"]]
            if not (inside(*start) and inside(*meant)) or not mates:
                continue
            if result is None or aim is not None:          # the team-mate nearest to the place where he was seen
                to = min(mates, key=lambda a: far(a, meant))
            else:                                          # the team-mate nearest to the line of the kick
                length = far(start, end)
                ux, uy = (end[0] - start[0]) / length, (end[1] - start[1]) / length

                def off(a):
                    along, aside = (a[0] - start[0]) * ux + (a[1] - start[1]) * uy, (a[1] - start[1]) * ux - (a[0] - start[0]) * uy
                    return math.hypot(min(along - length, 0), aside)
                to = min(mates, key=off)
            high = ["Ground Pass", "Low Pass", "High Pass"].index(q["height"]["name"])
            seconds = v["ball_time"][q["height"]["name"]][0] * max(far(start, to), 0.1) ** v["ball_time"][q["height"]["name"]][1]
            steep = math.pi / (math.sqrt(3) * v["spread"])
            own, opp = (sum(1 / (1 + math.exp(min(700, -steep * (seconds - far(a, to) / v["speed"] - react)))) for a in side)
                        for side, react in ((mates, v["react_own"]), (rivals, v["react_opp"])))
            share = min(max(own / (own + opp), 1e-6), 1 - 1e-6) if opp else 1 - 1e-6
            goal = max(math.log(35 / max(far(to, (105, 34)), 1)), 0)
            parts = (1, math.log(share / (1 - share)), goal, min((far(a, start) for a in rivals), default=most_space))
            passes, completed = passes + 1, completed + (result is None)
            expected += 1 / (1 + math.exp(-sum(x * y for x, y in zip(b[4 * high:4 * high + 4], parts))))
    return passes, completed, expected


def check_output1(v: dict, log) -> None:
    log("\nOUTPUT 1")
    teams = {tag: pd.read_csv(C.OUT_DIR / "06_output1" / f"teams_{tag}.csv").set_index("team") for tag in C.TEST_TAGS}
    wrong, gap, total = [], 0.0, 0
    for tag, t in teams.items():
        standards, most_space = load_table(f"standards_{tag}"), load_table(f"scored_{tag}").space.max()
        for team, r in t.iterrows():
            passes, completed, expected = count_by_hand(tag, team, v, list(standards[team]["beta"]), most_space)
            total, gap = total + passes, max(gap, abs(expected - r.expected))
            if (passes, completed) != (r.passes, r.completed):
                wrong.append(team)
    check(f"All {sum(map(len, teams.values()))} teams counted again by hand from the raw files", not wrong and gap < 0.02,
          f"{total:,} passes. Other number of passes or completions: {', '.join(wrong) or 'no team'}. Expected completions differ by at most {gap:.6f}", log)

    rng, luck = np.random.default_rng(C.SEED), {"all passes": [], "only under pressure": []}
    for tag in C.TEST_TAGS:
        p = load_table(f"scored_{tag}")
        for name, q in (("all passes", p), ("only under pressure", p[p.pressured == 1])):
            m = output1.add_up(q, ["match_id", "team"])
            for _ in range(300):                          # give the matches to other teams: now no team is really better
                x = m.set_axis(pd.MultiIndex.from_arrays([m.index.get_level_values(0), rng.permutation(m.index.get_level_values(1))], names=m.index.names))
                jump, df = output1.swing(x)
                t = x.groupby("team").sum()
                luck[name].append(judge(t.completed, t.expected, np.sqrt(jump * t.luck), df).by_luck_pct.to_numpy())
    for name, x in luck.items():
        false_alarms(f"Equal teams rarely get a verdict in output 1, {name}", np.concatenate(x), log)

    p = pd.concat([load_table(f"scored_{tag}") for tag in C.TEST_TAGS])
    to_goal = np.hypot(C.PITCH_LENGTH - p.receiver_x, C.PITCH_WIDTH / 2 - p.receiver_y)
    gaps = {}
    for kind, g in (("height", p.height), ("pressure", p.pressured), ("metres to the receiver", pd.cut(p.to_receiver, [0, 5, 10, 20, 30, 120])),
                    ("metres from the receiver to the goal", pd.cut(to_goal, [0, 11, 16.5, 25, 35, 120])),
                    ("direction", pd.cut((p.receiver_x - p.x) / p.to_receiver.clip(lower=0.1), [-1.1, -0.5, 0, 0.5, 1.1])),
                    ("start", pd.Series(zone(p.x, p.y), p.index)), ("team-mates in view", pd.cut(p.n_mates, [0, 4, 6, 8, 10]))):
        for k, q in p.groupby(g.astype(str)):
            gaps[f"{kind} {k}"] = (100 * (q.completed - q.expected).mean(), len(q))
    worst = max(gaps, key=lambda k: abs(gaps[k][0]))
    check("The model is fair to every kind of pass", abs(gaps[worst][0]) < 3,
          f"{len(gaps)} kinds by height, pressure, length, direction, place and players in view. Largest gap between completed and expected: "
          f"{gaps[worst][0]:+.1f} per 100 passes ({worst}, {gaps[worst][1]:,} passes)", log)

    text, ok = [], True
    for tag, t in teams.items():
        p, chance = stress.without_photos(tag)
        never = p.assign(expected=chance)[~p.kept]
        s = never.groupby("team")[["completed", "expected"]].sum()
        r, by_luck = pearsonr(s.completed / s.expected, t.score.reindex(s.index))
        ok &= r > 0 and by_luck < 0.05
        text.append(f"{label(tag)} {r:+.2f} ({len(never):,} passes)")
    check("Passes that output 1 never uses tell the same about the teams", ok,
          f"no photo or outside the camera view, judged from event data only. Correlation with output 1: {', '.join(text)}", log)
    check_home(teams[C.MAIN_TAG], log)


def check_home(teams: pd.DataFrame, log) -> None:
    """The host of Euro 2024 played every match at home. In Euro 2020 nine teams played some matches at home and
    others abroad, so there we can measure what playing at home is worth."""
    def country(tag):
        return {m["match_id"]: m["stadium"]["country"]["name"] for m in read_json_gz(C.RAW_DIR / tag / "matches.json.gz")}

    m = output1.add_up(load_table(f"scored_{C.FIT_TAG}"), ["match_id", "team"]).reset_index()
    m = m.assign(home=(m.match_id.map(country(C.FIT_TAG)) == m.team).astype(float), level=(m.completed - m.expected) / m.luck)
    low, high = smf.wls("level ~ team + home", m, weights=m.luck).fit().conf_int().loc["home"]
    p = load_table(f"scored_{C.MAIN_TAG}")
    host = next(iter(set(country(C.MAIN_TAG).values())))
    mine = p.team == host

    def if_home_helps(x):
        """Expect more from the host. Returns: how much more per 100 passes, its score and its verdict."""
        q = p.assign(expected=np.where(mine, expit(M.logit(p.expected) + x), p.expected))
        return 100 * (q.expected - p.expected)[mine].mean(), q.completed[mine].sum() / q.expected[mine].sum(), stress.rule(q, q.expected)[host]

    (least, _, _), (usual, score, verdict), (most, lowest, last) = (if_home_helps(x) for x in (low, (low + high) / 2, high))
    check(f"Playing at home does not explain the verdict of {host}", verdict == teams.verdict[host],
          f"{m.team[m.home == 1].nunique()} teams of {label(C.FIT_TAG)} played at home and abroad. At home they completed {usual:+.1f} passes per 100 (95% range {least:+.1f} to {most:+.1f}).\n"
          f"       If {host} gets the same help, it is still {verdict} ({score:.3f} instead of {teams.score[host]:.3f}). At the upper end of the range: {last} ({lowest:.3f})", log)


def false_alarms(name: str, by_luck_pct: np.ndarray, log) -> None:
    clear, any_verdict = false_verdicts(by_luck_pct)
    check(name, clear < 2 and any_verdict < 7, f"matches mixed between teams, {by_luck_pct.size:,} made-up teams: {clear:.1f}% GOOD or BAD "
          f"(should be about {C.LUCK_CLEAR}), {any_verdict:.1f}% any verdict (should be about {C.LUCK_PROBABLE})", log)


# ------------------------------------------------------------------ output 2
def links_by_hand(events: list, team: str, chance: dict) -> list[tuple]:
    """Completed open-play passes of one team in one match: passer, receiver, weight, period and clock. Plain loops."""
    links = []
    for e in events:
        if e["type"]["name"] != "Pass" or e["team"]["name"] != team or e["period"] > 4:
            continue
        q, passer = e["pass"], e["player"]["id"]
        if "outcome" in q or "recipient" not in q or q["recipient"]["id"] == passer \
                or q.get("type", {}).get("name") in ("Corner", "Free Kick", "Throw-in", "Kick Off", "Goal Kick"):
            continue
        h, m, sec = e["timestamp"].split(":")
        links.append((passer, q["recipient"]["id"], chance.get(e["id"]), e["period"], 3600 * int(h) + 60 * int(m) + float(sec)))
    known = [x[2] for x in links if x[2] is not None]
    usual = sum(known) / len(known)                        # for passes outside the camera view
    return [(a, b, usual if w is None else w, period, clock) for a, b, w, period, clock in links]


def network_by_hand(links: list) -> tuple[dict, int, int]:
    """How much of the network is left without each player (%)? Who costs most, and who is the most central one?
    Another program finds the shortest paths; the most central player lies on most of them."""
    players = sorted({x for link in links for x in link[:2]})
    strength = np.zeros((len(players), len(players)))
    for passer, receiver, w, *_ in links:
        strength[players.index(passer), players.index(receiver)] += w

    def efficiency(who):
        part = strength[np.ix_(who, who)]
        way = shortest_path(np.divide(1, part, out=np.zeros_like(part), where=part > 0), method="D")
        np.fill_diagonal(way, np.inf)
        return (1 / way).sum()

    everybody = list(range(len(players)))
    left = {players[gone]: 100 * efficiency([x for x in everybody if x != gone]) / efficiency(everybody) for gone in everybody}
    _, before = shortest_path(np.divide(1, strength, out=np.zeros_like(strength), where=strength > 0), method="D", return_predecessors=True)
    passes_through = dict.fromkeys(players, 0)
    for start in everybody:
        for end in everybody:
            step = before[start, end]
            while step >= 0 and step != start:             # walk back from the end to the start
                passes_through[players[step]] += 1
                step = before[start, step]
    return left, min(left, key=left.get), max(passes_through, key=passes_through.get)


def check_output2(raw: dict, log) -> None:
    log("\nOUTPUT 2")
    gap, other = 0.0, 0
    for tag, t in raw.items():
        chance = load_table(f"scored_{tag}").set_index("id").expected.to_dict()
        for match_id, teams in t.groupby("match_id"):
            events = read_json_gz(C.RAW_DIR / tag / "events" / f"{match_id}.json.gz")
            names = {p["player_id"]: p["player_nickname"] or p["player_name"]
                     for side in read_json_gz(C.RAW_DIR / tag / "lineups" / f"{match_id}.json.gz") for p in side["lineup"]}
            for r in teams.itertuples():
                left, key, _ = network_by_hand(links_by_hand(events, r.team, chance))
                gap, other = max(gap, abs(left[key] - r.left_pct)), other + (names[key] != r.key_player)
    check(f"All {sum(map(len, raw.values()))} passing networks built again by hand from the raw files", gap < 1e-6 and not other,
          f"{other} other key players, the share that is left differs by at most {gap:.6f} points", log)

    rng, same = np.random.default_rng(C.SEED), True
    for _, g in list(output2.links(C.MAIN_TAG).groupby(["match_id", "team"]))[:25]:
        _, where = np.unique(np.r_[g.player_id, g.recipient_id], return_inverse=True)
        passer, receiver = where[:len(g)], where[len(g):]
        for s in N.shuffle_receivers(passer, receiver, 100, rng):
            same &= (np.bincount(s, minlength=where.max() + 1) == np.bincount(receiver, minlength=where.max() + 1)).all() and (s != passer).all()
    check("Shuffled networks keep the number of passes every player makes and receives", same, "25 networks, 100 shuffles each, and nobody passes to himself", log)

    luck = []
    for t in raw.values():
        for _ in range(150):
            luck.append(output2.scores(t.assign(team=rng.permutation(t.team))).by_luck_pct.to_numpy())
    false_alarms("Equal teams rarely get a verdict in output 2", np.concatenate(luck), log)


def check_rule(v: dict, log) -> None:
    log("\nFINAL VERDICT AND SUPPORTING RESULTS")
    used = pd.read_csv(C.OUT_DIR / "08_supporting" / "A_pressure_effect.csv").set_index("tournament").difference_points
    text, ok = [], True
    for tag in C.TOURNAMENTS:
        p = stress.one_receiver_rule(tag)
        d = p.assign(pressured=M.pressured(p, v["pressure_distance"]), position=M.logit(M.positions(M.situation(p, v["ball_time"]), v)),
                     to_zone=zone(p.receiver_x, p.receiver_y), from_zone=zone(p.x, p.y), far10=p.to_receiver / 10)
        m = support.by_match(support.PRESSURE_FORMULA, smf.logit, d)
        e = m.get_margeff(at="overall", dummy=True).summary_frame().loc["pressured"]
        ok &= bool(m.mle_retvals["converged"]) and e.iloc[5] < 0 and used[label(tag)] < 0
        text.append(f"{label(tag)} {100 * e['dy/dx']:.1f} (as used {used[label(tag)]:.1f})")
    check("Pressure makes passes fail more often, also if every receiver is found in the same way", ok,
          "completed per 100 equally difficult passes, pressured minus free: " + ", ".join(text), log)
    t = pd.read_csv(C.OUT_DIR / "08_supporting" / "C_which_score_follows_results.csv").set_index("score")
    r, p = t.correlation_xg_difference, t.p_xg_difference
    check("Output 1 follows results and output 2 does not, so output 1 decides", r["output 1"] > 0 and p["output 1"] < 0.01 and (r["output 2"] <= 0 or p["output 2"] > 0.05),
          f"correlation with the expected-goals difference of {int(t.teams.iloc[0])} teams: output 1 {r['output 1']:+.2f}, output 2 {r['output 2']:+.2f}", log)
    wrong = 0
    for tag, folder in FOLDERS.items():
        both = pd.read_csv(folder / "final_verdict.csv").set_index("team")
        for n, source in ((1, "06_output1"), (2, "07_output2")):
            exact = pd.read_csv(C.OUT_DIR / source / f"teams_{tag}.csv").set_index("team").reindex(both.index)
            wrong += int((exact.score.round(3) - both[f"output_{n}"]).abs().gt(1e-9).sum() + (exact.verdict != both[f"verdict_{n}"]).sum())
        wrong += int((both.final_verdict != both.verdict_1).sum())
    check("The final table shows the same scores and verdicts as both outputs", wrong == 0, f"{wrong} differences", log)


# ------------------------------------------------------------------ research questions
def windows_by_hand(tag: str, match_id: int, grid: np.ndarray) -> dict:
    """The 10-minute windows of one match with plain loops, straight from the raw files. Uses no project code."""
    raw = C.RAW_DIR / tag
    events = [e for e in read_json_gz(raw / "events" / f"{match_id}.json.gz") if e["period"] <= 4]
    photos = {f["event_uuid"] for f in read_json_gz(raw / "three-sixty" / f"{match_id}.json.gz")}
    seconds = lambda e: sum(float(x) * y for x, y in zip(e["timestamp"].split(":"), (3600, 60, 1)))
    window = lambda e: min(int(seconds(e) / 600), 4) + 5 * (e["period"] - 1) if e["period"] <= 2 else -1
    worth = lambda place: grid[min(int(place[1] * 0.85 / 68 * 12), 11), min(int(place[0] * 0.875 / 105 * 16), 15)]
    teams = sorted({e["team"]["name"] for e in events})
    out = {(team, w): {"attempts": 0, "completed": 0, "photos": 0, "possessions": 0, "gained": 0.0} for team in teams for w in range(10)}
    attack, goals = {}, []
    for e in events:
        kind, team, number = e["type"]["name"], e["team"]["name"], e["possession"]
        if number not in attack:                           # the window in which a possession starts
            open_play = e["play_pattern"]["name"] in ("Regular Play", "From Counter", "From Keeper", "From Goal Kick", "From Throw In")
            attack[number] = (e["possession_team"]["name"], window(e) if open_play else -1)
            if attack[number] in out:
                out[attack[number]]["possessions"] += 1
        if kind == "Own Goal For" or (kind == "Shot" and e["shot"]["outcome"]["name"] == "Goal"):
            goals.append((e["period"], seconds(e), team))
        place = None
        if kind == "Pass" and e["pass"].get("type", {}).get("name") not in ("Corner", "Free Kick", "Throw-in", "Kick Off", "Goal Kick"):
            if (team, window(e)) in out:
                here = out[team, window(e)]
                here["attempts"] += 1
                here["completed"] += "outcome" not in e["pass"]
                here["photos"] += e["id"] in photos
            place = e["pass"]["end_location"] if "outcome" not in e["pass"] else None
        elif kind == "Carry":
            place = e["carry"]["end_location"]
        if place and attack[number] in out and attack[number][0] == team:
            out[attack[number]]["gained"] += worth(place) - worth(e["location"])
    for (team, w), here in out.items():
        period, start = 1 + w // 5, 600 * (w % 5)
        end = max(seconds(e) for e in events if e["period"] == period) if w % 5 == 4 else start + 600
        here["ahead"] = here["behind"] = 0.0
        moments = sorted({start, end, *(t for p, t, _ in goals if p == period and start < t < end)})
        for a, b in zip(moments, moments[1:]):
            score = sum(1 if scorer == team else -1 for p, t, scorer in goals if p < period or (p == period and t <= a))
            here["ahead"] += (b - a) / (end - start) * (score > 0)
            here["behind"] += (b - a) / (end - start) * (score < 0)
    return out


def check_questions(log) -> None:
    log("\nTHE RESEARCH QUESTIONS")
    folder = C.OUT_DIR / "10_research_questions"
    grid = pd.read_csv(C.OUT_DIR / "05_scored_passes" / "xt_grid.csv", header=None).to_numpy()
    tables = {tag: pd.read_csv(folder / f"windows_{tag}.csv") for tag in C.TOURNAMENTS}
    gap, n, other, looked = 0.0, 0, 0, 0
    for tag in C.TEST_TAGS:
        t, chance = tables[tag].set_index(W.KEYS), load_table(f"scored_{tag}").set_index("id").expected.to_dict()
        numbers = t[["attempts", "all_completed", "photos", "possessions", "net_xt", "ahead", "behind"]].astype(float).fillna(0)
        for number, match_id in enumerate(load_table(f"matches_{tag}").match_id):
            for (team, w), x in windows_by_hand(tag, match_id, grid).items():
                mine = (x["attempts"], x["completed"], x["photos"] / x["attempts"], x["possessions"], x["gained"] / max(x["possessions"], 1), x["ahead"], x["behind"])
                gap, n = max(gap, *(abs(a - b) for a, b in zip(mine, numbers.loc[(match_id, team, w)]))), n + 1
            if number % 5 == 0:                            # every fifth match: the most central player
                events = read_json_gz(C.RAW_DIR / tag / "events" / f"{match_id}.json.gz")
                for team in {k[1] for k in t.index if k[0] == match_id}:
                    links = links_by_hand(events, team, chance)
                    for w in range(10):
                        q = [x for x in links if x[3] == 1 + w // 5 and min(int(x[4] / 600), 4) == w % 5]
                        if t.all_completed[match_id, team, w] >= C.ENOUGH[0]:
                            left, _, central = network_by_hand(q)
                            looked, other = looked + 1, other + (abs(left[central] - t.retained[match_id, team, w]) > 1e-4)
    check(f"All {n:,} windows counted again by hand from the raw files", gap < 1e-4,
          f"passes, completions, photos, possessions, net xT and the score of the match differ by at most {gap:.5f}", log)
    check("Another program finds the same most central players", other <= 0.01 * looked,
          f"{looked} networks of 10 minutes, {other} with another share left (only possible if two players are equally central)", log)

    data = W.enough(pd.concat([t.assign(tournament=label(tag)) for tag, t in tables.items()], ignore_index=True))
    main = data[data.tournament == label(C.MAIN_TAG)].reset_index(drop=True)
    r = questions.effect(main, "pass_efficiency", "pressure", 0.1)
    without = np.array([questions.effect(main[main.match_id != m].reset_index(drop=True), "pass_efficiency", "pressure", 0.1)["change"] for m in main.match_id.unique()])
    se = np.sqrt((len(without) - 1) / len(without) * ((without - r["change"]) ** 2).sum())
    wide = student.isf(0.025, len(without) - 1) * se
    check("The 95% range is what comes out if every match is really left out once", abs(wide - (r["high_95"] - r["change"])) < 1e-9,
          f"pressure and pass efficiency in {label(C.MAIN_TAG)}: {r['change']:+.4f} plus or minus {wide:.4f}. Without one match the answer lies between "
          f"{without.min():+.4f} and {without.max():+.4f}", log)

    rng, hits, tries = np.random.default_rng(C.SEED), 0, 200
    for _, d in questions.each(data, together=False):
        same, pressure = pd.factorize(d.match_id.astype(str) + d.team)[0], d.pressure.to_numpy()
        place = np.argsort(same, kind="stable")
        for _ in range(tries):                             # mix the pressure between the windows of a team in a match
            mixed = np.empty(len(d))
            mixed[place] = pressure[np.lexsort((rng.random(len(d)), same))]
            hits += questions.effect(d.assign(pressure=mixed), "pass_efficiency", "pressure", 0.1)["p_value"] < 0.05
    share = 100 * hits / (3 * tries)
    check("If pressure is mixed between the windows, its effect disappears", share < 8,
          f"{3 * tries} times mixed: a clear effect in {share:.1f}% of them (should be about 5)", log)

    one, kinds = pd.read_csv(folder / "question1_pressure.csv"), pd.read_csv(folder / "question1_other_definitions.csv")
    two, three = pd.read_csv(folder / "question2_network_left.csv"), pd.read_csv(folder / "question3_resilience_and_attack.csv")
    four = pd.read_csv(folder / "question4_unseen_matches.csv").query("model == 'Model 3, proposed'")
    threat = three[three.outcome.str.startswith("net xT") & (three.equal == "same team and opponent") & three.tournament.isin([label(C.MAIN_TAG), "all three"])]
    ok = [(one[one.metric == "pass efficiency"].high_95 < 0).all() and (kinds.high_95 < 0).all(), (two.most_central_costs_more_pct > 95).all(),
          (threat.p_value > 0.05).all(), (four.mae_against_model_2_pct > -1).all()]
    check("The four answers hold in every tournament and with every definition", all(ok),
          f"pressure {'yes' if ok[0] else 'NO'}, key players {'yes' if ok[1] else 'NO'}, attack {'yes' if ok[2] else 'NO'}, models {'yes' if ok[3] else 'NO'}", log)


# ------------------------------------------------------------------ how safe are the verdicts?
def how_safe(fit: dict, v: dict, raw: dict, log) -> None:
    log("\nHOW SAFE ARE THE VERDICTS?  Every verdict again with one thing changed (this takes a few minutes)")
    for tag, folder in FOLDERS.items():
        facts, eleven = stress.more_facts(tag)
        one, opponents = stress.test_output1(tag, v, fit["geo"], fit["done"], facts)
        two = stress.test_output2(tag, raw[tag], eleven)
        opponents.to_csv(OUT / f"opponents_{tag}.csv", header=["changes_completion_odds_by_pct"], float_format="%.1f")
        final = pd.read_csv(folder / "final_verdict.csv").set_index("team")
        same, short = True, []
        for n, t in ((1, one), (2, two)):
            t.to_csv(OUT / f"tests_output{n}_{tag}.csv", index_label="team")
            same &= bool((t["as used"] == final[f"verdict_{n}"].reindex(t.index)).all())
            short.append(stress.summary(t).assign(output=n))
        short = pd.concat(short)[["output", "team", "verdict", "same_side", "AVERAGE_in"]]
        short.to_csv(folder / "how_safe_are_the_verdicts.csv", index=False)
        (folder / "how_safe_are_the_verdicts.txt").write_text(stress.report(tag, one, two, opponents) + "\n", encoding="utf-8")
        stress.figure(tag, one, two, folder / "how_safe_are_the_verdicts.png")
        log(f"\n{label(tag)}: teams with a verdict, and in how many tests they stay on the same side\n{text_table(short)}\n")
        moved = stress.changes_sides(one) + stress.changes_sides(two)
        check(f"{label(tag)}: no test moves a team from the good side to the bad side or back", same and not moved,
              f"{len(stress.TESTS_1)} tests of output 1 and {len(stress.TESTS_2)} of output 2. Teams that change sides: {', '.join(moved) or 'none'}", log)


def main():
    log = Logger(OUT / "recheck_report.txt", "PHASE 11 - RECHECK EVERYTHING")
    v = load_values("measured_values")
    p = load_table(f"passes_{C.FIT_TAG}")
    p = p[p.measure].reset_index(drop=True)
    fit = {"p": p, "geo": M.geometry(p), "done": p.completed.to_numpy(float)}
    raw = {tag: output2.by_match(tag) for tag in C.TEST_TAGS}
    check_data(v, log)
    check_values(fit, v, log)
    check_output1(v, log)
    check_output2(raw, log)
    check_rule(v, log)
    check_questions(log)
    how_safe(fit, v, raw, log)
    t = pd.DataFrame(results)
    t.to_csv(OUT / "recheck_results.csv", index=False)
    log(f"\n{(t.result == 'PASS').sum()} of {len(t)} checks passed.")
    log.close()


if __name__ == "__main__":
    main()
