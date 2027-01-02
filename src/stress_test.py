"""How safe are the verdicts? Every test works out all verdicts of a tournament again with ONE thing changed.

A verdict is safe if the team stays on the same side (good or bad) whatever we change. Phase 11 runs the
tests and writes what comes out to outputs/FINAL/how_safe_are_the_verdicts (csv, txt and png).
"""
from __future__ import annotations

import importlib
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

import config as C
from src import model as M
from src.data import nearest_to_kick
from src.utils import INK, MUTED, label, load_table, load_values, read_json_gz, savefig, text_table, zone
from src.verdict import COLORS, LEVELS, judge

output1 = importlib.import_module("06_output1_passing_under_pressure")
output2 = importlib.import_module("07_output2_network_resilience")

POINTS = dict(zip(LEVELS, (2, 1, 0, -1, -2)))
ONE_LESS = "without any one match. Shown is the weakest verdict that comes out"
TESTS_1 = {
    "slower running": "a lower running speed, the one that 1 in 10 long runs beats",
    "faster running": "a higher running speed, the one that 1 in 50 long runs beats",
    "other values": "speed, reaction times, spread and ball time measured in the other test tournament, not in Euro 2020",
    "one receiver rule": "the receiver of every pass is found in the same way (line of the kick), completed or not",
    "no balls out": "passes that went out of play are left out",
    "Euro 2020 model": "the pass model learns from the teams of Euro 2020, not from the other teams of this tournament",
    "machine learning": "machine learning instead of the formula",
    "more facts": "the model also knows how many passes came before in the attack, how the attack began, the score, and "
                  "whether the pass is a cross, a cut-back or a through ball",
    "opponents": "corrected for how hard each opponent makes passing",
    "no photos": "no 360 photos at all: every open-play pass counts, also those outside the camera view",
    "one match less": ONE_LESS,
}
TESTS_2 = {
    "other shuffles": "other random numbers for the shuffled networks",
    "plain count": "every pass counts 1, not its completion chance",
    "starting eleven": "only passes between players of the starting eleven",
    "own shuffles only": "compared with its own shuffled networks, not with the other teams",
    "one match less": ONE_LESS,
}


# ------------------------------------------------------------------ helpers
def rule(p: pd.DataFrame, expected) -> pd.Series:
    """The verdict rule of output 1, for any expectation (the small uncertainty of the standard itself is left out)."""
    m = output1.add_up(p.assign(expected=expected), ["match_id", "team"])
    (jump, df), t = output1.swing(m), m.groupby("team").sum()
    return judge(t.completed, t.expected, np.sqrt(jump * t.luck), df).set_index(t.index).verdict


def formula(p: pd.DataFrame, v: dict) -> np.ndarray:
    """The columns of the pass model, worked out with the values v."""
    return M.inputs(p, M.positions(M.situation(p, v["ball_time"]), v), M.space(p))


def like_others(X: np.ndarray, p: pd.DataFrame) -> np.ndarray:
    """Chance of every pass, learned from the passes of all OTHER teams."""
    y, team, out = p.completed.to_numpy(float), p.team.to_numpy(), np.empty(len(p))
    for name in np.unique(team):
        mine = team == name
        out[mine] = expit(X[mine] @ M.fit_logistic(X[~mine], y[~mine]))
    return out


def one_receiver_rule(tag: str) -> pd.DataFrame:
    """Every pass that can be judged, with the team-mate closest to the line of the kick as its receiver.
    The project uses this rule only where the receiver is not known. Here nothing depends on the result."""
    p = load_table(f"passes_{tag}")
    p = p[p.open_play & ~p.outcome.isin(C.NOT_JUDGEABLE) & p.has_photo.eq(True) & p.ball_in_view & (p.n_mates >= 1)
          & (p.length > 0) & (p.travel_time > 0)].reset_index(drop=True)
    place = np.array([m[nearest_to_kick(m, np.array(start), np.array(end))] for m, start, end in
                      zip(p.mates, p[["x", "y"]].to_numpy(), p[["end_x", "end_y"]].to_numpy())])
    return p.assign(receiver_x=place[:, 0], receiver_y=place[:, 1], to_receiver=np.hypot(place[:, 0] - p.x, place[:, 1] - p.y))


def without_photos(tag: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Every open-play pass and its chance, from event data only: length, direction, place, height and StatsBomb's pressure tag."""
    p = load_table(f"passes_{tag}").drop(columns=["mates", "rivals", "mates_moved", "rivals_moved"])
    p = p[p.open_play & ~p.outcome.isin(C.NOT_JUDGEABLE) & (p.length > 0)].reset_index(drop=True)
    known = (p.completed == 0) & p.aim_x.notna()                 # failed, but the intended receiver is recorded
    to_x, to_y = np.where(known, p.aim_x, p.end_x), np.where(known, p.aim_y, p.end_y)
    far, to, start = np.maximum(np.hypot(to_x - p.x, to_y - p.y), 1), zone(to_x, to_y), zone(p.x, p.y)
    parts = np.column_stack([np.ones(len(p)), np.log(far), far / 10, (to_x - p.x) / 10, np.abs(to_y - C.PITCH_WIDTH / 2) / 10, p.under_pressure,
                             to == "box", to == "final third", start == "own third", start == "final third"]).astype(float)
    return p, like_others(np.column_stack([parts * p.height.eq(h).to_numpy(float)[:, None] for h in M.HEIGHTS]), p)


def more_facts(tag: str) -> tuple[pd.DataFrame, dict]:
    """What StatsBomb records about every pass and the model does not use; and the starting elevens."""
    rows, eleven = [], {}
    for match_id in load_table(f"matches_{tag}").match_id:
        goals, before = {}, {}
        for e in read_json_gz(C.RAW_DIR / tag / "events" / f"{match_id}.json.gz"):
            team, kind = e["team"]["name"], e["type"]["name"]
            if kind == "Starting XI":
                eleven[match_id, team] = {x["player"]["id"] for x in e["tactics"]["lineup"]}
            elif kind == "Pass" and e["period"] <= 4:
                q, attack = e["pass"], (e["possession"], team)
                lead = goals.get(team, 0) - sum(n for t, n in goals.items() if t != team)
                special = [name for name, yes in (("cross", q.get("cross")), ("cut-back", q.get("cut_back")),
                                                  ("through ball", (q.get("technique") or {}).get("name") == "Through Ball")) if yes]
                rows.append({"id": e["id"], "before": before.get(attack, 0), "began": e["play_pattern"]["name"],
                             "score": "level" if lead == 0 else "ahead" if lead > 0 else "behind", "kind": special[0] if special else "normal"})
                before[attack] = before.get(attack, 0) + 1
            elif kind == "Own Goal For" or (kind == "Shot" and e["shot"]["outcome"]["name"] == "Goal"):
                goals[team] = goals.get(team, 0) + 1
    return pd.DataFrame(rows), eleven


def against_opponents(p: pd.DataFrame, expected) -> tuple[pd.Series, pd.Series]:
    """A team's result in a match = its own level + the effect of the opponent + luck. All are worked out together
    from all matches (a mixed model fitted by REML). Returns the verdicts on the teams' own levels, and how much
    each opponent changes the odds that a pass is completed (%)."""
    m = output1.add_up(p.assign(expected=expected), ["match_id", "team"]).reset_index()
    rival = m.merge(m[["match_id", "team"]], on="match_id", suffixes=("", "_2")).query("team != team_2").team_2.to_numpy()
    names = np.sort(m.team.unique())
    own, other = (np.equal.outer(x, names).astype(float) for x in (m.team.to_numpy(), rival))
    y, w = ((m.completed - m.expected) / m.luck).to_numpy(), m.luck.to_numpy()

    def solve(opponents, luck):
        inverse = np.linalg.inv(np.diag(luck / w) + opponents * other @ other.T)
        cov = np.linalg.inv(own.T @ inverse @ own)
        level = cov @ own.T @ inverse @ y
        return inverse, cov, level, y - own @ level

    def reml(x):
        inverse, cov, _, rest = solve(*np.exp(x))
        return -np.linalg.slogdet(inverse)[1] - np.linalg.slogdet(cov)[1] + rest @ inverse @ rest

    start = [np.log(0.01), 0.0]                                   # small differences between opponents, luck of single passes
    opponents, luck = np.exp(minimize(reml, start, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-6}).x)
    inverse, cov, level, rest = solve(opponents, luck)
    n = len(names)
    minus_others = np.eye(n) - (1 - np.eye(n)) / (n - 1)          # a team's level minus the average of the other teams
    sd = np.sqrt(np.diag(minus_others @ cov @ minus_others.T))
    verdict = judge(1 + minus_others @ level, np.ones(n), sd, len(m) - n).verdict.set_axis(pd.Index(names, name="team"))
    return verdict, pd.Series(100 * np.expm1(opponents * other.T @ inverse @ rest), pd.Index(names, name="opponent")).sort_values()


def weakest(used: pd.Series, runs: dict, played: pd.DataFrame) -> pd.Series:
    """runs: match left out -> all verdicts. For every team, the verdict closest to AVERAGE or on the other side."""
    out = {}
    for team, verdict in used.items():
        seen = [runs[m][team] for m in played.match_id[played.team == team]]
        side = np.sign(POINTS[verdict])
        out[team] = min(seen, key=lambda s: POINTS[s] * side if side else abs(POINTS[s]))
    return pd.Series(out)


# ------------------------------------------------------------------ the tests
def test_output1(tag: str, v: dict, geo: dict, done: np.ndarray, facts: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """One row per team, one column per test. geo, done: the passes of Euro 2020 that gave the reaction times.
    Also returns how hard each opponent is."""
    p = load_table(f"passes_{tag}")
    p = p[p.kept].reset_index(drop=True)
    y, X = p.completed.to_numpy(float), formula(p, v)
    expected = like_others(X, p)
    t = {"as used": rule(p, expected)}

    def with_rule(q, values=v):
        return rule(q, like_others(formula(q, values), q))

    runs = load_table(f"runs_{C.FIT_TAG}")
    for name, percentile in (("slower running", 90), ("faster running", 98)):
        speed = M.top_speed(runs, percentile)                     # the reaction times belong to the speed: measure them again
        t[name] = with_rule(p, {**v, "speed": speed, **M.fit_reaction(geo, done, speed, start=[v["react_own"], v["react_opp"], v["spread"]], tol=1e-4)})
    t["other values"] = with_rule(p, v["same_in_other_tournaments"][next(x for x in C.TEST_TAGS if x != tag)])
    t["one receiver rule"] = with_rule(one_receiver_rule(tag))
    t["no balls out"] = with_rule(p[p.outcome != C.OUT_OF_PLAY].reset_index(drop=True))

    euro2020 = X @ np.array(list(load_values("pass_model")["coefficients"].values()))
    t["Euro 2020 model"] = rule(p, expit(euro2020 + brentq(lambda a: expit(euro2020 + a).sum() - y.sum(), -3, 3)))    # 1.00 stays the average
    features = np.column_stack([M.positions(M.situation(p, v["ball_time"]), v), M.space(p), p[["x", "y", "receiver_x", "receiver_y", "to_receiver"]],
                                p.height.eq("High Pass"), p.height.eq("Low Pass")]).astype(float)
    learned = np.empty(len(p))
    for train, test in GroupKFold(8).split(features, y, p.team):  # never trained on the team it judges
        learned[test] = HistGradientBoostingClassifier(random_state=C.SEED).fit(features[train], y[train]).predict_proba(features[test])[:, 1]
    t["machine learning"] = rule(p, learned)

    f = p[["id"]].merge(facts, on="id")
    extra = [np.log1p(f.before)]
    for column in ("began", "score", "kind"):                     # each kind with at least 100 passes, against the most common one
        n = f[column].value_counts()
        extra += [f[column].eq(k) for k in n.index[1:] if n[k] >= 100]
    t["more facts"] = rule(p, like_others(np.column_stack([X, *extra]).astype(float), p))
    t["opponents"], opponents = against_opponents(p, expected)
    t["no photos"] = rule(*without_photos(tag))
    t["one match less"] = weakest(t["as used"], {m: rule(p[p.match_id != m], expected[p.match_id != m]) for m in p.match_id.unique()},
                                  p[["match_id", "team"]].drop_duplicates())
    return pd.DataFrame(t)[["as used", *TESTS_1]], opponents


def test_output2(tag: str, raw: pd.DataFrame, eleven: dict) -> pd.DataFrame:
    """raw = every team in every match next to its shuffled networks (phase 7)."""
    def verdicts(t):
        return output2.scores(t).set_index("team").verdict

    def again(links, seed=C.SEED):
        t = pd.DataFrame([{"match_id": m, "team": team, **output2.one_match(g, [seed, int(m), i])}
                          for i, ((m, team), g) in enumerate(links.groupby(["match_id", "team"]))])
        return verdicts(t.assign(ratio=t.left_pct / t.shuffled_pct))

    links, used = output2.links(tag), verdicts(raw)
    started = [{a, b} <= eleven[m, team] for m, team, a, b in zip(links.match_id, links.team, links.player_id, links.recipient_id)]
    jump, df = output2.swing(raw)
    own = raw.groupby("team").ratio.agg(["mean", "size"])
    return pd.DataFrame({
        "as used": used, "other shuffles": again(links, C.SEED + 1), "plain count": again(links.assign(weight=1.0)),
        "starting eleven": again(links[started]),
        "own shuffles only": judge(own["mean"], 1.0, jump / np.sqrt(own["size"]), df).verdict.set_axis(own.index),
        "one match less": weakest(used, {m: verdicts(raw[raw.match_id != m]) for m in raw.match_id.unique()}, raw[["match_id", "team"]])})


# ------------------------------------------------------------------ what comes out
def changes_sides(t: pd.DataFrame) -> list[str]:
    """Teams that are on the good side in one column and on the bad side in another."""
    points = t.map(POINTS.get)
    return list(t.index[(points > 0).any(axis=1) & (points < 0).any(axis=1)])


def summary(t: pd.DataFrame) -> pd.DataFrame:
    """Teams with a verdict: in how many tests do they stay on the same side, and where do they become AVERAGE?"""
    points = t.map(POINTS.get)
    rows = []
    for team in points["as used"].sort_values(ascending=False, kind="stable").index:
        side, tests = np.sign(points.loc[team, "as used"]), np.sign(points.loc[team].drop("as used"))
        if side:
            rows.append({"team": team, "verdict": t.loc[team, "as used"], "same_side": f"{int((tests == side).sum())} of {len(tests)}",
                         "AVERAGE_in": ", ".join(tests.index[tests != side])})
    return pd.DataFrame(rows, columns=["team", "verdict", "same_side", "AVERAGE_in"])


def sometimes(t: pd.DataFrame) -> str:
    """Teams that are AVERAGE as used but get a verdict in some tests."""
    points = t[t["as used"] == "AVERAGE"].map(POINTS.get)
    text = []
    for side, name in ((1, "good"), (-1, "bad")):
        n = (np.sign(points) == side).sum(axis=1).sort_values(ascending=False, kind="stable")
        text.append(f"{name} side: " + (", ".join(f"{team}~{k}" for team, k in n[n > 0].items()) or "none"))
    return "; ".join(text)


def report(tag: str, one: pd.DataFrame, two: pd.DataFrame, opponents: pd.Series) -> str:
    def paragraph(text, start="  ", later="  "):                  # ~ = a space where the line must not break
        return [x.replace("~", " ") for x in textwrap.wrap(text, 100, initial_indent=start, subsequent_indent=later)]

    lines = [f"HOW SAFE ARE THE VERDICTS? {label(tag).upper()}", "=" * 78,
             "Every verdict was worked out again with one thing changed. A verdict is safe if the team stays on the",
             "same side (good or bad) in every test.", ""]
    for number, t, tests in ((1, one, TESTS_1), (2, two, TESTS_2)):
        lines += [f"OUTPUT {number}, {len(tests)} tests", *("  " + x for x in text_table(summary(t)).split("\n")), "",
                  *paragraph(f"Teams that change sides: {', '.join(changes_sides(t)) or 'none'}."),
                  *paragraph(f"AVERAGE teams that get a verdict in some tests, and in how many: {sometimes(t)}."), "", "  What each test changes:"]
        for name, text in tests.items():
            lines += paragraph(text, f"    {name:<19}", " " * 23)
        lines.append("")
    hard, easy = (", ".join(f"{k}~{v:+.0f}%" for k, v in x.items()) for x in (opponents.head(3), opponents.iloc[::-1].head(3)))
    lines += ["OPPONENTS", *paragraph(f"How much an opponent changes the odds that a pass is completed: hardest {hard}; easiest {easy}.")]
    return "\n".join(lines)


def figure(tag: str, one: pd.DataFrame, two: pd.DataFrame, path) -> None:
    """One row per team with a verdict, one column per test. Everything is placed in inches, so all rows look the same."""
    wide, high, left, top = 1.02, 0.4, 1.15, 0.85
    blocks = [(f"Output {n}. {name}", t.loc[summary(t).team], summary(t).same_side) for n, name, t in
              ((1, "Passing under pressure", one), (2, "Network resilience", two)) if (t["as used"] != "AVERAGE").any()]
    width, height = left + wide * (len(one.columns) + 1.1), sum(top + high * len(t) + 0.3 for _, t, _ in blocks)
    fig, ax = plt.subplots(figsize=(width, height + 0.5))
    y = 0.0
    for title, t, same in blocks:
        place = [left + wide * (j + (0.15 if j else 0)) for j in range(len(t.columns) + 1)]        # a gap after "as used"
        ax.text(left, y + 0.2, title, fontsize=11, va="center")
        y += top
        for x, name in zip(place, [*t.columns, "same side"]):
            ax.text(x + wide / 2, y - 0.1, textwrap.fill(name, 12), ha="center", va="baseline", fontsize=8.5, color=MUTED, linespacing=1.1)
        for team, count in zip(t.index, same):
            ax.text(left - 0.1, y + high / 2, team, ha="right", va="center")
            for x, test in zip(place, t.columns):
                verdict = t.loc[team, test]
                ax.add_patch(Rectangle((x + 0.02, y + 0.025), wide - 0.04, high - 0.05, color=COLORS[verdict], lw=0))
                ax.text(x + wide / 2, y + high / 2, verdict.replace("PROBABLY", "PROB."), ha="center", va="center", fontsize=7.2,
                        color="white" if verdict in ("GOOD", "BAD") else INK, fontweight="bold" if test == "as used" else "normal")
            ax.text(place[-1] + wide / 2, y + high / 2, count, ha="center", va="center", fontsize=9)
            y += high
        y += 0.3
    ax.text(left, y, "What each column changes is explained in how_safe_are_the_verdicts.txt", fontsize=8.5, color=MUTED, va="center")
    ax.set_xlim(0, width)
    ax.set_ylim(height + 0.2, 0)
    ax.axis("off")
    ax.set_title(f"How safe are the verdicts? {label(tag)}, every column changes one thing", fontsize=12.5)
    savefig(fig, path)
