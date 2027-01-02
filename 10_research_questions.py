"""
PHASE 10 - THE FOUR RESEARCH QUESTIONS OF THE PROPOSAL.

  1. Pressure and efficiency. How do pass efficiency, xT over expected, decision value and retained efficiency
     differ between high- and low-pressure windows?
  2. Key players. How much of the passing network is left without the most central player, and without a random
     player? Which players cost most?
  3. Resilience and attack. Does more retained efficiency go together with more threat and better passing?
  4. Model comparison. Do decision value and retained efficiency improve the estimate of net xT in matches that
     the model has never seen?

The unit is a 10-minute window of one team (src/windows.py). A window is compared with other windows of the same
team and of the same opponent, at the same score, time of the match and number of passes. So strong and weak
opponents are accounted for. Euro 2024 is the main tournament; the other two show whether an answer holds.

Results: outputs/10_research_questions/ and outputs/FINAL/answers_to_the_research_questions (txt, png)
"""
from __future__ import annotations

import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student

import config as C
from src import model as M
from src import windows as W
from src.utils import (BLUE, GREY, INK, MUTED, TAG_COLOR, Logger, correlation_outputs, label, load_table, load_values,
                       phase_dir, savefig, text_table)

OUT = phase_dir("10_research_questions")
output1 = importlib.import_module("06_output1_passing_under_pressure")
output2 = importlib.import_module("07_output2_network_resilience")

# column: (name, the number it is multiplied with in the tables)
METRICS = {"pass_efficiency": ("pass efficiency", 1), "xt_over_expected": ("xT over expected, per 100 possessions", 100),
           "decision_value": ("decision value, per 100 passes", 100), "retained": ("retained efficiency, %", 1)}
OUTCOMES = {"net_xt": ("net xT, per 100 possessions", 100), "pass_efficiency": METRICS["pass_efficiency"],
            "xt_over_expected": METRICS["xt_over_expected"]}
MAIN, ALL = label(C.MAIN_TAG), "all three"
CONTEXT = ["pressure", "ahead", "behind", "window", "attempts"]
NETWORK = [*CONTEXT, "density", "efficiency"]
ONE, TWO, THREE, ENDED = "Model 1, match context", "Model 2, standard network", "Model 3, proposed", "Model 3, passes valued where they ended"
MODELS = {"average of the other matches": [], ONE: CONTEXT, TWO: NETWORK, THREE: [*NETWORK, "decision_value", "retained"],
          "Model 2 + retained efficiency": [*NETWORK, "retained"], "Model 2 + decision value": [*NETWORK, "decision_value"],
          ENDED: [*NETWORK, "decision_value_end", "retained"]}


# ------------------------------------------------------------------ data and method
def each(data: pd.DataFrame, together: bool = True):
    """The tournaments one by one, the main one first, and then all windows together."""
    for name in dict.fromkeys([MAIN, *map(label, C.TEST_TAGS), *map(label, C.TOURNAMENTS)]):
        yield name, data[data.tournament == name].reset_index(drop=True)
    if together:
        yield ALL, data


def effect(d: pd.DataFrame, y: str, x: str, step: float = 1, factor: float = 1, also: tuple = (), same: tuple = ("team", "opponent")) -> dict:
    """How much does y change when x goes up by `step`, everything else being equal?

    Everything else = the team, the opponent, the time of the match, being ahead or behind, the number of passes
    (separately in every tournament) and the columns in `also`. All of it is first taken out of x and of y. Then the
    rest of y is compared with the rest of x. The 95% range comes from leaving out every match in turn: how much does
    the answer move? (So windows of one match may be alike.)"""
    columns = []
    for name in d.tournament.unique():
        here = (d.tournament == name).to_numpy(float)
        columns += [here, *(here * d[c].to_numpy(float) for c in ("ahead", "behind", "attempts", *also))]
        columns += [here * (d.window == w).to_numpy(float) for w in range(1, 10)]
        columns += [here * (d[c] == k).to_numpy(float) for c in same for k in d.loc[here == 1, c].unique()]
    U, size, _ = np.linalg.svd(np.column_stack(columns), full_matrices=False)
    U = U[:, size > size[0] * 1e-10]
    rest_x, rest_y = (v - U @ (U.T @ v) for v in (d[x].to_numpy(float) / step, factor * d[y].to_numpy(float)))
    change = rest_x @ rest_y / (rest_x @ rest_x)
    left = rest_y - change * rest_x
    U = np.column_stack([U, rest_x / np.sqrt(rest_x @ rest_x)])
    moves = []
    for i in d.groupby(["tournament", "match_id"]).indices.values():               # exact formula, without fitting again
        weight = np.linalg.pinv(np.eye(len(i)) - U[i] @ U[i].T, rcond=1e-8)
        moves.append(rest_x[i] @ weight @ left[i] / (rest_x @ rest_x))
    n = len(moves)
    se = np.sqrt((n - 1) / n * np.sum(np.square(moves)))
    wide = student.isf(0.025, n - 1) * se
    return {"change": change, "low_95": change - wide, "high_95": change + wide, "p_value": 2 * student.sf(abs(change / se), n - 1)}


# ------------------------------------------------------------------ 0
def pass_model(log) -> pd.DataFrame:
    """Is the pass model right on average, and how large is its error in tournaments it has never seen?"""
    beta, rows = np.array(list(load_values("pass_model")["coefficients"].values())), []
    for tag in C.TOURNAMENTS:
        p = load_table(f"scored_{tag}")
        q, done = expit(M.inputs(p, p.p_positions, p.space) @ beta), p.completed.to_numpy(float)
        rows.append({"tournament": label(tag), "passes": len(p), "completed_pct": 100 * done.mean(), "expected_pct": 100 * q.mean(),
                     "brier": M.brier(q, done), "right_side_of_50_pct": 100 * ((q > 0.5) == done).mean(),
                     "expected_if_completed_pct": 100 * q[done == 1].mean(), "expected_if_failed_pct": 100 * q[done == 0].mean()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "pass_model.csv", index=False, float_format="%.4f")
    log(f"\n0. THE PASS MODEL, fitted on {label(C.FIT_TAG)}\n" + text_table(t, 3))
    return t


# ------------------------------------------------------------------ 1
def rated(tag: str, d: pd.DataFrame) -> pd.DataFrame:
    """Is a window good or bad? As in the proposal, its passes are drawn again many times. Good = 95% of the draws
    lie above the cut-off (1 for pass efficiency, 0 for the two others). Bad = below."""
    p = load_table(f"scored_{tag}")
    p = p.assign(window=W.window_of(p.period, p.clock), over=(p.completed - p.if_free) * (p.xt_end - p.xt_start))
    passes, rng, rows = dict(list(p.groupby(W.KEYS))), np.random.default_rng(C.SEED), []
    for key in d[W.KEYS].itertuples(index=False, name=None):
        g = passes[key]
        draw = rng.integers(0, len(g), (C.N_BOOTSTRAP, len(g)))
        done, free, over, choice = (g[c].to_numpy(float)[draw] for c in ("completed", "if_free", "over", "choice"))
        above = {"pass_efficiency": done.sum(1) / free.sum(1) - 1, "xt_over_expected": over.sum(1), "decision_value": choice.mean(1)}
        rows.append({k: "good" if np.percentile(v, 2.5) > 0 else "bad" if np.percentile(v, 97.5) < 0 else "not clear" for k, v in above.items()})
    return pd.DataFrame(rows, index=d.index)


def question1(data: pd.DataFrame, others: dict, log) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for key, (name, factor) in METRICS.items():
        for where, d in each(data):
            high = d.high == 1
            rows.append({"metric": name, "tournament": where, "low_windows": int((~high).sum()), "high_windows": int(high.sum()),
                         "average_low": factor * d[key][~high].mean(), "average_high": factor * d[key][high].mean(),
                         **effect(d, key, "pressure", 0.1, factor),
                         **{f"high_{k}": v for k, v in effect(d, key, "high", 1, factor).items()}})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "question1_pressure.csv", index=False, float_format="%.5f")
    log("\n1. PRESSURE AND EFFICIENCY\n   low, high: windows with at most half, and with more than half of the passes under pressure.\n"
        "   change: if 10 more of 100 passes are under pressure, everything else equal.")
    log(text_table(t[["metric", "tournament", "average_low", "average_high", "change", "low_95", "high_95", "p_value"]], 4))
    log("\n   The change from low to high pressure, everything else equal:")
    log(text_table(t[["metric", "tournament", "low_windows", "high_windows", "high_change", "high_low_95", "high_high_95", "high_p_value"]], 4))

    other = pd.DataFrame([{"definition": name, "windows": len(d), **effect(d, "pass_efficiency", x, 0.1, same=same)} for name, (d, x, same) in others.items()])
    other.to_csv(OUT / "question1_other_definitions.csv", index=False, float_format="%.5f")
    log("\n   The change of pass efficiency with other definitions (all three tournaments):\n" + text_table(other, 4))

    rows = []
    for tag in C.TEST_TAGS:
        d = data[data.tournament == label(tag)]
        r = rated(tag, d)
        rows += [{"tournament": label(tag), "metric": METRICS[k][0].split(",")[0], "pressure": "high" if high else "low", "windows": int((d.high == high).sum()),
                  **{f"{x}_pct": 100 * (r[k][d.high == high] == x).mean() for x in ("good", "bad", "not clear")}} for k in r for high in (0, 1)]
    good = pd.DataFrame(rows)
    good.to_csv(OUT / "question1_windows_rated_good.csv", index=False, float_format="%.1f")
    log("\n   Windows that are clearly good or bad:\n" + text_table(good, 1))
    return t, other, good


# ------------------------------------------------------------------ 2
def question2(data: pd.DataFrame, losses: dict, stories: dict, log) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = pd.DataFrame([{"tournament": where, "windows": len(d), "random": d.retained_random.mean(), "most_central": d.retained.mean(),
                       "two_random": d.retained_two_random.mean(), "two_most_central": d.retained_two.mean(),
                       "most_central_costs_more_pct": 100 * (d.retained < d.retained_random).mean()} for where, d in each(data)])
    t.to_csv(OUT / "question2_network_left.csv", index=False, float_format="%.2f")
    log("\n2. KEY PLAYERS\n   % of the passing network that is left when one or two players are taken out:\n" + text_table(t, 1))

    tables = {}
    for tag in C.TOURNAMENTS:
        p = load_table(f"scored_{tag}")
        jump = output1.swing(output1.add_up(p, ["match_id", "team"]))[0]
        g = p.assign(luck=p.expected * (1 - p.expected), over=(p.completed - p.expected) * (p.xt_end - p.xt_start)).groupby("player_id").agg(
            passes=("completed", "size"), completed=("completed", "sum"), expected=("expected", "sum"), luck=("luck", "sum"),
            over=("over", "sum"), choice=("choice", "mean"))
        cost = losses[tag].merge(data.loc[data.tournament == label(tag), W.KEYS], on=W.KEYS).groupby("player_id").agg(
            windows=("loss", "size"), network_loss_pct=("loss", "mean"), most_central_in=("most_central", "sum"))
        x = W.minutes(tag, stories[tag]).merge(g, on="player_id").merge(cost, on="player_id")
        x = x[(x.minutes >= C.MIN_PLAYER_MINUTES) & (x.windows >= C.MIN_PLAYER_MINUTES / 20)]
        x = x.assign(score=x.completed / x.expected, luck_95=1.96 * np.sqrt(jump * x.luck) / x.expected, decision_value_per_100=100 * x.choice,
                     extra_completed_per_90=90 * (x.completed - x.expected) / x.minutes, xt_over_expected_per_90=90 * x.over / x.minutes)
        tables[tag] = x.sort_values("network_loss_pct", ascending=False, ignore_index=True)[[
            "player", "team", "position", "minutes", "windows", "network_loss_pct", "most_central_in", "passes", "score", "luck_95",
            "extra_completed_per_90", "xt_over_expected_per_90", "decision_value_per_100"]]
        tables[tag].to_csv(OUT / f"question2_players_{tag}.csv", index=False, float_format="%.4f")
    top = tables[C.MAIN_TAG].head(10)[["player", "team", "position", "windows", "network_loss_pct", "most_central_in"]]
    log(f"\n   The players whose loss costs the network most, {MAIN} (at least {C.MIN_PLAYER_MINUTES} minutes, average over their windows):\n" + text_table(top, 1))
    return t, top


# ------------------------------------------------------------------ 3
def question3(data: pd.DataFrame, log) -> pd.DataFrame:
    rows = []
    for key, (name, factor) in OUTCOMES.items():
        for where, d in each(data):
            for same in (("team", "opponent"), ("team",), ()):
                rows.append({"outcome": name, "tournament": where, "windows": len(d), "equal": "same " + " and ".join(same) if same else "only the situation",
                             "average": factor * d[key].mean(), **effect(d, key, "retained", 10, factor, also=("pressure",), same=same)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "question3_resilience_and_attack.csv", index=False, float_format="%.5f")
    log("\n3. RESILIENCE AND ATTACK\n   change: if 10 points more of the network are left without the most central player, everything else equal.")
    log(text_table(t[t.equal == "same team and opponent"].drop(columns="equal"), 4))
    log("\n   Net xT, if teams and opponents are not taken into account:")
    log(text_table(t[(t.outcome == OUTCOMES["net_xt"][0]) & (t.equal != "same team and opponent")].drop(columns="outcome"), 4))
    return t


# ------------------------------------------------------------------ 4
def predict(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Net xT per 100 possessions by linear regression, fitted on one set of windows and used on another one."""
    X, Z = (np.column_stack([np.ones(len(d)), d[columns].to_numpy(float)]) for d in (train, test))
    return 100 * Z @ np.linalg.lstsq(X, train.net_xt.to_numpy(float), rcond=None)[0]


def question4(data: pd.DataFrame, log) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for where, d in each(data, together=False):
        rng, matches, folds = np.random.default_rng(C.SEED), d.match_id.unique(), []
        for _ in range(C.CV_REPEATS):
            for group in np.array_split(rng.permutation(matches), C.CV_FOLDS):     # all windows of a match stay together
                new = d.match_id.isin(group)
                folds.append({name: np.abs(100 * d.net_xt[new] - predict(d[~new], d[new], c)).mean() for name, c in MODELS.items()}
                             | {f"{name} (rmse)": np.sqrt(((100 * d.net_xt[new] - predict(d[~new], d[new], c)) ** 2).mean()) for name, c in MODELS.items()})
        f = pd.DataFrame(folds)
        rows += [{"tournament": where, "model": name, "mae": f[name].mean(), "rmse": f[f"{name} (rmse)"].mean(),
                  "mae_against_model_2_pct": 100 * (f[name].mean() / f[TWO].mean() - 1),
                  "rmse_against_model_2_pct": 100 * (f[f"{name} (rmse)"].mean() / f[f"{TWO} (rmse)"].mean() - 1),
                  "better_than_model_2_pct_of_groups": 100 * (f[name] < f[TWO]).mean()} for name in MODELS]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "question4_unseen_matches.csv", index=False, float_format="%.4f")
    log(f"\n4. MODEL COMPARISON\n   Error of the estimated net xT per 100 possessions in matches the model has not seen ({C.CV_REPEATS} x {C.CV_FOLDS} groups of matches):")
    log(text_table(t, 3))

    rows = []
    for a, train in each(data, together=False):
        for b, test in each(data, together=False):
            if a != b:
                mae = {name: np.abs(100 * test.net_xt - predict(train, test, MODELS[name])).mean() for name in (ONE, TWO, THREE)}
                rows.append({"fitted_on": a, "tested_on": b, **mae, "model_3_against_model_2_pct": 100 * (mae[THREE] / mae[TWO] - 1)})
    other = pd.DataFrame(rows)
    other.to_csv(OUT / "question4_other_tournament.csv", index=False, float_format="%.4f")
    log("\n   The same error if the model is fitted on one tournament and tested on another one:\n" + text_table(other, 3))
    return t, other


# ------------------------------------------------------------------ figure
def figure(data: pd.DataFrame, two: pd.DataFrame, three: pd.DataFrame, four: pd.DataFrame, path) -> None:
    colors = {label(t): c for t, c in TAG_COLOR.items()}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))

    ax = axes[0, 0]
    for i, (where, d) in enumerate(each(data, together=False)):
        g = d.groupby(pd.cut(d.pressure, [0, 0.2, 0.3, 0.4, 0.5, 0.6, 1], include_lowest=True), observed=True).agg(
            x=("pressure", "mean"), y=("pass_efficiency", "mean"), se=("pass_efficiency", "sem"))
        ax.errorbar(100 * g.x + 0.8 * (i - 1), g.y, 1.96 * g.se, marker="o", ms=7, mec="white", color=colors[where], elinewidth=1.2, label=where)
    ax.grid(axis="y")
    ax.set_xlabel("% of a window's passes that are under pressure")
    ax.set_ylabel("pass efficiency (average, 95% range)")
    ax.set_title("1. More pressure, lower pass efficiency")
    ax.legend(loc="lower left")

    ax, r = axes[0, 1], two.set_index("tournament").loc[MAIN]
    for x, pair in enumerate((("random", "most_central"), ("two_random", "two_most_central"))):
        for move, column, color, name in zip((-0.2, 0.2), pair, (GREY, BLUE), ("random", "most central")):
            ax.bar(x + move, r[column], 0.38, color=color, label=name if x == 0 else None)
            ax.text(x + move, r[column] + 1.5, f"{r[column]:.1f}%", ha="center")
    ax.set_xticks((0, 1), ("without one player", "without two players"))
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of the passing network that is left")
    ax.set_title(f"2. The most central player costs most ({MAIN})")
    ax.legend(loc="upper right")

    ax = axes[1, 0]
    q = three[(three.outcome == OUTCOMES["net_xt"][0]) & (three.equal == "same team and opponent")].iloc[::-1].reset_index(drop=True)
    ax.axvline(0, color=MUTED, ls=(0, (6, 4)), lw=1.5)
    for i, x in q.iterrows():
        ax.plot([x.low_95, x.high_95], [i, i], color=colors.get(x.tournament, INK))
        ax.plot(x.change, i, "o", ms=9, mec="white", mew=1.5, color=colors.get(x.tournament, INK))
    ax.set_yticks(range(len(q)), q.tournament)
    ax.set_ylim(-0.6, len(q) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.set_xlabel(f"change of net xT per 100 possessions if 10 points more of the\nnetwork are left (95% range). The average is {q.average.iloc[-1]:.1f}")
    ax.set_title("3. A resilient network does not clearly bring more threat")

    ax, names = axes[1, 1], (ENDED, THREE, ONE)
    ax.axvline(0, color=MUTED, ls=(0, (6, 4)), lw=1.5)
    for i, name in enumerate(names):
        for j, (where, _) in enumerate(each(data, together=False)):
            v = four[(four.tournament == where) & (four.model == name)].mae_against_model_2_pct.iloc[0]
            ax.plot(v, i + 0.16 * (1 - j), "o", ms=9, mec="white", mew=1.5, color=colors[where], label=where if i == 0 else None)
    ax.set_yticks(range(3), ("Model 3, if passes are valued\nwhere they ended (not fair)", "Model 3,\nproposed", "Model 1,\nmatch context"))
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlim(-3, 3)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.set_xlabel("error in unseen matches, % more or less than Model 2\n(left is better)")
    ax.set_title("4. The two new metrics do not improve the estimate")
    ax.legend(loc="lower right")
    savefig(fig, path)


# ------------------------------------------------------------------ answers in words
def answers(data, every, zero, one, other, good, two, top, three, four, tournament) -> str:
    def line(r, digits=3):                                        # the same limits as for the verdicts
        words = "falls" if r.change < 0 else "rises"
        words = words if 100 * r.p_value < C.LUCK_CLEAR else f"probably {words}" if 100 * r.p_value < C.LUCK_PROBABLE else "no clear change"
        return f"{r.change:+.{digits}f} (95% range {r.low_95:+.{digits}f} to {r.high_95:+.{digits}f})  {words}"

    def pick(t, **where):
        for k, v in where.items():
            t = t[t[k] == v]
        return t.iloc[0]

    n = data.tournament.value_counts()
    eff, net = METRICS["pass_efficiency"][0], OUTCOMES["net_xt"][0]
    low, high = (pick(good, tournament=MAIN, metric=eff, pressure=p) for p in ("low", "high"))
    two_main, same = two.set_index("tournament").loc[MAIN], "same team and opponent"
    lines = ["ANSWERS TO THE FOUR RESEARCH QUESTIONS", "=" * 78,
             f"The unit is a 10-minute window of one team. {n[MAIN]:,} of {every[MAIN]:,} windows of {MAIN} have enough passes and",
             "photos. " + " and ".join(f"{k} ({v:,} windows)" for k, v in n.items() if k != MAIN) + " show whether the answers also hold elsewhere.",
             "\"Everything else equal\" means: the same team, the same opponent, the same time of the match, the same",
             "score and the same number of passes.", "",
             "1. PRESSURE. How do the metrics differ between high- and low-pressure windows?",
             "   Answer: with more pressure pass efficiency falls, and players choose less valuable passes. xT over expected and",
             "   retained efficiency hardly change.", "",
             "   Change if 10 more of 100 passes are under pressure, everything else equal:"]
    for name, _ in METRICS.values():
        digits = 1 if "%" in name else 3
        lines += [f"     {name + ':':<40} {line(pick(one, metric=name, tournament=MAIN), digits)}",
                  f"     {'   all three tournaments:':<40} {line(pick(one, metric=name, tournament=ALL), digits)}"]
    lines += ["", f"   The fall in pass efficiency shows in each tournament and with all {len(other)} definitions that were tried.",
              f"   {int(data[data.tournament == MAIN].high.sum())} of {n[MAIN]} windows of {MAIN} have high pressure (more than half of the passes).",
              f"   Clearly good pass efficiency: {low.good_pct:.0f}% of the low-pressure and {high.good_pct:.0f}% of the high-pressure windows. Clearly bad: "
              f"{low.bad_pct:.0f}% and {high.bad_pct:.0f}%.", "",
              "2. KEY PLAYERS. How much of the network is left without the most central player, and without a random one?",
              f"   Answer: {two_main.most_central:.1f}% against {two_main.random:.1f}%. Without two players it is {two_main.two_most_central:.1f}% against "
              f"{two_main.two_random:.1f}%. The most central player costs more",
              f"   in {two_main.most_central_costs_more_pct:.0f}% of the windows. Ichinose et al. (2021) found the same direction.",
              "   Players whose loss costs most:",
              *(f"     {r.player + ' (' + r.team + ')':<32} {r.network_loss_pct:.0f}% of the network, most central in {r.most_central_in} of {r.windows} windows"
                for r in top.head(5).itertuples()), "",
              "3. RESILIENCE AND ATTACK. Does more retained efficiency go together with more threat and better passing?",
              "   Answer: not clearly with more threat; if there is a link, it is small. It goes together with slightly better pass",
              "   efficiency.", "",
              "   Change if 10 points more of the network are left without the most central player, everything else equal:"]
    for name, _ in OUTCOMES.values():
        lines += [f"     {name + ':':<40} {line(pick(three, outcome=name, tournament=MAIN, equal=same))}",
                  f"     {'   all three tournaments:':<40} {line(pick(three, outcome=name, tournament=ALL, equal=same))}"]
    lines += [f"   For comparison: a team gains {pick(three, outcome=net, tournament=MAIN, equal=same).average:.2f} xT per 100 possessions on average.",
              "   Part of the link with pass efficiency is built in, because only completed passes form the network.", "",
              "4. MODEL COMPARISON. Do decision value and retained efficiency improve the estimate of net xT?",
              "   Answer: no. In matches it has not seen, Model 3 is as good as Model 2, not better.", "",
              "   Average error per 100 possessions (Model 3 against Model 2):"]
    lines += [f"     {where + ':':<40} Model 1 {pick(four, tournament=where, model=ONE).mae:.3f}, Model 2 {pick(four, tournament=where, model=TWO).mae:.3f}, "
              f"Model 3 {pick(four, tournament=where, model=THREE).mae:.3f} ({pick(four, tournament=where, model=THREE).mae_against_model_2_pct:+.1f}%)"
              for where, _ in each(data, together=False)]
    r = pick(tournament, fitted_on=MAIN, tested_on=label("wc2022"))
    lines += [f"     fitted on {MAIN}, tested on {label('wc2022')}: Model 2 {r[TWO]:.3f}, Model 3 {r[THREE]:.3f} ({r.model_3_against_model_2_pct:+.1f}%)", "",
              f"   If passes are valued where they ended, Model 3 looks {-pick(four, tournament=MAIN, model=ENDED).mae_against_model_2_pct:.1f}% better in {MAIN}. That gain is not real:",
              "   the place where a pass ended already tells whether it worked. So passes are valued at the player they were meant for.", "",
              "THE PASS MODEL BEHIND THIS",
              *(f"   {x.tournament}: {x.completed_pct:.1f}% of the passes completed, {x.expected_pct:.1f}% expected. Brier score {x.brier:.3f}, right side of 50% for "
                f"{x.right_side_of_50_pct:.0f}% of the passes" for x in zero.itertuples())]
    return "\n".join(lines)


def main():
    log = Logger(OUT / "research_questions_log.txt", "PHASE 10 - THE FOUR RESEARCH QUESTIONS")
    grid = pd.read_csv(C.OUT_DIR / "05_scored_passes" / "xt_grid.csv", header=None).to_numpy()
    tables, later, losses, stories = [], [], {}, {}
    for tag in C.TOURNAMENTS:
        stories[tag], links = W.story(tag), output2.links(tag)
        t, losses[tag] = W.build(tag, stories[tag], links, grid)
        tables.append(t.assign(tournament=label(tag)))
        later.append(W.build(tag, stories[tag], links, grid, shift=5, two=False)[0].assign(tournament=label(tag)))
        t.drop(columns=["over", "gained"]).to_csv(OUT / f"windows_{tag}.csv", index=False, float_format="%.5f")
    everything, later = pd.concat(tables, ignore_index=True), pd.concat(later, ignore_index=True)
    everything["high"] = (everything.pressure > C.MORE_THAN_HALF).astype(int)
    data = W.enough(everything)
    every = everything.tournament.value_counts()
    log("Windows of 10 minutes with enough passes and photos: " + ", ".join(f"{k} {len(d)} of {every[k]}" for k, d in each(data, together=False)))

    names = {**METRICS, "net_xt": OUTCOMES["net_xt"], "pressure": ("passes under pressure, %", 100)}
    summary = pd.DataFrame([{"tournament": where, "metric": name, **dict(zip(("average", "sd", "lowest", "median", "highest"), factor * d[key].agg(
        ["mean", "std", "min", "median", "max"])))} for where, d in each(data, together=False) for key, (name, factor) in names.items()])
    summary.to_csv(OUT / "windows_summary.csv", index=False, float_format="%.3f")
    log(text_table(summary, 3))

    zero = pass_model(log)
    same, metres = ("team", "opponent"), load_values("measured_values")["pressure_distance"]
    one, other, good = question1(data, {
        f"an opponent within {metres:.1f} m (measured)": (data, "pressure", same), "an opponent within 2 m (proposal)": (data, "pressure_2m", same),
        "StatsBomb's own pressure tag": (data, "pressure_tag", same),
        "only windows of the same team in the same match": (data.assign(both=data.match_id.astype(str) + data.team), "pressure", ("both",)),
        "windows that start 5 minutes later": (W.enough(later), "pressure", same),
        "looser rule for the windows": (W.enough(everything, C.ENOUGH_LOOSE), "pressure", same),
        "stricter rule for the windows": (W.enough(everything, C.ENOUGH_STRICT), "pressure", same)}, log)
    two, top = question2(data, losses, stories, log)
    three = question3(data, log)
    four, tournament = question4(data, log)

    for folder in (OUT, C.FINAL_DIR):
        figure(data, two, three, four, folder / "answers_to_the_research_questions.png")
    text = answers(data, every, zero, one, other, good, two, top, three, four, tournament)
    (C.FINAL_DIR / "answers_to_the_research_questions.txt").write_text(text + "\n", encoding="utf-8")
    columns = ["pressure", "pass_efficiency", "xt_over_expected", "decision_value", "retained", "retained_random", "density", "efficiency",
               "attempts", "ahead", "behind", "net_xt"]
    correlation_outputs(data.loc[data.tournament == MAIN, columns], f"10-minute windows, {MAIN}", OUT, "windows")
    log("\n" + text)
    log.close()


if __name__ == "__main__":
    main()
