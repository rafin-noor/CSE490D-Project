"""
PHASE 8 - Four questions that support the two outputs.

  A. Do teams pass worse than the situation allows when they are under pressure?
  B. Do players choose different passes under pressure?
  C. Do good scores go together with better results?  (decides how the final verdict is made)
  D. Does a team get a similar score in another tournament?

Results: outputs/08_supporting/
"""
from __future__ import annotations

from itertools import combinations, permutations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr

import config as C
from src import model as M
from src import xt
from src.utils import (BLUE, EXACT, MUTED, TAG_COLOR, Logger, correlation_outputs, label, load_table, load_values,
                       phase_dir, savefig, zone)

OUT = phase_dir("08_supporting")


def prepare(tag: str) -> pd.DataFrame:
    p = load_table(f"scored_{tag}")
    return p.assign(position=M.logit(p.p_positions), to_zone=zone(p.receiver_x, p.receiver_y), from_zone=zone(p.x, p.y),
                    far10=p.to_receiver / 10, x10=p.x / 10, from_middle=(p.y - C.PITCH_WIDTH / 2).abs() / 10,
                    goes_forward=(p.receiver_x > p.x).astype(int))


def by_match(formula, kind, d: pd.DataFrame):
    """Regression whose uncertainty allows for passes of one match being alike."""
    return kind(formula, d).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": d.match_id})


# ------------------------------------------------------------------ A
PRESSURE_FORMULA = "completed ~ pressured + height * (position + to_zone + far10) + I(far10**2) + from_zone"


def pressure_effect(data: dict, log) -> None:
    rows, bands = [], []
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.axhline(0, color="#bdbdbd", lw=1)
    for tag, d in data.items():
        m = by_match(PRESSURE_FORMULA, smf.logit, d)
        e = m.get_margeff(at="overall", dummy=True).summary_frame().loc["pressured"]
        rows.append({"tournament": label(tag), "passes": len(d), "pressured": int(d.pressured.sum()),
                     "completed_pressured_pct": 100 * d.completed[d.pressured == 1].mean(),
                     "completed_free_pct": 100 * d.completed[d.pressured == 0].mean(),
                     "difference_points": 100 * e["dy/dx"], "low_95": 100 * e.iloc[4], "high_95": 100 * e.iloc[5],
                     "z": m.tvalues["pressured"]})
        g = d.assign(gap=100 * (d.completed - d.if_free)).groupby(
            pd.cut(d.rival_distance, [0, 1, 2, 3, 4, 5, 6, 8, 10, 15]), observed=True)
        t = g.agg(passes=("gap", "size"), distance_m=("rival_distance", "mean"), completed_minus_expected=("gap", "mean"))
        bands.append(t.reset_index(names="band").assign(tournament=label(tag)))
        ax.plot(t.distance_m, t.completed_minus_expected, marker="o", ms=7, mec="white", color=TAG_COLOR[tag], label=label(tag))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "A_pressure_effect.csv", index=False, float_format=EXACT)
    pd.concat(bands).to_csv(OUT / "A_pressure_by_distance.csv", index=False, float_format="%.2f")
    ax.grid(axis="y")
    ax.set_xlabel("distance from the passer to the nearest opponent (m)")
    ax.set_ylabel("completed passes per 100, compared with\nthe same passes with normal space")
    ax.set_title("The closer the opponent, the more passes fail")
    ax.legend(loc="lower right")
    savefig(fig, OUT / "A_pressure_by_distance.png")
    log("\nA. DO TEAMS PASS WORSE THAN THE SITUATION ALLOWS UNDER PRESSURE?  Yes, in all three tournaments.")
    log("   Completed passes per 100 equally difficult ones, pressured minus not pressured:")
    log.table(t, 1)


# ------------------------------------------------------------------ B
def choice_effect(data: dict, log) -> None:
    rows = []
    for tag, d in data.items():
        where = " ~ pressured + xt_start + from_zone * x10 + from_middle + I(from_middle**2)"
        row = {"tournament": label(tag)}
        for name, column in (("choice_per_100_passes", "choice"), ("forward_points", "goes_forward")):
            m = by_match(column + where, smf.ols, d)
            low, high = m.conf_int().loc["pressured"]
            row.update({name: 100 * m.params["pressured"], f"{name}_low": 100 * low, f"{name}_high": 100 * high})
        row["forward_pressured_pct"] = 100 * d.goes_forward[d.pressured == 1].mean()
        row["forward_free_pct"] = 100 * d.goes_forward[d.pressured == 0].mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "B_choice_under_pressure.csv", index=False, float_format=EXACT)
    log("\nB. DO PLAYERS CHOOSE DIFFERENT PASSES UNDER PRESSURE?  Yes: safer and less valuable ones.")
    log("   Change in expected threat (xT) per 100 passes from the same place on the pitch:")
    log.table(t[["tournament", "choice_per_100_passes", "choice_per_100_passes_low", "choice_per_100_passes_high"]], 2)
    log("   Passes meant for a team-mate closer to the opponents' goal line (%):")
    log.table(t[["tournament", "forward_pressured_pct", "forward_free_pct"]], 1)


# ------------------------------------------------------------------ C
def match_facts(tag: str) -> pd.DataFrame:
    """Goals, expected goals and net expected threat of every team in every match, next to its scores."""
    matches, events = load_table(f"matches_{tag}"), load_table(f"events_{tag}")
    grid = pd.read_csv(C.OUT_DIR / "05_scored_passes" / "xt_grid.csv", header=None).to_numpy()
    moves = events[events.type.isin(["Pass", "Carry"]) & events.outcome.isna() & ~events.pass_type.isin(C.SET_PIECES)]
    moves = moves.dropna(subset=["x", "y", "end_x", "end_y"])
    gain = xt.value(grid, moves.end_x, moves.end_y) - xt.value(grid, moves.x, moves.y)
    net = pd.Series(gain, moves.index).groupby([moves.match_id, moves.team]).sum()
    shots = events[events.type == "Shot"].groupby(["match_id", "team"]).xg.sum()
    rows = [{"match_id": m.match_id, "team": a, "opponent": b, "goals": g, "xg": shots.get((m.match_id, a), 0.0), "net_xt": net[(m.match_id, a)]}
            for m in matches.itertuples()
            for a, b, g in ((m.home_team, m.away_team, m.home_score), (m.away_team, m.home_team, m.away_score))]
    f = pd.DataFrame(rows).assign(tournament=label(tag))
    for folder, name in (("06_output1", "output_1"), ("07_output2", "output_2")):
        s = pd.read_csv(C.OUT_DIR / folder / f"matches_{tag}.csv")[["match_id", "team", "score"]]
        f = f.merge(s.rename(columns={"score": name}), on=["match_id", "team"])
    other = f[["match_id", "team", "goals", "xg", "net_xt"]].rename(columns={"team": "opponent"})
    return f.merge(other, on=["match_id", "opponent"], suffixes=("", "_against"))


RESULTS = {"xg": "expected goals (xG)", "goals": "goals", "net_xt": "net expected threat (xT)"}


def per_match(f: pd.DataFrame, log) -> None:
    """One row per match: the difference between the two teams."""
    f = f.sort_values(["match_id", "team"])
    first, second = f.groupby("match_id").nth(0).reset_index(drop=True), f.groupby("match_id").nth(1).reset_index(drop=True)
    columns = ["output_1", "output_2", *RESULTS]
    d = first[columns] - second[columns]
    rows = []
    for o in ("output_1", "output_2"):
        for r, name in RESULTS.items():
            both = (d[o] != 0) & (d[r] != 0)
            corr, p = pearsonr(d[o], d[r])
            rows.append({"score": o.replace("_", " "), "compared_with": name, "matches": len(d), "correlation": corr, "p_value": p,
                         "better_score_had_more_pct": 100 * (np.sign(d[o]) == np.sign(d[r]))[both].mean()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "C_scores_and_results_per_match.csv", index=False, float_format=EXACT)
    log(f"\n   Within a match, one team against the other ({len(d)} matches of the two unseen tournaments):")
    log.table(t, 3)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, o, title in zip(axes, ("output_1", "output_2"), ("Output 1, passing under pressure", "Output 2, network resilience")):
        ax.axhline(0, color="#bdbdbd", lw=1)
        ax.axvline(0, color="#bdbdbd", lw=1)
        ax.plot(d[o], d.xg, "o", ms=7, color=BLUE, mec="white", alpha=0.85)
        slope, constant = np.polyfit(d[o], d.xg, 1)
        x = np.array([d[o].min(), d[o].max()])
        ax.plot(x, constant + slope * x, color=MUTED, ls=(0, (6, 4)), lw=1.5)
        ax.locator_params(axis="x", nbins=7)
        ax.set_xlabel("difference in score between the two teams")
        ax.set_title(f"{title}: r = {pearsonr(d[o], d.xg)[0]:.2f}")
    axes[0].set_ylabel("difference in expected goals")
    savefig(fig, OUT / "C_scores_and_results_per_match.png")
    correlation_outputs(d.rename(columns={"output_1": "output 1", "output_2": "output 2", "net_xt": "net xT", "xg": "xG"}),
                        "Differences between the two teams of a match", OUT, "scores_and_results")


def per_team(f: pd.DataFrame, log) -> None:
    """One row per team: its scores against how it did in the whole tournament. Should the verdict use both outputs?"""
    teams = f.assign(xg_difference=f.xg - f.xg_against, goal_difference=f.goals - f.goals_against).groupby(
        ["tournament", "team"])[["xg_difference", "goal_difference"]].mean().reset_index()
    for folder, name in (("06_output1", "output_1"), ("07_output2", "output_2")):
        s = pd.concat([pd.read_csv(C.OUT_DIR / folder / f"teams_{t}.csv")[["team", "score"]].assign(tournament=label(t)) for t in C.TEST_TAGS])
        teams = teams.merge(s.rename(columns={"score": name}), on=["tournament", "team"])
    units = teams.groupby("tournament")[["output_1", "output_2"]].transform(lambda s: (s - s.mean()) / s.std())
    teams["both_equal_weight"] = units.mean(axis=1)
    teams.to_csv(OUT / "C_scores_and_results_per_team.csv", index=False, float_format=EXACT)
    rows = []
    for name, column in (("output 1", "output_1"), ("output 2", "output_2"), ("both, equal weight", "both_equal_weight")):
        row = {"score": name, "teams": len(teams)}
        for r in ("xg_difference", "goal_difference"):
            row[f"correlation_{r}"], row[f"p_{r}"] = pearsonr(teams[column], teams[r])
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "C_which_score_follows_results.csv", index=False, float_format=EXACT)
    log(f"\n   Over a whole tournament ({len(teams)} teams), score against the average difference per match:")
    log.table(t, 3)
    log("   Output 1 follows results, output 2 does not. So the final verdict GOOD or BAD comes from output 1, and output 2\n"
        "   is a warning about risk: what happens if the key player is missing.")


# ------------------------------------------------------------------ D
def judged_where_lost(tag: str, v: dict) -> pd.Series:
    """Output 1 if every pass were judged at the place where the ball really ended, as in the first version."""
    p = load_table(f"passes_{tag}")
    p = p[p.measure].reset_index(drop=True)
    p1 = M.positions(M.geometry(p), v)
    X = M.inputs(p.assign(receiver_x=p.end_x, receiver_y=p.end_y), p1, M.space(p))
    expected = M.expect(X, p.team, M.fit_on_other_teams(X, p.completed.to_numpy(float), p.team, p.match_id))
    g = p.assign(expected=expected).groupby("team")[["completed", "expected"]].sum()
    return g.completed / g.expected


def repeats(v: dict, log) -> None:
    """The same national teams played in several of the three tournaments. Do they get similar scores?"""
    one = {t: pd.read_csv(C.OUT_DIR / "06_output1" / f"teams_{t}.csv").set_index("team") for t in C.TOURNAMENTS}
    two = {t: pd.read_csv(C.OUT_DIR / "07_output2" / f"teams_{t}.csv").set_index("team") for t in C.TOURNAMENTS}
    scores = {"output 1": {t: d.score for t, d in one.items()}, "output 1, only under pressure": {t: d.pressured_score for t, d in one.items()},
              "output 1, if judged where the ball was lost": {t: judged_where_lost(t, v) for t in C.TOURNAMENTS},
              "output 2": {t: d.score for t, d in two.items()}}
    rows = []
    for name, s in scores.items():
        row = {"score": name}
        for a, b in combinations(C.TOURNAMENTS, 2):
            both = pd.concat([s[a], s[b]], axis=1).dropna()
            row[f"{label(a)} and {label(b)} ({len(both)} teams)"] = pearsonr(*both.to_numpy().T)[0]
        rows.append({**row, "average": np.mean([x for x in row.values() if isinstance(x, float)])})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "D_same_teams_in_other_tournaments.csv", index=False, float_format=EXACT)
    log("\nD. DOES A TEAM GET A SIMILAR SCORE IN ANOTHER TOURNAMENT? (correlation, 1 = the same order of teams, 0 = no link)")
    log(t.set_index("score").T.to_string(float_format=lambda x: f"{x:.2f}"))
    log("   Output 1 repeats, so it says something about the team. It repeats less if failed passes are judged where the ball\n"
        "   was lost, because that excuses bad passes. Output 2 hardly repeats: it describes one tournament and its line-up.")

    def foretells(column: str) -> float:       # one tournament's score against the score UNDER PRESSURE in another one
        pairs = [pd.concat([one[a][column], one[b].pressured_score], axis=1).dropna() for a, b in permutations(C.TOURNAMENTS, 2)]
        return float(np.mean([pearsonr(*x.to_numpy().T)[0] for x in pairs]))

    t = pd.DataFrame([{"score_in_one_tournament": name, "correlation_with_score_under_pressure_in_another": foretells(c),
                       "luck_moves_it_up_to_pct": 100 * np.mean([one[t][luck].mean() for t in C.TEST_TAGS])}
                      for name, c, luck in (("all passes", "score", "luck_95"), ("only passes under pressure", "pressured_score", "pressured_luck_95"))])
    t.to_csv(OUT / "D_all_passes_or_only_under_pressure.csv", index=False, float_format=EXACT)
    log("\n   Should the verdict use all passes, or only those under pressure?")
    log.table(t, 2)
    log("   All passes foretell how a team passes UNDER PRESSURE in another tournament just as well, and luck moves\n"
        "   that score much less. So the verdict uses all passes, and the score under pressure stands next to it.")


def main():
    log = Logger(OUT / "supporting_log.txt", "PHASE 8 - SUPPORTING RESULTS")
    data, v = {tag: prepare(tag) for tag in C.TOURNAMENTS}, load_values("measured_values")
    log(f"Pressure = an opponent within {v['pressure_distance']:.1f} m of the passer")
    pressure_effect(data, log)
    choice_effect(data, log)
    log("\nC. DO GOOD SCORES GO TOGETHER WITH BETTER RESULTS?")
    facts = pd.concat([match_facts(tag) for tag in C.TEST_TAGS])
    facts.to_csv(OUT / "C_scores_and_results.csv", index=False, float_format="%.4f")
    per_match(facts, log)
    per_team(facts, log)
    repeats(v, log)
    log.close()


if __name__ == "__main__":
    main()
