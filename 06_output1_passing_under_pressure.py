"""
PHASE 6 - OUTPUT 1: PASSING UNDER PRESSURE.

    score = completed passes / expected completions

"Expected" is what the other teams of the tournament would complete with the same passes: the same
receiver and opponents at the moment of the kick, the same type of pass and the same distance to the
nearest opponent. Every pass counts, each one judged at its own level of pressure. Above 1.00 is
good, below 1.00 is bad, unless luck explains the difference.

The passes made under pressure (an opponent within the measured pressure distance) also get a score
and a verdict of their own. They are fewer, so luck moves that score more.

Results: outputs/06_output1/ (the final table is copied to outputs/FINAL/ in phase 9)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from src import model as M
from src.utils import EXACT, Logger, correlation_outputs, label, load_table, load_values, phase_dir
from src.verdict import judge, verdict_figure

OUT = phase_dir("06_output1")


def add_up(p: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per team, or per team and match. luck = variance if every pass were an independent lottery ticket."""
    return p.assign(luck=p.expected * (1 - p.expected)).groupby(by).agg(
        matches=("match_id", "nunique"), passes=("completed", "size"), completed=("completed", "sum"),
        expected=("expected", "sum"), luck=("luck", "sum"))


def swing(matches: pd.DataFrame) -> tuple[float, int]:
    """How much more do a team's scores jump from match to match than single-pass luck allows? (1 = not more)
    Every match is compared with the team's own level, so real differences between teams do not count."""
    t = matches.groupby("team")[["completed", "expected", "luck"]].transform("sum")
    own_level = matches.expected + (t.completed - t.expected) / t.luck * matches.luck
    df = len(matches) - matches.index.get_level_values("team").nunique()
    return max(1.0, float(((matches.completed - own_level) ** 2 / matches.luck).sum() / df)), df


def scores(p: pd.DataFrame, standards: dict, by: list[str]) -> tuple[pd.DataFrame, float]:
    """Score and verdict per team (by = ["team"]) or per team and match (by = ["match_id", "team"])."""
    t, (jump, df) = add_up(p, by), swing(add_up(p, ["match_id", "team"]))
    # The standard itself is a little uncertain: how much would the expected number move?
    slope = pd.DataFrame(M.inputs(p, p.p_positions, p.space) * (p.expected * (1 - p.expected)).to_numpy()[:, None]).groupby(
        [p[c].to_numpy() for c in by]).sum()
    standard = [s @ standards[team]["cov"] @ s for s, team in zip(slope.to_numpy(), t.index.get_level_values("team"))]
    verdicts = judge(t.completed, t.expected, np.sqrt(jump * t.luck + standard), df)
    return pd.concat([t.drop(columns="luck").reset_index(), verdicts], axis=1), jump


def table(p: pd.DataFrame, standards: dict, by: list[str]) -> tuple[pd.DataFrame, dict]:
    """All passes, and next to them only the passes under pressure (columns that start with pressured_)."""
    everything, jump = scores(p, standards, by)
    under, jump_under = scores(p[p.pressured == 1], standards, by)
    under = under.drop(columns="matches").rename(columns={c: f"pressured_{c}" for c in under.columns if c not in by})
    t = everything.merge(under, on=by)
    t["pressured_pct"] = 100 * t.pressured_passes / t.passes
    t["extra_passes_per_match"] = (t.completed - t.expected) / t.matches
    return t.sort_values("score", ascending=False, ignore_index=True), {"all passes": jump, "under pressure": jump_under}


def main():
    log = Logger(OUT / "output1_log.txt", "PHASE 6 - OUTPUT 1: PASSING UNDER PRESSURE")
    distance = load_values("measured_values")["pressure_distance"]
    log("score = completed passes / expected completions   (1.00 = as the other teams would do)")
    for tag in C.TOURNAMENTS:
        p, standards = load_table(f"scored_{tag}"), load_table(f"standards_{tag}")
        teams, jumps = table(p, standards, ["team"])
        matches, _ = table(p, standards, ["match_id", "team"])
        teams.to_csv(OUT / f"teams_{tag}.csv", index=False, float_format=EXACT)
        matches.to_csv(OUT / f"matches_{tag}.csv", index=False, float_format=EXACT)
        if tag not in C.TEST_TAGS:              # Euro 2020 gets no verdict; phase 8 compares its scores with the others
            continue
        log(f"\n{'=' * 78}\n{label(tag)}\nA team's scores jump between matches: their variance is {jumps['all passes']:.2f} times what single-pass luck gives"
            f"\n({jumps['under pressure']:.2f} times under pressure). The verdicts count that as luck too.")
        log(f"\nALL PASSES, each judged at its own level of pressure: {teams.verdict.value_counts().to_dict()}")
        log.table(teams[["team", "matches", "passes", "pressured_pct", "completed", "expected", "extra_passes_per_match", "score", "by_luck_pct", "verdict"]], 3)
        under = teams.sort_values("pressured_score", ascending=False)
        log(f"\nONLY PASSES UNDER PRESSURE (an opponent within {distance:.1f} m): {teams.pressured_verdict.value_counts().to_dict()}")
        log.table(under[["team", "pressured_passes", "pressured_completed", "pressured_expected", "pressured_score",
                         "pressured_by_luck_pct", "pressured_verdict"]], 3)
        figure(teams, tag, OUT / f"teams_{tag}.png")
        if tag == C.MAIN_TAG:
            correlation_outputs(teams[["passes", "pressured_pct", "score", "pressured_score"]].assign(
                expected_pct=100 * teams.expected / teams.passes, completed_pct=100 * teams.completed / teams.passes),
                f"Output 1 by team, {label(tag)}", OUT, "output1")
    log.close()


def figure(teams: pd.DataFrame, tag: str, path) -> None:
    distance = load_values("measured_values")["pressure_distance"]
    text = "completed / expected   (1.00 = like the other teams)"
    verdict_figure(teams, f"Output 1. Passing under pressure, {label(tag)}",
                   [("", "All passes, each judged at its own level of pressure", text),
                    ("pressured_", f"Only passes under pressure (an opponent within {distance:.1f} m)", text)], path)


if __name__ == "__main__":
    main()
