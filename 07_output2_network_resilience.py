"""
PHASE 7 - OUTPUT 2: NETWORK RESILIENCE.

    score = passing network left without the key player / network expected to be left

Key player = the one whose loss costs the passing network most, found by taking out every
player in turn. "Expected" is worked out in two steps:
  1. Shuffle: the same players make and receive the same number of passes, with random
     partners. So a team is not punished for giving one player many passes.
  2. Compare: how far are the OTHER teams from their own shuffled networks? The same is
     expected from this team.
Above 1.00 is good (the others can play without him), below 1.00 is bad (the team depends on
him), unless luck explains the difference. Luck = how far a team's matches lie apart.

Results: outputs/07_output2/ (the final table is copied to outputs/FINAL/ in phase 9)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from src import network as N
from src.utils import BLUE, EXACT, GREY, Logger, correlation_outputs, label, load_table, phase_dir, savefig
from src.verdict import judge, verdict_figure

OUT = phase_dir("07_output2")


def links(tag: str) -> pd.DataFrame:
    """Completed open-play passes with a known receiver. Each counts with its completion chance."""
    p = load_table(f"passes_{tag}")
    p = p[p.open_play & (p.completed == 1) & p.recipient_id.notna() & (p.player_id != p.recipient_id)].copy()
    chance = load_table(f"scored_{tag}").set_index("id").expected
    p["weight"] = p.id.map(chance)            # passes outside the camera view get the team's average
    p["weight"] = p.weight.fillna(p.groupby(["match_id", "team"]).weight.transform("mean"))
    return p


def one_match(g: pd.DataFrame, seed) -> dict:
    players, where = np.unique(np.r_[g.player_id, g.recipient_id], return_inverse=True)
    passer, receiver = where[:len(g)], where[len(g):]
    weight, n = g.weight.to_numpy(float), len(players)
    real = N.share_kept(N.network(passer, receiver, weight, n))[0]
    rng = np.random.default_rng(seed)
    shuffled = N.share_kept(N.network(passer, N.shuffle_receivers(passer, receiver, C.N_SHUFFLES, rng), weight, n)).min(axis=1)
    key = players[real.argmin()]
    names = pd.concat([g[["player_id", "player"]].set_axis(["id", "name"], axis=1),
                       g[["recipient_id", "recipient"]].set_axis(["id", "name"], axis=1)]).drop_duplicates("id").set_index("id").name
    return {"players": n, "passes": len(g), "key_player": names[key], "left_pct": 100 * real.min(),
            "left_average_player_pct": 100 * real.mean(), "shuffled_pct": 100 * shuffled.mean(),
            "shuffled_sd": 100 * shuffled.std(ddof=1)}


def by_match(tag: str) -> pd.DataFrame:
    """Every team in every match, next to its shuffled networks. ratio = 1.00: like its shuffled networks."""
    t = pd.DataFrame([{"match_id": m, "team": team, **one_match(g, [C.SEED, int(m), i])}
                      for i, ((m, team), g) in enumerate(links(tag).groupby(["match_id", "team"]))])
    t["ratio"] = t.left_pct / t.shuffled_pct
    return t


def swing(t: pd.DataFrame) -> tuple[float, int]:
    """How far does the ratio of a team usually move from match to match? (standard deviation)
    Every match is compared with the team's own average, so real differences between teams do not count."""
    df = len(t) - t.team.nunique()
    return float(np.sqrt(((t.ratio - t.groupby("team").ratio.transform("mean")) ** 2).sum() / df)), df


def scores(t: pd.DataFrame, by_team: bool = True) -> pd.DataFrame:
    """Score and verdict per team (average over its matches) or per team and match."""
    jump, df = swing(t)
    usual = t.groupby("team").ratio.mean()
    others = {team: usual.drop(team) for team in usual.index}
    t = t.assign(expected_pct=t.shuffled_pct * t.team.map({k: v.mean() for k, v in others.items()}))
    unsure = {k: v.sem() for k, v in others.items()}                      # the standard is a little uncertain too
    if by_team:
        # Most often the key player; if several are equal, the one whose loss costs most.
        key = (t.groupby(["team", "key_player"]).agg(n=("match_id", "size"), left=("left_pct", "mean")).reset_index()
               .sort_values(["team", "n", "left"], ascending=[True, False, True]).drop_duplicates("team").set_index("team"))
        out = t.groupby("team").agg(matches=("match_id", "size"), left_pct=("left_pct", "mean"),
                                    shuffled_pct=("shuffled_pct", "mean"), expected_pct=("expected_pct", "mean"),
                                    moves=("shuffled_pct", lambda s: np.sqrt((s ** 2).sum()) / len(s)))
        out.insert(1, "key_player", key.key_player)
        out.insert(2, "key_in_matches", key.n)
        out = out.reset_index()
    else:
        out = t.assign(moves=t.shuffled_pct)
    sd = np.hypot(jump * out.moves, out.shuffled_pct * out.team.map(unsure))
    out = pd.concat([out.drop(columns="moves"), judge(out.left_pct, out.expected_pct, sd, df)], axis=1)
    return out.sort_values("score", ascending=False, ignore_index=True)


def removal_figure(t: pd.DataFrame) -> None:
    """How much of the network is left, real against shuffled."""
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    rows = [("without the key player", t.left_pct.mean(), BLUE), ("the same, shuffled network", t.shuffled_pct.mean(), GREY),
            ("without an average player", t.left_average_player_pct.mean(), BLUE)]
    for y, (_, v, color) in zip((2, 1, 0), rows):
        ax.barh(y, v, height=0.55, color=color)
        ax.text(v + 1, y, f"{v:.1f}%", va="center")
    ax.set_yticks((2, 1, 0), [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("% of the passing network's efficiency that is left")
    ax.set_title(f"Losing the key player, {label(C.MAIN_TAG)}")
    savefig(fig, OUT / "network_left.png")


def main():
    log = Logger(OUT / "output2_log.txt", "PHASE 7 - OUTPUT 2: NETWORK RESILIENCE")
    log("score = network left without the key player / network expected to be left   (1.00 = like the other teams)")
    for tag in C.TOURNAMENTS:
        raw = by_match(tag)
        teams, matches = scores(raw), scores(raw, by_team=False)
        teams.to_csv(OUT / f"teams_{tag}.csv", index=False, float_format=EXACT)
        matches.to_csv(OUT / f"matches_{tag}.csv", index=False, float_format=EXACT)
        if tag not in C.TEST_TAGS:              # Euro 2020 gets no verdict; phase 8 compares its scores with the others
            continue
        log(f"\n{label(tag)}: without the key player {raw.left_pct.mean():.1f}% of the network is left, "
            f"shuffled networks keep {raw.shuffled_pct.mean():.1f}%. {teams.verdict.value_counts().to_dict()}")
        log(f"   One match moves a team's score by {100 * swing(raw)[0]:.1f}% up or down, shuffling alone by "
            f"{100 * (raw.shuffled_sd / raw.shuffled_pct).mean():.1f}%. The verdicts count the whole swing as luck.")
        log.table(teams.drop(columns=["luck_95", "luck_99"]), 3)
        verdict_figure(teams, f"Output 2. Network resilience, {label(tag)}",
                       [("", "How much is left without the key player, compared with the other teams", "left / expected   (1.00 = like the other teams)")],
                       OUT / f"teams_{tag}.png")
        if tag == C.MAIN_TAG:
            removal_figure(raw)
            correlation_outputs(matches[["players", "passes", "left_pct", "shuffled_pct", "left_average_player_pct", "score"]],
                                f"Output 2 by team and match, {label(tag)}", OUT, "output2")
    log.close()


if __name__ == "__main__":
    main()
