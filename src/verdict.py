"""One rule for both outputs.

    score = actual / expected            1.00 = as the other teams would do

Every team's score goes up and down from match to match: other opponents, other line-ups, a
good or a bad day. That is "luck" here. It is measured from the matches themselves (how far do
a team's matches lie apart?) and never assumed. The verdict asks: if the team were really like
the other teams, how often would luck alone give a score this far from 1.00?

    less than 1 time in 100      GOOD or BAD
    less than 5 times in 100     PROBABLY GOOD or PROBABLY BAD
    more often                   AVERAGE
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student

import config as C
from src.utils import BAD, GOOD, GREY, INK, MUTED, savefig

LEVELS = ["GOOD", "PROBABLY GOOD", "AVERAGE", "PROBABLY BAD", "BAD"]
COLORS = dict(zip(LEVELS, (GOOD, "#8fdc9b", GREY, "#f3a6a6", BAD)))


def judge(actual, expected, sd, df: int) -> pd.DataFrame:
    """sd = how far luck usually moves `actual`; df = how many matches stand behind sd (degrees of freedom)."""
    actual, expected, sd = (np.asarray(v, float) for v in (actual, expected, sd))
    away = (actual - expected) / sd
    luck = 200 * student.sf(np.abs(away), df)
    good = away > 0
    verdict = np.select([(luck < C.LUCK_CLEAR) & good, luck < C.LUCK_CLEAR, (luck < C.LUCK_PROBABLE) & good, luck < C.LUCK_PROBABLE],
                        ["GOOD", "BAD", "PROBABLY GOOD", "PROBABLY BAD"], "AVERAGE")
    return pd.DataFrame({"score": actual / expected, "verdict": verdict, "by_luck_pct": luck,
                         "luck_95": student.isf(C.LUCK_PROBABLE / 200, df) * sd / expected,    # luck stays within 1.00 +- this 95 times in 100
                         "luck_99": student.isf(C.LUCK_CLEAR / 200, df) * sd / expected})      # ... 99 times in 100


def false_verdicts(by_luck_pct) -> tuple[float, float]:
    """Share (%) of made-up, really equal teams that get GOOD or BAD, and that get any verdict at all."""
    luck = np.asarray(by_luck_pct)
    return 100 * float(np.mean(luck < C.LUCK_CLEAR)), 100 * float(np.mean(luck < C.LUCK_PROBABLE))


def verdict_figure(teams: pd.DataFrame, title: str, panels: list[tuple[str, str, str]], path) -> None:
    """One dot per team. The bars show how far luck alone could move the score from 1.00.
    panels: (start of the column names, heading, text under the axis). The first one decides the order."""
    t = teams.sort_values(panels[0][0] + "score", ignore_index=True)
    y = np.arange(len(t))
    fig, axes = plt.subplots(1, len(panels), figsize=(1.9 + 6.5 * len(panels), 0.29 * len(t) + 1.9), sharey=True, squeeze=False)
    shown = {}
    for ax, (start, heading, xlabel) in zip(axes[0], panels):
        score, verdict, wide, inner = (t[start + c] for c in ("score", "verdict", "luck_99", "luck_95"))
        shown["luck gets here 1 to 5 times in 100"] = ax.barh(y, 2 * wide, left=1 - wide, height=0.56, color="#eeeeee")
        shown["luck often gets here"] = ax.barh(y, 2 * inner, left=1 - inner, height=0.56, color="#d9d9d9")
        ax.axvline(1, color=MUTED, ls=(0, (6, 4)), lw=1.5)
        for level in LEVELS:
            m = (verdict == level).to_numpy()
            if m.any():
                shown[level] = ax.plot(score[m], y[m], "o", ms=9, color=COLORS[level] if level != "AVERAGE" else "#8a8a8a",
                                       mec="white", mew=1.5, zorder=4)[0]
        low, high = min(score.min(), (1 - wide).min()), max(score.max(), (1 + wide).max())
        for i in np.flatnonzero(verdict != "AVERAGE"):
            ax.text(high + 0.03 * (high - low), y[i], verdict[i], va="center", fontsize=8.5, color=INK,
                    fontweight="bold" if verdict[i] in ("GOOD", "BAD") else "normal", bbox=dict(fc="white", ec="none", pad=1.5))
        ax.set_xlim(low - 0.03 * (high - low), high + 0.3 * (high - low))
        ax.set_yticks(y, t.team)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(xlabel)
        ax.set_title(heading, fontsize=10.5, color=MUTED)
    axes[0][0].set_ylim(-0.7, len(t) - 0.3)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5)
    order = [k for k in [*LEVELS, "luck often gets here", "luck gets here 1 to 5 times in 100"] if k in shown]
    fig.tight_layout()
    fig.legend([shown[k] for k in order], order, loc="upper left", bbox_to_anchor=(0.01, 0), ncol=4, fontsize=8.5,
               handletextpad=0.4, columnspacing=1.2)
    savefig(fig, path)
