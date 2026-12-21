"""
PHASE 7 - Weighted passing networks and retained efficiency (Section 4.5).

For each team-window: players = nodes, completed open-play passes = directed
edges, edge weight w_ij = Σ p over completed passes i -> j (passes that are not
assessable use the window's mean p), distance d = 1/w, and
    E(G) = 1/(N(N-1)) Σ_{i≠j} 1/d_ij        (N = original number of players)
    R_T  = E(G - v*) / E(G)      v* = highest betweenness centrality
    R_R  = mean over v of E(G - v) / E(G)    (exact random single removal)
    dependence = R_R - R_T,  key-player loss_v = 1 - E(G - v)/E(G)
Two-player removal is the sensitivity check. Density, betweenness and Grund's
centralisation (Lecture 2 / class notebook) are also stored.
Benchmark (Ichinose et al. 2021): is targeted removal worse than random removal?

Outputs: outputs/07_network/
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config as C
from src.network import analyse_network
from src.utils import (Logger, PALETTE, bar_chart, correlation_outputs, draw_pitch, hist, load_pickle,
                       phase_dir, save_pickle, savefig)
from src.windows import assign_window

OUT = phase_dir("07_network")
TAG = C.ANALYSIS_TAG


def main():
    log = Logger(OUT / "network_log.txt")
    log.section(f"PHASE 7 - PASSING NETWORKS AND RETAINED EFFICIENCY ({TAG.upper()})")
    passes = load_pickle(f"passes_scored_{TAG}")
    win = load_pickle(f"windows_{TAG}")

    comp = passes[passes.period.isin([1, 2]) & passes.open_play & (passes.completed == 1)
                  & passes.recipient_id.notna() & passes.player_id.notna()].copy()
    comp["player_id"] = comp.player_id.astype(int)
    comp["recipient_id"] = comp.recipient_id.astype(int)
    comp["window"] = assign_window(comp.period, comp.t_sec)
    overall_mean_p = passes.loc[passes.assessable, "p"].mean()

    net_rows, loss_rows = [], []
    for (mid, tid, w), g in comp.groupby(["match_id", "team_id", "window"]):
        mean_p = g.p.mean() if g.p.notna().any() else overall_mean_p
        g = g.assign(weight=g.p.fillna(mean_p))
        edges = g.groupby(["player_id", "recipient_id"]).weight.sum().to_dict()
        nodes = sorted(set(g.player_id) | set(g.recipient_id))
        if len(nodes) < C.MIN_NETWORK_PLAYERS:
            continue
        counts = g.groupby("player_id").size().reindex(nodes, fill_value=0).to_dict()
        res, losses = analyse_network(nodes, edges, counts)
        res.update({"match_id": mid, "team_id": tid, "window": int(w),
                    "n_edges_imputed_p": int(g.p.isna().sum())})
        net_rows.append(res)
        for r in losses:
            r.update({"match_id": mid, "team_id": tid, "window": int(w)})
            loss_rows.append(r)
    net = pd.DataFrame(net_rows)
    for c in ("RT", "RR", "RT2", "RR2"):
        net[f"{c}_pct"] = 100 * net[c]
    net["dependence_pct"] = net.RR_pct - net.RT_pct
    names = passes.dropna(subset=["player_id"]).drop_duplicates("player_id").set_index("player_id")["player"]
    names.index = names.index.astype(int)
    net["top_betweenness_name"] = net.top_betweenness_player.map(names)

    full = win.merge(net, on=["match_id", "team_id", "window"], how="left")
    save_pickle(full, f"windows_full_{TAG}")
    full.to_csv(OUT / "team_windows_with_network.csv", index=False, float_format="%.5f")
    el = full[full.eligible & full.RT.notna()].copy()
    log(f"Networks built: {len(net)}; eligible windows with a network: {len(el)}")

    # ---------------------------------------------------------------- headline numbers
    s = el[["global_efficiency", "density", "RT_pct", "RR_pct", "dependence_pct", "RT2_pct", "RR2_pct",
            "grund_centralisation", "n_players"]].describe().T
    s.to_csv(OUT / "network_metrics_describe.csv", float_format="%.4f")
    log("\n" + s[["mean", "std", "min", "50%", "max"]].to_string(float_format=lambda v: f"{v:.3f}"))

    # Ichinose et al. benchmark: direction of the effect
    w1 = stats.wilcoxon(el.RT, el.RR)
    w2 = stats.wilcoxon(el.RT2, el.RR2)
    bench = pd.DataFrame([
        {"removal": "one player", "mean_RT_pct": el.RT_pct.mean(), "mean_RR_pct": el.RR_pct.mean(),
         "share_windows_targeted_worse": (el.RT < el.RR).mean(), "wilcoxon_stat": w1.statistic,
         "wilcoxon_p": w1.pvalue},
        {"removal": "two players", "mean_RT_pct": el.RT2_pct.mean(), "mean_RR_pct": el.RR2_pct.mean(),
         "share_windows_targeted_worse": (el.RT2 < el.RR2).mean(), "wilcoxon_stat": w2.statistic,
         "wilcoxon_p": w2.pvalue}])
    bench["same_direction_as_ichinose_2021"] = bench.mean_RT_pct < bench.mean_RR_pct
    bench.to_csv(OUT / "benchmark_ichinose_targeted_vs_random.csv", index=False, float_format="%.5f")
    log("\nBenchmark vs Ichinose et al. (2021):\n" + bench.to_string(float_format=lambda v: f"{v:.4f}"))

    # ---------------------------------------------------------------- key players
    loss = pd.DataFrame(loss_rows).merge(el[["match_id", "team_id", "window"]],
                                         on=["match_id", "team_id", "window"])
    loss["player"] = loss.player_id.map(names)
    team_names = passes.drop_duplicates("team_id").set_index("team_id")["team"]
    loss["team"] = loss.team_id.map(team_names)
    loss.to_csv(OUT / "key_player_loss_by_window.csv", index=False, float_format="%.5f")
    rank = loss.groupby(["player_id", "player", "team"]).agg(
        windows=("key_player_loss", "size"), mean_loss_pct=("key_player_loss", lambda s: 100 * s.mean()),
        max_loss_pct=("key_player_loss", lambda s: 100 * s.max()),
        times_top_betweenness=("is_top_betweenness", "sum"),
        mean_betweenness=("betweenness", "mean")).reset_index()
    rank = rank[rank.windows >= 10].sort_values("mean_loss_pct", ascending=False)
    rank.to_csv(OUT / "key_player_ranking.csv", index=False, float_format="%.4f")
    top = rank.head(20).set_index(rank.head(20).player + " (" + rank.head(20).team + ")")["mean_loss_pct"]
    bar_chart(top, "Players whose removal costs the most efficiency (mean over ≥10 windows)",
              OUT / "top20_key_player_loss.png", horizontal=True, ylabel="Mean efficiency loss (%)",
              fmt="{:.1f}", color=PALETTE["purple"])
    log("\nTop 10 key players (mean efficiency loss when removed):")
    log(rank.head(10).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    team_dep = el.groupby("team").agg(windows=("RT_pct", "size"), RT_pct=("RT_pct", "mean"),
                                      RR_pct=("RR_pct", "mean"),
                                      dependence_pct=("dependence_pct", "mean")).sort_values("dependence_pct")
    team_dep.to_csv(OUT / "team_dependence.csv", float_format="%.3f")
    bar_chart(team_dep.dependence_pct.sort_values(ascending=False),
              "Teams: key-player dependence R_R − R_T (percentage points)", OUT / "team_dependence.png",
              horizontal=True, ylabel="Dependence (pp)", fmt="{:.2f}", color=PALETTE["amber"])

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(el.RR_pct, el.RT_pct, s=10, alpha=0.5, color=PALETTE["purple"])
    lo = min(el.RR_pct.min(), el.RT_pct.min())
    ax.plot([lo, 100], [lo, 100], ls="--", color=PALETTE["grey"], label="targeted = random")
    ax.set_xlabel("Random removal R_R (%)")
    ax.set_ylabel("Targeted removal R_T (%)")
    ax.set_title(f"Below the line = targeted removal hurts more\n"
                 f"({100 * (el.RT < el.RR).mean():.0f}% of windows)")
    ax.legend()
    savefig(fig, OUT / "scatter_targeted_vs_random.png")
    hist(el.dependence_pct, "Key-player dependence R_R − R_T", OUT / "hist_dependence.png",
         "Percentage points", vlines=[(0, "no dependence")])
    hist(el.RT_pct, "Targeted retained efficiency R_T", OUT / "hist_RT.png", "R_T (%)")

    fig, ax = plt.subplots(figsize=(7, 4.8))
    data = [el.RT_pct, el.RR_pct, el.RT2_pct, el.RR2_pct]
    ax.boxplot(data, tick_labels=["R_T (1)", "R_R (1)", "R_T (2)", "R_R (2)"])
    ax.set_ylabel("Retained efficiency (%)")
    ax.set_title("One- and two-player removal: targeted vs random")
    savefig(fig, OUT / "boxplot_removal_ratios.png")

    med = el.pressure_share.median()
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.boxplot([el.loc[el.pressure_share <= med, "RT_pct"], el.loc[el.pressure_share > med, "RT_pct"]],
               tick_labels=["pressure ≤ median", "pressure > median"])
    ax.set_ylabel("R_T (%)")
    ax.set_title("Targeted retained efficiency by pressure (median split)")
    savefig(fig, OUT / "boxplot_RT_by_pressure.png")

    correlation_outputs(el, ["RT_pct", "RR_pct", "dependence_pct", "global_efficiency", "density",
                             "grund_centralisation", "n_players", "top_betweenness", "pass_eff",
                             "xt_over_expected", "decision_value", "net_xt_per_possession",
                             "pressure_share", "n_open_play_attempts"],
                        "Network metrics and window metrics: correlation", OUT, "network_metrics")

    # Example network: the window with the largest dependence
    ex = el.sort_values("dependence_pct", ascending=False).iloc[0]
    g = comp[(comp.match_id == ex.match_id) & (comp.team_id == ex.team_id) & (comp.window == ex.window)]
    pos = pd.concat([g[["player_id", "x", "y"]],
                     g[["recipient_id", "end_x", "end_y"]].set_axis(["player_id", "x", "y"], axis=1)]
                    ).groupby("player_id")[["x", "y"]].mean()
    ew = g.groupby(["player_id", "recipient_id"]).p.sum()
    fig, ax, _ = draw_pitch(figsize=(10, 7))
    for (a, b), w in ew.items():
        if a in pos.index and b in pos.index:
            ax.plot([pos.at[a, "x"], pos.at[b, "x"]], [pos.at[a, "y"], pos.at[b, "y"]],
                    color=PALETTE["blue"], lw=0.6 + 1.2 * w, alpha=0.6, zorder=3)
    for pid, r in pos.iterrows():
        star = pid == ex.top_betweenness_player
        ax.scatter(r.x, r.y, s=380, color=PALETTE["red"] if star else PALETTE["teal"],
                   edgecolor="black", zorder=4)
        ax.text(r.x, r.y - 3.2, str(names.get(pid, pid)).split()[-1], ha="center", fontsize=8, zorder=5)
    ax.set_title(f"{ex.team} vs {ex.opponent}, window {int(ex.window)}: most dependent network\n"
                 f"R_T = {ex.RT_pct:.1f}%, R_R = {ex.RR_pct:.1f}% (red = top betweenness player)")
    savefig(fig, OUT / "example_network_most_dependent.png")
    log.close()


if __name__ == "__main__":
    main()
