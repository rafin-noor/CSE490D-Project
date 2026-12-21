"""Weighted passing networks, global efficiency and node-removal ratios (Section 4.5)."""
from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np


def distance_matrix(nodes, edges: dict) -> np.ndarray:
    """edges: {(i, j): weight}. Distance = 1 / weight; no edge = inf."""
    idx = {n: k for k, n in enumerate(nodes)}
    D = np.full((len(nodes), len(nodes)), np.inf)
    np.fill_diagonal(D, 0.0)
    for (a, b), w in edges.items():
        if w > 0:
            D[idx[a], idx[b]] = 1.0 / w
    return D


def shortest_paths(D: np.ndarray) -> np.ndarray:
    """Floyd-Warshall on a small dense matrix."""
    S = D.copy()
    for k in range(len(S)):
        S = np.minimum(S, S[:, k:k + 1] + S[k:k + 1, :])
    return S


def efficiency_sum(D: np.ndarray, keep: np.ndarray | None = None) -> float:
    """Σ_{i≠j} 1/d_ij over the kept nodes (unreachable pairs contribute 0)."""
    if keep is not None:
        D = D[np.ix_(keep, keep)]
    if len(D) < 2:
        return 0.0
    S = shortest_paths(D)
    with np.errstate(divide="ignore"):
        inv = 1.0 / S
    np.fill_diagonal(inv, 0.0)
    inv[~np.isfinite(inv)] = 0.0
    return float(inv.sum())


def global_efficiency(D: np.ndarray, n_original: int, keep=None) -> float:
    """E = 1/(N(N-1)) Σ 1/d_ij, with N the ORIGINAL number of players."""
    return efficiency_sum(D, keep) / (n_original * (n_original - 1))


def betweenness(nodes, edges: dict) -> dict:
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for (a, b), w in edges.items():
        if w > 0:
            G.add_edge(a, b, distance=1.0 / w)
    return nx.betweenness_centrality(G, weight="distance", normalized=True)


def grund_centralisation(pass_counts: dict) -> float:
    """Σ (max - n_i) / ((N - 1) Σ n_i): 0 = passes spread evenly (Lecture 2, class notebook)."""
    n = np.array(list(pass_counts.values()), float)
    if len(n) < 2 or n.sum() == 0:
        return np.nan
    return float((n.max() - n).sum() / ((len(n) - 1) * n.sum()))


def analyse_network(nodes: list, edges: dict, pass_counts: dict) -> tuple[dict, list]:
    N = len(nodes)
    D = distance_matrix(nodes, edges)
    E0 = global_efficiency(D, N)
    bc = betweenness(nodes, edges)
    v_star = max(bc, key=bc.get)
    idx = {n: k for k, n in enumerate(nodes)}
    all_idx = np.arange(N)

    loss_rows, ratios = [], {}
    for v in nodes:
        keep = all_idx[all_idx != idx[v]]
        r = global_efficiency(D, N, keep) / E0 if E0 > 0 else np.nan
        ratios[v] = r
        loss_rows.append({"player_id": v, "betweenness": bc[v], "retained": r,
                          "key_player_loss": 1 - r if np.isfinite(r) else np.nan,
                          "is_top_betweenness": v == v_star})
    R_T = ratios[v_star]
    R_R = float(np.nanmean(list(ratios.values())))

    # two-player removal (sensitivity): targeted order vs all random pairs
    rest = [n for n in nodes if n != v_star]
    sub_edges = {k: w for k, w in edges.items() if v_star not in k}
    bc2 = betweenness(rest, sub_edges)
    v2 = max(bc2, key=bc2.get)
    keep2 = all_idx[~np.isin(all_idx, [idx[v_star], idx[v2]])]
    R_T2 = global_efficiency(D, N, keep2) / E0 if E0 > 0 else np.nan
    pair_vals = [global_efficiency(D, N, all_idx[~np.isin(all_idx, [idx[a], idx[b]])]) / E0
                 for a, b in combinations(nodes, 2)] if E0 > 0 else [np.nan]
    R_R2 = float(np.nanmean(pair_vals))

    n_edges = sum(1 for w in edges.values() if w > 0)
    out = {
        "n_players": N, "n_edges": n_edges,
        "density": n_edges / (N * (N - 1)),
        "global_efficiency": E0,
        "top_betweenness_player": v_star, "top_betweenness": bc[v_star],
        "RT": R_T, "RR": R_R, "dependence": R_R - R_T,
        "RT2": R_T2, "RR2": R_R2, "dependence2": R_R2 - R_T2,
        "grund_centralisation": grund_centralisation(pass_counts),
    }
    return out, loss_rows
