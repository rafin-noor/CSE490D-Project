"""Passing networks: how much is left if a team loses its most important player?

Players are points and completed passes are the links between them. A link is shorter when
more passes go along it (each pass counts with its completion chance, so safe links count
more). Network efficiency is the average of 1 / shortest path over all pairs of players.

All functions take a stack of networks (networks x players x players), so a thousand
shuffled networks are handled in one go.
"""
from __future__ import annotations

import numpy as np


def network(passer, receiver, weight, n_players: int) -> np.ndarray:
    """Link strengths. `receiver` has one row per network; passer and weight are shared."""
    receiver = np.atleast_2d(receiver)
    s = len(receiver)
    index = (np.arange(s)[:, None] * n_players + passer) * n_players + receiver
    w = np.broadcast_to(weight, receiver.shape)
    return np.bincount(index.ravel(), w.ravel(), minlength=s * n_players ** 2).reshape(s, n_players, n_players)


def efficiency(W: np.ndarray) -> np.ndarray:
    """Sum of 1 / shortest path over all ordered pairs (pairs without a path add nothing)."""
    n = W.shape[1]
    with np.errstate(divide="ignore"):
        D = 1.0 / W                                   # strong link = short distance, no link = infinite
    D[:, np.arange(n), np.arange(n)] = 0
    for k in range(n):                                # Floyd-Warshall: is the way through k shorter?
        np.minimum(D, D[:, :, k, None] + D[:, None, k, :], out=D)
    with np.errstate(divide="ignore"):
        inv = 1.0 / D
    inv[:, np.arange(n), np.arange(n)] = 0
    return inv.sum((1, 2))


def share_kept(W: np.ndarray) -> np.ndarray:
    """Share of the efficiency that is left after taking out each player in turn."""
    n, full = W.shape[1], efficiency(W)
    left = np.empty((len(W), n))
    for v in range(n):
        keep = np.delete(np.arange(n), v)
        left[:, v] = efficiency(W[:, keep][:, :, keep])
    return left / full[:, None]


def shuffle_receivers(passer, receiver, n_shuffles: int, rng) -> np.ndarray:
    """Random networks with the same passes made and received by every player.
    A pass to oneself is repaired by swapping receivers with another random pass."""
    passer = np.asarray(passer)
    out = np.empty((n_shuffles, len(passer)), dtype=np.int64)
    for s in range(n_shuffles):
        r = rng.permutation(receiver)
        while True:
            wrong = np.flatnonzero(r == passer)
            if len(wrong) == 0:
                break
            for i, j in zip(wrong, rng.integers(0, len(r), len(wrong))):
                if r[j] != passer[i] and r[i] != passer[j]:
                    r[i], r[j] = r[j], r[i]
        out[s] = r
    return out
