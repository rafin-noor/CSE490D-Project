"""Shared helpers: folders, logging, JSON I/O, coordinates and plotting."""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": C.FIG_DPI,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "font.size": 10,
})

PALETTE = {"blue": "#185FA5", "teal": "#0F6E56", "red": "#B0412B",
           "amber": "#BA7517", "purple": "#534AB7", "grey": "#7A7A76"}


# ------------------------------------------------------------------ folders
def phase_dir(name: str) -> Path:
    """Return outputs/<name>/ (created if needed)."""
    d = C.OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_dirs() -> None:
    for d in (C.RAW_DIR, C.PROC_DIR, C.OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ logging
class Logger:
    """Prints to the terminal and writes the same lines to a txt file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "w", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, *parts) -> None:
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def section(self, title: str) -> None:
        self("")
        self("=" * 78)
        self(title)
        self("=" * 78)

    def close(self) -> None:
        self(f"\n[done in {time.time() - self.t0:.1f} s]")
        self.fh.close()


# ------------------------------------------------------------------ JSON I/O
def read_json_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_json_gz(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f)
    tmp.replace(path)


def load_pickle(name: str) -> pd.DataFrame:
    path = C.PROC_DIR / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found. Run the earlier pipeline steps first "
            f"(see README.md: python run_all.py).")
    return pd.read_pickle(path)


def save_pickle(df: pd.DataFrame, name: str) -> Path:
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    path = C.PROC_DIR / f"{name}.pkl"
    df.to_pickle(path)
    return path


# ------------------------------------------------------------------ geometry
def to_metres(xy):
    """StatsBomb (120 x 80 yards) -> metres (105 x 68). Accepts [x, y] or array (n, 2)."""
    arr = np.asarray(xy, dtype=float)
    scale = np.array([C.PITCH_LENGTH / C.SB_LENGTH, C.PITCH_WIDTH / C.SB_WIDTH])
    return arr * scale


def xt_cell(x, y):
    """Index (ix, iy) of the 16 x 12 xT grid for coordinates in metres."""
    ix = np.clip((np.asarray(x) / C.PITCH_LENGTH * C.XT_BINS_X).astype(int), 0, C.XT_BINS_X - 1)
    iy = np.clip((np.asarray(y) / C.PITCH_WIDTH * C.XT_BINS_Y).astype(int), 0, C.XT_BINS_Y - 1)
    return ix, iy


# ------------------------------------------------------------------ plotting
def savefig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def draw_pitch(ax=None, figsize=(9, 6)):
    """Draw a 105 x 68 m pitch with mplsoccer if available, else plain lines."""
    try:
        from mplsoccer import Pitch
        pitch = Pitch(pitch_type="custom", pitch_length=C.PITCH_LENGTH,
                      pitch_width=C.PITCH_WIDTH, line_color="#555555", line_zorder=2)
        if ax is None:
            fig, ax = pitch.draw(figsize=figsize)
        else:
            fig = ax.figure
            pitch.draw(ax=ax)
        return fig, ax, pitch
    except Exception:  # fallback without mplsoccer
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        L, W = C.PITCH_LENGTH, C.PITCH_WIDTH
        ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], color="#555555")
        ax.plot([L / 2, L / 2], [0, W], color="#555555")
        ax.set_xlim(-2, L + 2)
        ax.set_ylim(-2, W + 2)
        ax.set_aspect("equal")
        ax.axis("off")
        return fig, ax, None


def pitch_heatmap(values, title: str, path: Path, cmap="Blues", fmt="{:.2f}",
                  annotate=True, cbar_label=""):
    """values: array (12, 16) = (y bins, x bins) on the xT grid."""
    fig, ax, _ = draw_pitch(figsize=(10, 6.8))
    extent = [0, C.PITCH_LENGTH, 0, C.PITCH_WIDTH]
    im = ax.imshow(values, extent=extent, origin="lower", cmap=cmap, alpha=0.85,
                   aspect="auto", zorder=1)
    if annotate:
        ny, nx = values.shape
        for iy in range(ny):
            for ix in range(nx):
                v = values[iy, ix]
                if np.isfinite(v):
                    ax.text((ix + 0.5) * C.PITCH_LENGTH / nx, (iy + 0.5) * C.PITCH_WIDTH / ny,
                            fmt.format(v), ha="center", va="center", fontsize=6.5, zorder=3)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(cbar_label)
    ax.set_title(title)
    savefig(fig, path)


def correlation_outputs(df: pd.DataFrame, cols, title: str, out_dir: Path, stem: str,
                        method="pearson"):
    """Save the correlation matrix (csv) and an annotated heatmap (png)."""
    cols = [c for c in cols if c in df.columns]
    data = df[cols].apply(pd.to_numeric, errors="coerce")
    data = data.loc[:, data.std(skipna=True) > 0]   # drop constant columns
    corr = data.corr(method=method)
    corr.to_csv(out_dir / f"{stem}_correlation_matrix.csv", float_format="%.4f")

    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(6, 0.75 * n + 2), max(5, 0.65 * n + 1.5)))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.index)
    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label=f"{method.title()} r")
    ax.set_title(title)
    savefig(fig, out_dir / f"{stem}_correlation_heatmap.png")
    return corr


def bar_chart(series: pd.Series, title: str, path: Path, xlabel="", ylabel="Count",
              color=None, horizontal=False, annotate=True, fmt="{:,.0f}"):
    fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(series) + 1.5)) if horizontal else (9, 5))
    color = color or PALETTE["blue"]
    if horizontal:
        s = series[::-1]
        if isinstance(color, (list, tuple)):
            color = list(color)[::-1]
        bars = ax.barh(s.index.astype(str), s.values, color=color)
        ax.set_xlabel(ylabel)
        ax.set_ylabel(xlabel)
    else:
        bars = ax.bar(series.index.astype(str), series.values, color=color)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    if annotate:
        for b in bars:
            v = b.get_width() if horizontal else b.get_height()
            if horizontal:
                ax.text(v, b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8)
            else:
                ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    savefig(fig, path)


def hist(series, title: str, path: Path, xlabel: str, bins=40, color=None, vlines=None):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    vals = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
    ax.hist(vals, bins=bins, color=color or PALETTE["blue"], alpha=0.85, edgecolor="white")
    for v, lab in (vlines or []):
        ax.axvline(v, color=PALETTE["red"], ls="--", lw=1.2)
        ax.text(v, ax.get_ylim()[1] * 0.97, f" {lab}", color=PALETTE["red"], fontsize=8, va="top",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_title(title)
    savefig(fig, path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
