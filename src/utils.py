"""Shared helpers: folders, log files, saving and loading, and plotting."""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # figures go straight to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

# ------------------------------------------------------------------ colours
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
GOOD, BAD = "#0aac23", "#dc3c3d"
TAG_COLOR = {"euro2020": AQUA, "euro2024": BLUE, "wc2022": ORANGE}
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f2f8ff", "#9dc8f7", "#338ced", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f09a9a", "#b3292b"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",          # comes with matplotlib, so figures look the same on every computer
    "figure.dpi": 110, "savefig.dpi": C.FIG_DPI, "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#bdbdbd",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 12,
    "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2,
})


EXACT = "%.6f"          # for tables that a later phase reads again: rounding twice would change the last digit


def label(tag: str) -> str:
    return C.TOURNAMENTS[tag]["label"]


# ------------------------------------------------------------------ folders and logs
def phase_dir(name: str) -> Path:
    d = C.OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


class Logger:
    """Prints to the terminal and writes the same lines to a txt file."""

    def __init__(self, path: Path, title: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "w", encoding="utf-8")
        self.t0 = time.time()
        self("=" * 78 + f"\n{title}\n" + "=" * 78)

    def __call__(self, text="") -> None:
        print(text, flush=True)
        self.fh.write(str(text) + "\n")

    def table(self, df: pd.DataFrame, decimals: int = 3, index: bool = False) -> None:
        self(df.to_string(index=index, float_format=lambda v: f"{v:.{decimals}f}"))

    def close(self) -> None:
        print(f"[done in {time.time() - self.t0:.0f} s]", flush=True)
        self.fh.close()


def text_table(df: pd.DataFrame, decimals: int = 3) -> str:
    """A table for txt files: words to the left, numbers to the right."""
    columns = []
    for name in df.columns:
        number = pd.api.types.is_numeric_dtype(df[name])
        cells = [name, *(f"{v:.{decimals}f}" if isinstance(v, float) else str(v) for v in df[name])]
        width = max(map(len, cells))
        columns.append([c.rjust(width) if number else c.ljust(width) for c in cells])
    return "\n".join("  ".join(row).rstrip() for row in zip(*columns))


# ------------------------------------------------------------------ files
def read_json_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_json_gz(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f)
    tmp.replace(path)


def save_table(df: pd.DataFrame, name: str) -> None:
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(C.PROC_DIR / f"{name}.pkl")


def load_table(name: str) -> pd.DataFrame:
    path = C.PROC_DIR / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing. Run the earlier phases first: python run_all.py")
    return pd.read_pickle(path)


def save_values(values: dict, name: str) -> None:
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    (C.PROC_DIR / f"{name}.json").write_text(json.dumps(values, indent=2), encoding="utf-8")


def load_values(name: str) -> dict:
    path = C.PROC_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing. Run the earlier phases first: python run_all.py")
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ geometry
def to_metres(xy) -> np.ndarray:
    """StatsBomb units (120 x 80) to metres (105 x 68)."""
    return np.asarray(xy, float) * np.array([C.PITCH_LENGTH / C.SB_LENGTH, C.PITCH_WIDTH / C.SB_WIDTH])


def zone(x, y) -> np.ndarray:
    """own third / middle third / final third / box, for a team attacking to the right."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    third = np.where(x < C.PITCH_LENGTH / 3, "own third",
                     np.where(x < C.PITCH_LENGTH * 2 / 3, "middle third", "final third"))
    box = (x >= C.PITCH_LENGTH - C.BOX_DEPTH) & (np.abs(y - C.PITCH_WIDTH / 2) <= C.BOX_WIDTH / 2)
    return np.where(box, "box", third)


# ------------------------------------------------------------------ figures
def savefig(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_pitch(ax) -> None:
    L, W = C.PITCH_LENGTH, C.PITCH_WIDTH
    kw = dict(color="#9a9a9a", lw=1, zorder=2)
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], **kw)
    ax.plot([L / 2, L / 2], [0, W], **kw)
    for side in (0, 1):
        x0, x1 = (0, C.BOX_DEPTH) if side == 0 else (L - C.BOX_DEPTH, L)
        lo, hi = W / 2 - C.BOX_WIDTH / 2, W / 2 + C.BOX_WIDTH / 2
        ax.plot([x0, x1, x1, x0, x0], [lo, lo, hi, hi, lo], **kw)
    a = np.linspace(0, 2 * np.pi, 80)
    ax.plot(L / 2 + 9.15 * np.cos(a), W / 2 + 9.15 * np.sin(a), **kw)
    ax.set_xlim(-1, L + 1)
    ax.set_ylim(-1, W + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def bar_chart(values: pd.Series, title: str, path: Path, xlabel: str = "", fmt: str = "{:,.0f}", color=BLUE) -> None:
    """Horizontal bars, one value at the end of each bar."""
    s = values.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(s) + 1.3))
    ax.barh(s.index.astype(str), s.values, height=0.62, color=color)
    span = np.nanmax(np.abs(s.values)) or 1
    for i, v in enumerate(s.values):
        ax.text(max(v, 0) + 0.01 * span, i, fmt.format(v), va="center", fontsize=9, color=INK)
    ax.set_xlim(min(0, np.nanmin(s.values) * 1.1), span * 1.14)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(title)
    savefig(fig, path)


def histogram(values, title: str, path: Path, xlabel: str, bins=40, line=None) -> None:
    """One histogram; line = (position, text) draws a dashed reference line."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.hist(pd.Series(values).dropna(), bins=bins, color=BLUE, edgecolor="white", linewidth=0.8)
    ax.grid(axis="y")
    if line:
        ax.axvline(line[0], color=MUTED, ls=(0, (6, 4)), lw=1.5)
        ax.text(line[0], ax.get_ylim()[1] * 0.96, f"  {line[1]}", va="top", fontsize=9.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_title(title)
    savefig(fig, path)


def correlation_outputs(df: pd.DataFrame, title: str, out: Path, stem: str) -> pd.DataFrame:
    """Correlation matrix (csv) and heatmap (png) of the columns of df."""
    data = df.apply(pd.to_numeric, errors="coerce").astype(float)
    data = data.loc[:, data.std() > 0]
    corr = data.corr()
    corr.to_csv(out / f"{stem}_correlation_matrix.csv", float_format="%.3f")
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.72 * n + 2.6, 0.58 * n + 2))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=40, ha="right")
    ax.set_yticks(range(n), corr.index)
    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.75 else INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="correlation")
    ax.set_title(title)
    savefig(fig, out / f"{stem}_correlation_heatmap.png")
    return corr
