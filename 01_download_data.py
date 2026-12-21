"""
PHASE 1 - Download and cache the StatsBomb open data.

For Euro 2020 (fitting) and Euro 2024 (analysis) this script downloads
  * the match list           data/matches/55/<season>.json
  * events for every match    data/events/<match_id>.json
  * lineups for every match   data/lineups/<match_id>.json
  * 360 freeze frames         data/three-sixty/<match_id>.json
and stores them as gzip JSON in data/raw/<tournament>/.

It only downloads files that are missing, so it is safe to re-run after a
network failure (it continues where it stopped). About 1 GB of raw JSON is
fetched once (about 200 MB on disk after gzip).

Outputs: outputs/01_download/download_log.txt, file_inventory.csv,
         file_sizes_by_tournament.png
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

import config as C
from src.utils import Logger, PALETTE, ensure_dirs, phase_dir, read_json_gz, savefig, write_json_gz

import matplotlib.pyplot as plt

OUT = phase_dir("01_download")


def fetch_json(url: str):
    """GET a JSON file with retries. Returns (data, error_message)."""
    last = ""
    for attempt in range(C.DOWNLOAD_RETRIES):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None, "404 not found"
            r.raise_for_status()
            return r.json(), ""
        except Exception as exc:  # network hiccup -> wait and retry
            last = str(exc)
            time.sleep(2 * (attempt + 1))
    return None, last


def download_one(kind: str, tag: str, match_id: int):
    path = C.RAW_DIR / tag / kind / f"{match_id}.json.gz"
    if path.exists() and path.stat().st_size > 0:
        return kind, match_id, "cached", path.stat().st_size
    data, err = fetch_json(f"{C.STATSBOMB_RAW}/{kind}/{match_id}.json")
    if data is None:
        return kind, match_id, f"missing ({err})", 0
    write_json_gz(data, path)
    return kind, match_id, "downloaded", path.stat().st_size


def main():
    ensure_dirs()
    log = Logger(OUT / "download_log.txt")
    log.section("PHASE 1 - DOWNLOAD STATSBOMB OPEN DATA")
    rows = []
    for tag, info in C.TOURNAMENTS.items():
        comp, season = info["competition_id"], info["season_id"]
        mpath = C.RAW_DIR / tag / "matches.json.gz"
        if not mpath.exists():
            data, err = fetch_json(f"{C.STATSBOMB_RAW}/matches/{comp}/{season}.json")
            if data is None:
                log(f"ERROR: could not download the match list for {tag}: {err}")
                sys.exit(1)
            write_json_gz(data, mpath)
        matches = read_json_gz(mpath)
        ids = sorted(m["match_id"] for m in matches)
        log(f"{tag}: competition {comp}, season {season} -> {len(ids)} matches ({info['role']})")

        jobs = [(k, tag, mid) for mid in ids for k in ("events", "lineups", "three-sixty")]
        done = 0
        with ThreadPoolExecutor(max_workers=C.DOWNLOAD_WORKERS) as pool:
            futures = [pool.submit(download_one, *j) for j in jobs]
            for fut in as_completed(futures):
                kind, mid, status, size = fut.result()
                rows.append({"tournament": tag, "kind": kind, "match_id": mid,
                             "status": status, "bytes_gz": size})
                done += 1
                if done % 30 == 0 or done == len(jobs):
                    log(f"  {tag}: {done}/{len(jobs)} files ready")

    inv = pd.DataFrame(rows).sort_values(["tournament", "kind", "match_id"])
    inv.to_csv(OUT / "file_inventory.csv", index=False)

    log.section("SUMMARY")
    summary = inv.assign(ok=~inv.status.str.startswith("missing")).groupby(
        ["tournament", "kind"]).agg(files=("match_id", "size"), available=("ok", "sum"),
                                    mb_on_disk=("bytes_gz", lambda s: s.sum() / 1e6))
    log(summary.round(1).to_string())
    missing = inv[inv.status.str.startswith("missing")]
    if len(missing):
        log(f"\n{len(missing)} files are missing (listed in file_inventory.csv). "
            f"Matches without 360 data are handled later and reported as exclusions.")
    summary.round(2).to_csv(OUT / "download_summary.csv")

    # Figure: disk size per tournament and file type
    pivot = summary["mb_on_disk"].unstack()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    pivot.plot.bar(ax=ax, color=[PALETTE["blue"], PALETTE["grey"], PALETTE["teal"]])
    ax.set_ylabel("MB on disk (gzip)")
    ax.set_xlabel("")
    ax.set_title("Downloaded StatsBomb files by tournament and type")
    plt.setp(ax.get_xticklabels(), rotation=0)
    savefig(fig, OUT / "file_sizes_by_tournament.png")
    log.close()


if __name__ == "__main__":
    main()
