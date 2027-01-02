"""
PHASE 1 - Download the StatsBomb open data (only files that are missing).

For each tournament: the match list, and for every match its events, its 360 photos and its
line-ups (for the names players are known by).
Files are stored as gzip JSON in data/raw/<tournament>/. If the connection drops, run it
again: it continues where it stopped.

Results: outputs/01_download/
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import config as C
from src.utils import Logger, bar_chart, label, phase_dir, read_json_gz, write_json_gz

OUT = phase_dir("01_download")
KINDS = ["events", "three-sixty", "lineups"]


def fetch(url: str):
    for attempt in range(C.DOWNLOAD_RETRIES):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            time.sleep(2 * (attempt + 1))
    return None


def get_file(job) -> dict:
    tag, kind, match_id = job
    path = C.RAW_DIR / tag / kind / f"{match_id}.json.gz"
    status = "already here"
    if not (path.exists() and path.stat().st_size > 0):
        data = fetch(f"{C.STATSBOMB_RAW}/{kind}/{match_id}.json")
        status = "missing" if data is None else "downloaded"
        if data is not None:
            write_json_gz(data, path)
    return {"tournament": label(tag), "kind": kind, "match_id": match_id, "status": status,
            "megabytes": path.stat().st_size / 1e6 if path.exists() else 0.0}


def main():
    log = Logger(OUT / "download_log.txt", "PHASE 1 - DOWNLOAD STATSBOMB OPEN DATA")
    rows = []
    for tag, info in C.TOURNAMENTS.items():
        path = C.RAW_DIR / tag / "matches.json.gz"
        if not path.exists():
            data = fetch(f"{C.STATSBOMB_RAW}/matches/{info['competition_id']}/{info['season_id']}.json")
            if data is None:
                sys.exit(f"Could not download the match list of {info['label']}. Check your connection and run again.")
            write_json_gz(data, path)
        ids = sorted(m["match_id"] for m in read_json_gz(path))
        log(f"{info['label']}: {len(ids)} matches")
        jobs = [(tag, kind, i) for i in ids for kind in KINDS]
        with ThreadPoolExecutor(C.DOWNLOAD_WORKERS) as pool:
            for n, row in enumerate(pool.map(get_file, jobs), 1):
                rows.append(row)
                if n % 50 == 0 or n == len(jobs):
                    log(f"   {n} of {len(jobs)} files ready")

    files = pd.DataFrame(rows)
    files.to_csv(OUT / "file_list.csv", index=False, float_format="%.3f")
    summary = files.groupby(["tournament", "kind"], sort=False).agg(
        files=("match_id", "size"), missing=("status", lambda s: int(s.eq("missing").sum())),
        megabytes=("megabytes", "sum")).reset_index()
    summary.to_csv(OUT / "download_summary.csv", index=False, float_format="%.1f")
    log("")
    log.table(summary, 1)
    s = summary.set_index(summary.tournament + ", " + summary.kind.replace({"three-sixty": "360 photos", "lineups": "line-ups"})).megabytes
    bar_chart(s, "Downloaded files", OUT / "file_sizes.png", "megabytes on disk", "{:.0f}")
    log.close()
    if summary.missing.sum():
        sys.exit("Some files are missing. Run `python run_all.py` again to fetch them.")


if __name__ == "__main__":
    main()
