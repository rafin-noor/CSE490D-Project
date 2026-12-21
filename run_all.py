"""
Run the whole CSE490D pipeline in order.

    python run_all.py                 # every phase (downloads only missing files)
    python run_all.py --from 4        # start at phase 4 (earlier outputs must exist)
    python run_all.py --only 8        # run a single phase
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES = [
    (1, "01_download_data.py", "Download and cache StatsBomb data"),
    (2, "02_eda_cleaning.py", "Exploratory data analysis and cleaning"),
    (3, "03_fit_xt.py", "Fit the xT grid on Euro 2020"),
    (4, "04_fit_pass_model.py", "Fit the pass-probability model on Euro 2020"),
    (5, "05_score_euro2024.py", "Score Euro 2024 passes (p, PC, ΔxT, VA)"),
    (6, "06_team_windows.py", "Team windows and verdict metrics"),
    (7, "07_network_resilience.py", "Passing networks and retained efficiency"),
    (8, "08_statistical_analysis.py", "Statistical analysis and model comparison"),
    (9, "09_final_report.py", "Final results report"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=1, help="first phase to run (1-9)")
    ap.add_argument("--only", type=int, default=None, help="run just this phase")
    args = ap.parse_args()

    todo = [p for p in PHASES if (p[0] == args.only if args.only else p[0] >= args.start)]
    timings = []
    for num, script, label in todo:
        print(f"\n{'#' * 78}\n# PHASE {num}: {label}  ({script})\n{'#' * 78}", flush=True)
        t0 = time.time()
        res = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
        dt = time.time() - t0
        timings.append((num, label, dt, res.returncode))
        if res.returncode != 0:
            print(f"\nPhase {num} failed (exit code {res.returncode}). Fix the error above and rerun with "
                  f"`python run_all.py --from {num}`.")
            sys.exit(res.returncode)
    print("\nSUMMARY")
    for num, label, dt, rc in timings:
        print(f"  phase {num}: {label:<45} {dt:7.1f} s")
    print(f"  total: {sum(t[2] for t in timings):.1f} s.  Results are in the outputs/ folder; "
          f"start with outputs/09_report/final_results_report.txt")


if __name__ == "__main__":
    main()
