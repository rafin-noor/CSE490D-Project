"""
Run the whole project.

    python run_all.py              every phase (downloads only files that are missing)
    python run_all.py --from 6     start at phase 6 (the earlier phases must have run once)
    python run_all.py --only 11    one phase
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES = {
    1: ("01_download_data.py", "Download the matches"),
    2: ("02_clean_and_explore.py", "Clean the data and look at it"),
    3: ("03_measure_values.py", "Measure speeds, reaction times and pressure distance"),
    4: ("04_pass_model.py", "Finish the pass model and test it"),
    5: ("05_score_passes.py", "Score every pass"),
    6: ("06_output1_passing_under_pressure.py", "OUTPUT 1: passing under pressure"),
    7: ("07_output2_network_resilience.py", "OUTPUT 2: network resilience"),
    8: ("08_supporting_results.py", "Supporting results"),
    9: ("09_final_verdict.py", "The two outputs and the final verdict"),
    10: ("10_research_questions.py", "The four research questions"),
    11: ("11_recheck.py", "Recheck everything"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=1, choices=PHASES, metavar="N")
    ap.add_argument("--only", type=int, choices=PHASES, metavar="N")
    args = ap.parse_args()

    times = []
    for n, (script, title) in PHASES.items():
        if (args.only and n != args.only) or (not args.only and n < args.start):
            continue
        print(f"\n{'#' * 78}\n# PHASE {n} of {len(PHASES)}: {title}\n{'#' * 78}", flush=True)
        t0 = time.time()
        code = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT).returncode
        if code:
            sys.exit(f"\nPhase {n} stopped. Fix the error above, then run: python run_all.py --from {n}")
        times.append((n, title, time.time() - t0))

    print("\nDONE")
    for n, title, seconds in times:
        print(f"  phase {n:>2}  {title:<55}{seconds:6.0f} s")
    print(f"  total {sum(t[2] for t in times) / 60:.1f} minutes. The two outputs and the verdict are in outputs/FINAL/")


if __name__ == "__main__":
    main()
