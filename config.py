"""
Project configuration for CSE490D:
"Pressure-Conditioned Passing Efficiency, Network Resilience, and Attacking
Performance in Football".

Every number that the proposal fixes (competition IDs, model constants,
window length, eligibility rules, bootstrap size ...) lives here, so the
scripts never hard-code them.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Folders (everything is relative to this file, so the project can be moved)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # downloaded StatsBomb JSON (gzip)
PROC_DIR = DATA_DIR / "processed"     # cleaned pandas tables (.pkl)
OUT_DIR = ROOT / "outputs"            # figures, csv and txt results

# --------------------------------------------------------------------------
# Data source: Hudl StatsBomb Open Data (GitHub)
# --------------------------------------------------------------------------
STATSBOMB_RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

TOURNAMENTS = {
    # tag: (competition_id, season_id, role in the study)
    "euro2020": {"competition_id": 55, "season_id": 43, "role": "fitting"},
    "euro2024": {"competition_id": 55, "season_id": 282, "role": "analysis"},
}
FIT_TAG = "euro2020"
ANALYSIS_TAG = "euro2024"

DOWNLOAD_WORKERS = 8        # parallel downloads
DOWNLOAD_RETRIES = 4

# --------------------------------------------------------------------------
# Pitch geometry. StatsBomb uses a 120 x 80 yard frame; we convert to metres.
# --------------------------------------------------------------------------
SB_LENGTH, SB_WIDTH = 120.0, 80.0
PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0
FINAL_THIRD_X = PITCH_LENGTH * 2 / 3   # 70 m

# --------------------------------------------------------------------------
# Cleaning rules (Section 3 and 4.1 of the proposal)
# --------------------------------------------------------------------------
SET_PIECE_PASS_TYPES = ["Corner", "Free Kick", "Throw-in", "Kick Off", "Goal Kick"]
# Pass outcomes that a control model cannot judge -> removed from the model
UNJUDGEABLE_OUTCOMES = ["Unknown", "Injury Clearance", "Pass Offside", "Out"]
FAILED_OUTCOMES = ["Incomplete"]     # k = 0 ; no outcome field = completed (k = 1)

# Possessions counted in the denominator of xT per possession
ELIGIBLE_POSSESSION_PATTERNS = ["Regular Play", "From Counter", "From Keeper",
                                "From Goal Kick", "From Throw In"]

COVERAGE_SAMPLES = 5          # points checked along passer -> target line
STRICT_COVERAGE_MARGIN = 3.0  # metres inside the visible area (sensitivity)
PRESSURE_RADIUS = 2.0         # opponent within 2 m of the passer = pressured pass
HIGH_PRESSURE_SHARE = 0.5     # window is "high pressure" if > 50 % of passes pressured

# --------------------------------------------------------------------------
# Match windows (Section 4.1)
# --------------------------------------------------------------------------
WINDOW_MINUTES = 10
ROLLING_OFFSET_MINUTES = 5    # sensitivity: windows shifted by 5 minutes

# Eligibility of a team-window
MIN_COMPLETED_PASSES = 20
MIN_ASSESSABLE_PASSES = 10
MIN_FRAME_SHARE = 0.50
# Threshold sensitivity sets: (completed, assessable, frame share)
ELIGIBILITY_SENSITIVITY = {
    "loose": (15, 8, 0.40),
    "main": (MIN_COMPLETED_PASSES, MIN_ASSESSABLE_PASSES, MIN_FRAME_SHARE),
    "strict": (25, 12, 0.60),
}

# --------------------------------------------------------------------------
# Pass-probability model (Section 4.2; Lectures 9 and 10)
# --------------------------------------------------------------------------
REACTION_TIME = 0.7     # s   (Lecture 9)
MAX_SPEED = 5.0         # m/s (Lecture 9)
BALL_SPEED = 15.0       # m/s fallback when the duration is missing (Lecture 9)
MIN_BALL_SPEED, MAX_BALL_SPEED = 3.0, 40.0   # outside this, duration is "implausible"
SPEARMAN_SIGMA = 0.45   # s      (Spearman et al., 2017)
SPEARMAN_LAMBDA = 4.30  # 1/s    (Spearman et al., 2017)
INTEGRATION_DT = 0.02   # s
INTEGRATION_HORIZON = 10.0  # s after the ball arrives

# Grid search for sigma and lambda (coarse, then a finer grid around the best)
SIGMA_GRID = [0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85, 1.00, 1.20]
LAMBDA_GRID = [0.5, 1.0, 2.0, 3.0, 4.3, 6.0, 8.0, 11.0, 15.0, 20.0, 30.0]
FINE_STEPS = 7
GRID_SEARCH_MAX_PASSES = None    # set e.g. 20000 to fit on a random subsample (None = all passes)
CALIBRATION_BINS = 10
PATH_FRACTIONS = [0.25, 0.5, 0.75]   # sensitivity: control checked along the path
# Logistic recalibration of p, fitted on Euro 2020 only (see README). Set False to
# use the raw physics-model p everywhere (reported as a sensitivity in any case).
USE_RECALIBRATION = True

# --------------------------------------------------------------------------
# Expected threat (Section 4.3; Lectures 7 and 8; Karun Singh's method)
# --------------------------------------------------------------------------
XT_BINS_X, XT_BINS_Y = 16, 12
XT_MAX_ITER = 100
XT_TOL = 1e-7

# --------------------------------------------------------------------------
# Window metrics, bootstrap, networks and statistics
# --------------------------------------------------------------------------
BOOTSTRAP_REPS = 1000
CI_LEVEL = 0.95
MIN_NETWORK_PLAYERS = 4
MIN_PLAYER_MINUTES = 180      # per-90 player tables
CV_FOLDS = 5
CV_REPEATS = 10
RANDOM_SEED = 490

# Figures
FIG_DPI = 150
