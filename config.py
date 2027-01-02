"""
Settings for the CSE490D project
"Passing Under Pressure and Network Resilience in Football".

NOTHING about how players or the ball move is typed in here. Running speed, reaction
times, the spread of arrival times, ball travel times and the pressure distances are all
MEASURED from the matches in phase 3 and saved in data/processed/measured_values.json.

What is left in this file: which matches to use, the size of a football pitch, the names
StatsBomb uses, and how strict and how often repeated the calculations are.
"""
from pathlib import Path

# ------------------------------------------------------------------ folders
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"            # downloaded StatsBomb files (gzip JSON)
PROC_DIR = ROOT / "data" / "processed"     # clean tables and measured values
OUT_DIR = ROOT / "outputs"                 # figures, csv and txt results
FINAL_DIR = OUT_DIR / "FINAL"              # the two outputs and the verdict

# ------------------------------------------------------------------ data
STATSBOMB_RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
TOURNAMENTS = {
    "euro2020": {"competition_id": 55, "season_id": 43, "label": "Euro 2020"},
    "euro2024": {"competition_id": 55, "season_id": 282, "label": "Euro 2024"},
    "wc2022": {"competition_id": 43, "season_id": 106, "label": "World Cup 2022"},
}
FIT_TAG = "euro2020"                       # all values are measured here
TEST_TAGS = ["euro2024", "wc2022"]         # the model is tested here and the teams are judged here
MAIN_TAG = "euro2024"                      # the tournament the verdicts are about
DOWNLOAD_WORKERS = 8
DOWNLOAD_RETRIES = 4

# ------------------------------------------------------------------ pitch (definitions)
SB_LENGTH, SB_WIDTH = 120.0, 80.0          # StatsBomb's own units
PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0    # metres, UEFA and FIFA tournament pitches
BOX_DEPTH, BOX_WIDTH = 16.5, 40.32         # metres, Laws of the Game

# ------------------------------------------------------------------ StatsBomb names
SET_PIECES = ["Corner", "Free Kick", "Throw-in", "Kick Off", "Goal Kick"]
NOT_JUDGEABLE = ["Unknown", "Injury Clearance", "Pass Offside"]
OUT_OF_PLAY = "Out"                        # a pass that leaves the pitch counts as a failed pass

# ------------------------------------------------------------------ definitions used when measuring
TOP_SPEED_PERCENTILE = 95    # "top running speed" = the speed only 1 in 20 long runs beats
MIN_RUN_METRES = 10          # a "long run" with the ball
PHOTO_GAP = (0.3, 3.0)       # seconds between two photos, used only to test own velocities

# ------------------------------------------------------------------ 10-minute windows (proposal, section 4.1)
WINDOW_MINUTES = 10
MORE_THAN_HALF = 0.5         # high pressure = more than half of the passes are under pressure
ENOUGH = (20, 10, 0.5)       # a window counts with at least 20 completed passes, 10 passes in use, and photos for half
ENOUGH_LOOSE, ENOUGH_STRICT = (15, 8, 0.4), (25, 12, 0.6)                 # the same rule, tried looser and stricter
ATTACKS = ["Regular Play", "From Counter", "From Keeper", "From Goal Kick", "From Throw In"]     # open-play possessions
MIN_PLAYER_MINUTES = 180     # two full matches, for the table of players

# ------------------------------------------------------------------ verdict
# "Luck" is everything that makes a team's score go up and down from match to match.
LUCK_CLEAR = 1               # GOOD / BAD if luck alone does this less than 1 time in 100
LUCK_PROBABLE = 5            # PROBABLY GOOD / PROBABLY BAD if less than 5 times in 100

# ------------------------------------------------------------------ repeats
N_RESAMPLES = 40             # times the values are measured again on resampled matches
N_SHUFFLES = 1000            # shuffled networks per team and match
N_BOOTSTRAP = 1000           # times the passes of a window are drawn again
CV_REPEATS, CV_FOLDS = 10, 5 # models 1 to 3: whole matches are held out, 10 times 5 groups
SEED = 490

# ------------------------------------------------------------------ expected threat grid
XT_BINS_X, XT_BINS_Y = 16, 12

FIG_DPI = 150
