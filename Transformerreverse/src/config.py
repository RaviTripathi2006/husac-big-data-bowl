"""Every pre-registered constant (idea.md §5–§7).

This file is hashed into FREEZE.json. Editing it after the freeze makes the WR test refuse to run.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]  # .../Transformerreverse
RAW = ROOT / "data" / "nfl-big-data-bowl-2027"
WORK = ROOT / "work"
INTERIM = WORK / "interim"
MODELS = WORK / "models"
RUNS = WORK / "runs"
RESULTS = WORK / "results"
FREEZE_FILE = ROOT / "FREEZE.json"
RUN_LOG = ROOT / "runs.md"
DUCKDB_MEMORY = "3GB"  # 8 GB machine

SEASONS = (2023, 2024, 2025)

# ---------------------------------------------------------------- §5.1 preprocessing (shared by game + combine)
DT = 0.1                      # s per frame (10 Hz in both sources)
DT_TOL_MS = 5                 # allowed frame-spacing jitter
SG_WINDOW = 5                 # Savitzky-Golay window, frames (0.5 s)
SG_POLY = 2
SG_JERK_WINDOW = 7            # Savitzky-Golay window for jerk/curvature (D10)
SG_JERK_POLY = 3
JERK_CLIP = 50.0              # yd/s^3
CURV_CLIP = 5.0               # 1/yd
N_FEAT_JERK = 14
RELEASE_SPEED = 3.0           # yd/s held for RELEASE_FRAMES = a real release
RELEASE_FRAMES = 3
STILL_SPEED = 0.75            # yd/s; onset = last frame below this before the release
ONSET_FALLBACK_SPEED = 1.5    # creeping start: if no frame < STILL_SPEED, last pre-release frame below this
GAME_PRE_SNAP_MS = 1000       # raw game extraction: snap - 1 s ...
GAME_POST_SNAP_MS = 5000      # ... to snap + 5 s
GAME_SEARCH_START_MS = -500   # onset search starts 0.5 s before the snap
GAME_RELEASE_END_MS = 2000    # release must begin within 2 s of the snap
WINDOW = 30                   # frames (3.0 s) from onset
MIN_LEN = 15
ROT_FRAMES = 7                # canonical +x = displacement from onset to onset + 0.7 s
MIN_ROT_DISP = 0.5            # yd
SPEED_FLOOR = 0.5             # yd/s floor in heading / acceleration decomposition
TURN_SPEED_FLOOR = 1.0        # yd/s floor for turn rate
TURN_CLIP = 10.0              # rad/s
N_FEAT = 11

# ---------------------------------------------------------------- §5.1 training-only augmentation
AUG_POS_NOISE = 0.02          # yd
AUG_QUANT_P = 0.5
QUANT_STEP = 1.0 / 30.0       # 0.1 ft = the 2023/24 combine position grid
AUG_ONSET_JITTER = 2          # frames
AUG_MIN_LEN = 20
AUG_ROT_DEG = 10.0
AUG_MIRROR_P = 0.5

# ---------------------------------------------------------------- §2 / §7 eligibility
EXCLUDED_ROUTES = ("SCREEN",)
STRATA_ROUTES = ("GO", "HITCH", "CROSS", "IN", "OUT", "POST", "CORNER", "SLANT", "FLAT")
MIN_GAME_ROUTES = 30          # counted AFTER preprocessing drops
ROUTE_DRILL_SQL = "(drill_name LIKE '%ROUTE%' OR drill_name LIKE '%FADE%' OR drill_name = 'SPEED_OUT_LEFT')"

# ---------------------------------------------------------------- §5.2 encoder
ARCH = "ecapa"                # "ecapa" (D10, current) | "transformer" (legacy)
ECAPA_CHANNELS = 128
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 512
DROPOUT = 0.1
EMB_DIM = 64

# ---------------------------------------------------------------- §5.3 objective
# Revised 2026-11-14 (dev, game data only): SupCon collapsed to a constant embedding on this data
# (loss pinned at log(N-1), pairwise cosine 1.000; see runs.md). Replaced by a normalized-softmax proxy loss.
LOSS = "proxy"                # "proxy" (current) | "supcon" (original, kept for the record)
PROXY_SCOPE = "batch"         # "batch": softmax over proxies of the players in the batch | "all": all identities
PROXY_LR_MULT = 10.0          # proxies learn faster than the encoder (standard for proxy losses)

# ---------------------------------------------------------------- §5.3 / §6 training
TAU = 0.1                     # softmax temperature (both losses)
LR = 3e-4
WEIGHT_DECAY = 0.05
MAX_EPOCHS = 60
PATIENCE = 10
WARMUP_EPOCHS = 2
GRAD_CLIP = 1.0
P_PLAYERS = 32                # players per batch
K_PER_TYPE = 2                # routes per player per route type (2 types -> 4 routes/player)
TEAMMATE_FRAC = 0.5           # >= this share of batch players arrive in teammate groups
MIN_PAIR_PLAYERS = 8          # a route-type pair is usable if this many players qualify
TUNE_GRID = {"layers": (2, 4), "tau": (0.07, 0.1), "lr": (3e-4, 1e-3)}
FINAL_SEEDS = (0, 1, 2, 3, 4)
FINAL_MODEL_PREFIX = "ecapa_final_seed"
ENSEMBLE_PREFIXES = ("ecapa_final_seed", "final_seed")  # D11: ECAPA-1D + Transformer 2-family ensemble
GALLERY_TOP_K = 10            # D11: set-to-set top-k gallery matching per probe route
SINKHORN_TAU = 0.15           # D11: entropic optimal-transport calibration temperature
SINKHORN_ITERS = 15
VAL_FRAC = 0.2
VAL_MIN_GAMES = 5
VAL_PROBE_ROUTES = 10
VAL_MIN_PROBE_ROUTES = 5
VAL_PROBE_SEED = 12345
G1_ROTATION_AGREEMENT = 0.98
G2_WITHIN_AUC = 0.65          # revised from 0.80 (2026-11-14, decided by user before any WR data): "clearly above chance in games"
G2_TEAMMATE_AUC = 0.65

# ---------------------------------------------------------------- §7 test
N_PERM = 10_000
N_BOOT = 10_000
ALPHA = 0.05
# (SESOI / equivalence bound removed 2026-11-14 by user decision: plain one-sided test against the null.)
TEST_SEED = 20261114
S5_MIN_ROOKIE_ROUTES = 10
