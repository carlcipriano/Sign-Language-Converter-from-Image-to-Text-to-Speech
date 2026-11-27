"""Central settings for the FSL-105 sign recognition app."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FEATURES_FILE = DATA_DIR / "fsl105_features.npz"   # made by prepare_fsl105.py
OWN_DIR = DATA_DIR / "own"                         # your own webcam recordings (test set)
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

# ---- features ----------------------------------------------------------------
SEQ_LEN = 40                  # every sign is resampled to this many frames
USE_POSITION = True           # add wrist (x, y) in the frame; many FSL signs depend on location
HAND_DIM = 126                # 2 hands x 21 landmarks x (x, y, z)
NUM_FEATURES = HAND_DIM + (4 if USE_POSITION else 0)
# Flip dataset videos so a signer's right hand appears on the right, like the mirrored
# webcam view in app.py. If results are poor on live webcam, try toggling this and re-run
# prepare_fsl105.py. (Mirror augmentation during training also reduces the impact.)
FLIP_DATASET_VIDEOS = True

# ---- sign segmentation (shared by dataset preparation and the live app) --------
START_FRAMES = 3              # consecutive frames with a hand before a sign starts
END_GAP_S = 0.5               # no hand for this long = sign finished
MAX_SEG_S = 4.0               # FSL-105 clips are ~4 s long
MIN_SEG_S = 0.4               # shorter segments are ignored as noise
MIN_HAND_FRAMES = 6
PAD_S = 0.15                  # context kept around the hand-visible span
PREROLL_S = 0.2               # live app: frames kept from just before the hand appeared

# ---- live app ------------------------------------------------------------------
CONF_THRESHOLD = 0.50         # 105 classes spread probability, so this is lower than for 15

SEED = 42
VAL_FRACTION = 0.15
