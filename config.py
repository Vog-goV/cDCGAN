from pathlib import Path

DATA_FILE_NAME = "hair64.npz"
GENERATE_TRY = "Try01"      # which outputs/TryNN generate.py takes generator.pt from

CLASSES = ["green_hair", "blonde_hair", "pink_hair", "red_hair", "purple_hair", "orange_hair",
           "blue_hair", "black_hair", "brown_hair", "white_hair", "grey_hair"]
IMG_SIZE = 64
PER_CLASS = 3500
NOISE_DIM = 100
BATCH_SIZE = 128
EPOCHS = 25
LR = 0.0002
BETA1 = 0.5
SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DATA_FILE = DATA_DIR / DATA_FILE_NAME
OUTPUT_DIR = PROJECT_DIR / "outputs"

import sys
sys.modules["config"] = sys.modules[__name__]