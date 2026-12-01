"""Project-wide settings. Change things here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "cs-training.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20          # 80% train / 20% held-out test, stratified on the target
CV_FOLDS = 3              # folds for hyper-parameter tuning (kept small so it runs on a laptop)

# Kernel SVMs scale roughly O(n^2) in memory/time, so the RBF-SVM is trained on a
# stratified subsample of the training set. Everything else uses the full training set.
SVM_TRAIN_SIZE = 25_000

# Hidden-debt simulation: number of random repeats per scenario (results are averaged)
SIM_REPEATS = 5

TARGET = "default_2y"

# Expected SHA-256 of the Kaggle "Give Me Some Credit" cs-training.csv file
DATA_SHA256 = "1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac"

for p in (RESULTS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)
