"""Step 0 - Get the Give Me Some Credit training file into data/raw/cs-training.csv.

Official source (needs a free Kaggle account):
    https://www.kaggle.com/c/GiveMeSomeCredit/data  -> download cs-training.csv
    and put it in data/raw/.  Or with the Kaggle CLI:
    kaggle competitions download -c GiveMeSomeCredit -f cs-training.csv -p data/raw

If you have no Kaggle account, this script downloads the same file from a public
GitHub mirror and checks its SHA-256 fingerprint against the copy used in the report,
so everyone on the team works from byte-identical data.

Run:  python scripts/00_get_data.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_RAW, DATA_SHA256

MIRROR = "https://raw.githubusercontent.com/jalajthanaki/credit-risk-modelling/master/data/cs-training.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_RAW.exists():
        print(f"Downloading from mirror:\n  {MIRROR}")
        urllib.request.urlretrieve(MIRROR, DATA_RAW)
    digest = sha256(DATA_RAW)
    if digest == DATA_SHA256:
        print(f"OK  {DATA_RAW}  (SHA-256 matches the report's copy)")
    else:
        print(f"WARNING: {DATA_RAW} has SHA-256 {digest}\n"
              f"         expected {DATA_SHA256}. Results may differ slightly from the report.")


if __name__ == "__main__":
    main()
