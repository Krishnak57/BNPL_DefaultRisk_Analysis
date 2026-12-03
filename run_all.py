"""Run the whole project end to end (about 15-20 minutes on a laptop).

    python run_all.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["00_get_data.py", "01_data_audit.py", "02_train_models.py", "03_hidden_debt_experiment.py",
         "04_robustness_checks.py", "05_independent_recheck.py"]

for step in STEPS:
    print(f"\n{'=' * 70}\n>>> {step}\n{'=' * 70}", flush=True)
    subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts" / step)], check=True, cwd=ROOT)
print("\nAll steps finished. Tables are in results/, charts in figures/.")
