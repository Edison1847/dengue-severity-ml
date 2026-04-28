"""
run_all.py
Dengue Severity Classifier — V1

Runs all pipeline scripts in sequence.
Usage: python run_all.py

Or run individually (recommended for debugging):
  python 01_preprocessing.py
  python 02_models.py
  python 03_validation.py
  python 04_shap.py
  python 05_calibration_dca.py
  python 06_results_summary.py
"""

import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).parent
SCRIPTS = [
    '01_preprocessing.py',
    '02_models.py',
    '03_validation.py',
    '04_shap.py',
    '05_calibration_dca.py',
    '06_results_summary.py',
]

print("=" * 70)
print("DENGUE SEVERITY CLASSIFIER V1 — FULL PIPELINE")
print("=" * 70)

for script in SCRIPTS:
    path = SCRIPTS_DIR / script
    print(f"\n{'─'*70}")
    print(f"RUNNING: {script}")
    print(f"{'─'*70}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, str(path)],
        cwd=str(SCRIPTS_DIR),
    )
    elapsed = round(time.time() - t0, 1)
    if result.returncode != 0:
        print(f"\n[ERROR]  {script} failed (exit code {result.returncode})")
        print("Fix the error above before continuing.")
        sys.exit(1)
    print(f"\n[OK]  {script} completed in {elapsed}s")

print("\n" + "=" * 70)
print("ALL SCRIPTS COMPLETED SUCCESSFULLY")
print("Outputs in: outputs/tables/  and  outputs/figures/")
print("Check: outputs/tables/abstract_numbers.txt for results")
print("Check: outputs/tables/slma_abstract_draft.txt for abstract")
print("=" * 70)
