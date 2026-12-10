# BUG RECORD - LAB 1 PYTHON 3.10 / NUMPY 2.5.5 INCOMPATIBILITY

BUG_ID: bug_lab1_001
OBSERVED_AT: 2026-12-10
REPORTED_BY: Owner (Nhat) and Cursor Agent
ENVIRONMENT: macOS (darwin 27.2.0), repository venv/
CONFIGURATION: venv/ created from Python 3.10.11
SOURCE_VERSION: src/lab/lab_1/requirements.txt (gymnasium==1.4.0, numpy==2.5.5, matplotlib==3.11.2)

OBSERVED_BEHAVIOR:
pip install fails with "Could not find a version that satisfies the requirement numpy==2.5.5" and "No matching distribution found for numpy==2.5.5".

EXPECTED_BEHAVIOR:
All three pinned dependencies install and import inside the Lab 1 virtual environment.

ACTUAL_ERROR_SIGNATURE:
ERROR: Could not find a version that satisfies the requirement numpy==2.5.5
ERROR: No matching distribution found for numpy==2.5.5

REPRODUCTION_STEPS:
1. source venv/bin/activate
2. python -m pip install -r src/lab/lab_1/requirements.txt

REPRODUCTION_STATUS: REPRODUCED (Python 3.10 interpreter selected)
AFFECTED_MODULES: entire Lab 1 runtime
AFFECTED_MEMBERS: all (M01-M05)

ROOT_CAUSE:
numpy==2.5.5 publishes wheels requiring Python >= 3.12; the active interpreter was Python 3.10.11.

ROOT_CAUSE_EVIDENCE:
pyvenv.cfg records version 3.10.11 and home /Library/Frameworks/Python.framework/Versions/3.10. pip resolution reports no matching distribution for 2.5.5. A dry-run install under Python 3.14.8 resolved all three pins successfully.

SEVERITY: High (blocks all execution)
SEVERITY_RATIONALE: No Lab 1 experiment or notebook can run without the required packages.

WORKAROUND: Use a Python >= 3.12 interpreter.
RELATED_FIX_PLAN: created a dedicated .venv with Python 3.14.8 (arm64), preserving venv/.

VERIFICATION_EVIDENCE:
pip check reports "No broken requirements found". gymnasium 1.4.0, numpy 2.5.5, matplotlib 3.11.2 import successfully. Canonical factory creates and steps CartPole-v1 and MountainCar-v0. Full notebook executed from a clean kernel with zero errors.

STATUS: RESOLVED

NOTE:
Two secondary owner-reported mistakes were corrected during recovery and are not active blockers: activating venv/activate instead of venv/bin/activate, and using src/lab/lab1/requirements.txt instead of src/lab/lab_1/requirements.txt.
