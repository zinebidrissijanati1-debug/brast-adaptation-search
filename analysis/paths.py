"""Locations of the result files inside this repository.

results/nas_breast_us_results_v2 mirrors the notebooks' OUTPUT_DIR on Google Drive
(the image cache and model checkpoint are not included)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V2 = REPO / "results" / "nas_breast_us_results_v2"   # main study (leakage-free search and baselines)
PF = V2 / "perfold_search"                           # all LODO predictions, search logs, per-fold tables
RX = PF / "revision_experiments"                     # repeated searches, random search, lesion boxes, cost
PA = PF / "pathology_input_test"                     # pre-specified pathology-aware input experiment
PRELIM = REPO / "results" / "nas_breast_us_results"  # preliminary from-scratch study, duplicate audit
PILOT = PF / "pilot_auroc_transcribed.json"          # selection-signal pilot (AUROC, accuracy)
FINGERPRINT = V2 / "cohort_fingerprint.csv"          # 13 image properties per lesion crop
OUT = REPO / "analysis" / "output"
