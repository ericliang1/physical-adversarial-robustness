"""Central path configuration — the ONE place that resolves project locations.

Portable: PROJECT_ROOT is derived from this file's location (``<repo>/src/paths.py``), so the
repository works from any checkout directory with no edits. Override with the ``PROJECT_ROOT``
environment variable if you keep data/results outside the repo.
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", _R))

# --- code ---
SRC = PROJECT_ROOT / "tools"

# --- data (labels + image manifests tracked; images fetched via prepare_data.py) ---
# FINAL_DATASETS is the dataset ROOT holding validation/ and unified_train/. Point it at a
# different tree (e.g. data/v2) to run an entire experiment against another dataset build without
# renaming anything -- every trainer and evaluator resolves through here, so one variable switches
# the whole pipeline and the previous build stays on disk, intact, for comparison.
DATA           = PROJECT_ROOT / "data"
FINAL_DATASETS = Path(os.environ.get("FINAL_DATASETS", DATA))
UNIFIED_TRAIN  = Path(os.environ.get("UNIFIED_TRAIN", FINAL_DATASETS / "unified_train"))

# --- results (curated, tracked) ---
RESULTS = PROJECT_ROOT / "results"
VLM_PATCHES = PROJECT_ROOT / "models" / "vlms" / "patches"            # <key>.pt, one per vision-language model
DET_PATCHES = PROJECT_ROOT / "models" / "detectors" / "patches"       # <key>.pt, one per detector
PATCHES = PROJECT_ROOT / "models"                                     # PATCHES / "<family>" / "patches" / "<key>.pt"
RECORDS = RESULTS / "records"               # per-image records (offline CI reproduction)
FIGURES = RESULTS / "figures"

# --- archive (gitignored: raw one-person sources for filterdataset.py, superseded scripts) ---
ARCHIVE      = PROJECT_ROOT / "archive"
COCO_ONE     = ARCHIVE / "coco_one_person"
VOC_ONE      = ARCHIVE / "voc_one_person"
ADVTSHIRT_1P = ARCHIVE / "advtshirt_one_person"
