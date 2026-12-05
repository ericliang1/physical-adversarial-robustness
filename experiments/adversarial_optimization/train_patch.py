#!/usr/bin/env python3
"""Train one model's adversarial patch from a config file.

    python experiments/adversarial_optimization/train_patch.py --config configs/vlms/internvl.yaml [--out DIR] [--check]

The config names the trainer module (models/detectors/*.py or models/vlms/*.py), the dataset folder and the settings;
every key under `config:` is set on the trainer's Config class before its main() runs. --check loads everything and
prints the settings without training.
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse, importlib, os, yaml
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", required=True); ap.add_argument("--out", default=None); ap.add_argument("--check", action="store_true")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
os.environ.setdefault("FINAL_DATASETS", str(_R / cfg["dataset"]))          # the trainers read the dataset folder from here
os.chdir(_R)
_s.argv = _s.argv[:1]                                                       # the trainers read sys.argv themselves
mod = importlib.import_module(cfg["module"])
unknown = [k for k in cfg["config"] if not hasattr(mod.Config, k)]
assert not unknown, f"{a.config}: not settings of {cfg['module']}.Config: {unknown}"
for k, v in cfg["config"].items(): setattr(mod.Config, k, v)
out_key = next((k for k in ("output_dir", "out_dir") if hasattr(mod.Config, k)), None)      # where the trainer writes
if a.out:
    assert out_key, f"{cfg['module']} takes its output folder another way; see the trainer"
    setattr(mod.Config, out_key, a.out)
print(f"[train_patch] {cfg['name']}: module {cfg['module']}, data {os.environ['FINAL_DATASETS']}, output {getattr(mod.Config, out_key) if out_key else '(set inside the trainer)'}")
for k, v in cfg["config"].items(): print(f"    {k} = {v}")
if a.check: print("[train_patch] --check: settings loaded, not training"); raise SystemExit(0)
mod.main()
