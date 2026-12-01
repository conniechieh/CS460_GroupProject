"""Read config.yaml and resolve paths relative to the repository root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
LABELS = {0: "non_seizure", 1: "pre_seizure", 2: "seizure", 3: "post_seizure"}


def load_config(path=ROOT / "config.yaml"):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("raw_dir", "results_dir", "figures_dir"):
        cfg["data"][key] = ROOT / cfg["data"][key]
    return cfg
