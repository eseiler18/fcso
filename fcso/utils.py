import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path):
    """Load a YAML experiment config. Relative paths in it are resolved against the repo root."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["assets_dir"] = REPO_ROOT / cfg.get("assets_dir", "assets")
    cfg["output_dir"] = REPO_ROOT / cfg.get("output_dir", f"outputs/{Path(path).stem}")
    return cfg


def asset(cfg, rel_path):
    return cfg["assets_dir"] / rel_path


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def setup_logging(log_file=None):
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers, force=True)
