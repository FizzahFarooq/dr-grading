"""Shared utilities: seeding, device, config loading, paths, logging, I/O.

Everything that more than one script needs lives here, so that each
experiment script stays short and every run is configured the same way.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
APTOS_SLUG = "aptos2019-blindness-detection"


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def is_kaggle() -> bool:
    """True when running inside a Kaggle notebook/kernel."""
    return KAGGLE_INPUT.exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed python, numpy and torch (CPU + all GPUs).

    ``deterministic=True`` also sets the cuDNN flags. It makes runs repeatable
    at a small speed cost. Some ops can still be non-deterministic on GPU,
    which is why the key comparisons are repeated over several seeds.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # torch not needed for data-only scripts
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: give each worker a distinct, reproducible seed."""
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(force_cpu: bool = False):
    """Return the best available torch device (CUDA > CPU)."""
    import torch

    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def deep_update(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: dict | None = None,
                smoke_test: bool = False) -> dict:
    """Load a YAML config, resolving ``inherits:`` chains (e.g. base.yaml).

    ``smoke_test=True`` applies the ``smoke_test`` block so that any script can
    check the pipeline end to end on a few images in under two minutes.
    """
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = CONFIG_DIR / path.name
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    parent = cfg.pop("inherits", None)
    if parent:
        cfg = deep_update(load_config(path.parent / parent), cfg)
    if overrides:
        cfg = deep_update(cfg, overrides)

    cfg["smoke_test_active"] = bool(smoke_test)
    if smoke_test:
        st = cfg.get("smoke_test", {})
        cfg["train"]["epochs"] = st.get("epochs", 1)
        cfg["dataloader"]["batch_size"] = st.get("batch_size", 8)
        cfg["dataloader"]["eval_batch_size"] = st.get("batch_size", 8)
        cfg["dataloader"]["num_workers"] = st.get("num_workers", 0)
        cfg["experiment_name"] = f"smoke_{cfg.get('experiment_name', 'run')}"

    cfg["paths"] = resolve_paths(cfg.get("paths", {}))
    return cfg


def resolve_paths(paths: dict) -> dict:
    """Turn ``auto`` / relative entries into absolute paths for this machine.

    On Kaggle the raw data is the attached competition input (read-only), and
    everything we write goes under /kaggle/working so it becomes kernel output.
    """
    p = dict(paths)
    write_root = KAGGLE_WORKING if is_kaggle() else PROJECT_ROOT

    if p.get("aptos_dir", "auto") == "auto":
        p["aptos_dir"] = str(find_aptos_dir())
    if p.get("processed_dir", "auto") == "auto":
        p["processed_dir"] = str(find_processed_dir(write_root))
    for key in ("splits_dir", "results_dir"):
        val = Path(p.get(key, key.replace("_dir", "")))
        if not val.is_absolute():
            # Splits are read from the repo copy if present, written under write_root.
            repo_val = PROJECT_ROOT / val
            p[key] = str(repo_val if (key == "splits_dir" and repo_val.exists()
                                      and any(repo_val.glob("*.csv")))
                         else write_root / val)
    return p


def find_aptos_dir() -> Path:
    """Locate the APTOS 2019 data (directory that contains train.csv)."""
    candidates = [KAGGLE_INPUT / APTOS_SLUG,
                  KAGGLE_INPUT / "competitions" / APTOS_SLUG,
                  PROJECT_ROOT / "data" / "raw" / "aptos"]
    for c in candidates:
        if (c / "train.csv").exists():
            return c
    if KAGGLE_INPUT.exists():  # fall back to a search of attached inputs
        for hit in KAGGLE_INPUT.rglob("train.csv"):
            if (hit.parent / "train_images").exists():
                return hit.parent
    return candidates[-1]


def find_processed_dir(write_root: Path) -> Path:
    """Preprocessed cache: an attached Kaggle input (output of the preprocess
    kernel) if available, otherwise a writable local folder."""
    if KAGGLE_INPUT.exists():
        for hit in KAGGLE_INPUT.rglob("384"):
            if hit.is_dir() and hit.parent.name == "processed":
                return hit.parent
    return write_root / "data" / "processed"


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


# --------------------------------------------------------------------------- #
# Logging, I/O, misc
# --------------------------------------------------------------------------- #
def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    """Logger that prints to stdout and (optionally) to a file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def df_to_markdown(df) -> str:
    """Markdown table from a DataFrame (index included) without extra dependencies."""
    idx_name = " / ".join(str(n) for n in df.index.names if n is not None) or ""
    header = [idx_name] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for idx, row in df.iterrows():
        idx_txt = " / ".join(map(str, idx)) if isinstance(idx, tuple) else str(idx)
        lines.append("| " + " | ".join([idx_txt] + [str(v) for v in row.tolist()]) + " |")
    return "\n".join(lines)


def count_parameters(model) -> dict[str, int]:
    """Total and trainable parameter counts of a torch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def run_dir(cfg: dict, fold: int | None = None) -> Path:
    """results/runs/<experiment_name>[/fold_k]/ (created if missing)."""
    d = Path(cfg["paths"]["results_dir"]) / "runs" / cfg["experiment_name"]
    if fold is not None:
        d = d / f"fold_{fold}"
    d.mkdir(parents=True, exist_ok=True)
    return d


class Timer:
    """Context manager measuring wall-clock seconds: ``with Timer() as t: ...; t.seconds``."""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start
        return False
