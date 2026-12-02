"""Seeds, logging and keeping track of runs.

The thesis claims the results are reproducible (Section 3.4), so all seeds are
set in one place and every run saves its config next to its predictions.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from .config import DATA_VERSION, LOG_DIR, PRED_DIR, RESULTS_DIR


def set_seed(seed: int = 42) -> None:
    """Fix every random seed we can get at."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def setup_logging(name: str = "absa", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger()
    if logger.handlers:
        return logging.getLogger(name)
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(name)s  %(message)s", "%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(LOG_DIR / f"{datetime.now():%Y%m%d}_{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logging.getLogger(name)


def device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def gpu_report() -> str:
    try:
        import torch
        if not torch.cuda.is_available():
            return "no CUDA device visible - C3 will not run here"
        p = torch.cuda.get_device_properties(0)
        return f"{p.name}, {p.total_memory / 1e9:.1f} GB"
    except ImportError:
        return "torch not installed"


def _jsonable(obj: Any):
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def save_run(run_name: str,
             predictions: list,
             scores: Dict[str, Any],
             config: Optional[Any] = None,
             extra: Optional[Dict[str, Any]] = None) -> Path:
    """Save one configuration's predictions, scores and settings.

    Every number in Chapter 5 should trace back to one of these files, so the
    raw predictions are always kept, never just the summary.
    """
    out = PRED_DIR / run_name
    out.mkdir(parents=True, exist_ok=True)

    with (out / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in predictions:
            fh.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")

    payload = {
        "run": run_name,
        "data_version": DATA_VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "scores": _jsonable(scores),
        "config": _jsonable(config) if config is not None else None,
        "extra": _jsonable(extra or {}),
    }
    (out / "scores.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return out


def run_exists(run_name: str) -> bool:
    """True if this run has already finished and been saved.

    Colab disconnects a lot. Checking first means a re-run carries on from
    where it stopped instead of redoing an hour of training.
    """
    path = PRED_DIR / run_name / "scores.json"
    if not path.exists():
        return False
    try:
        saved = json.loads(path.read_text(encoding="utf-8")).get("data_version")
    except (ValueError, OSError):
        return False
    # a run made from differently pre-processed data does not count as done
    return saved == DATA_VERSION


def load_run(run_name: str) -> Dict[str, Any]:
    path = PRED_DIR / run_name / "scores.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return json.loads(path.read_text(encoding="utf-8"))


def list_runs(current_only: bool = True) -> list:
    """Finished runs. By default only the ones built on the current data version,
    so tables and figures never mix results from different pre-processing."""
    names = sorted(p.name for p in PRED_DIR.iterdir() if (p / "scores.json").exists())
    return [n for n in names if run_exists(n)] if current_only else names


def collect_results() -> "object":
    """Collect every finished run into one DataFrame for Chapter 5."""
    import pandas as pd

    rows = []
    for name in list_runs():
        payload = load_run(name)
        for slice_name, sc in (payload.get("scores") or {}).items():
            if not isinstance(sc, dict):
                continue
            row = {"run": name, "slice": slice_name}
            row.update({k: v for k, v in sc.items()
                        if not isinstance(v, (dict, list))})
            rows.append(row)
    return pd.DataFrame(rows)
