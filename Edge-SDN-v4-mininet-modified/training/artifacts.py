"""Helpers to reset metrics/log artifacts before a new training run."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable


def reset_training_artifacts(csv_paths: Iterable[str] = (),
                             log_dirs: Iterable[str] = ()) -> None:
    """
    Remove previous metrics and logs so a fresh training run only exposes
    newly generated artifacts.
    """
    for csv_path in csv_paths:
        p = Path(csv_path)
        if p.exists() and p.is_file():
            p.unlink(missing_ok=True)

    for log_dir in log_dirs:
        d = Path(log_dir)
        if d.exists() and d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
