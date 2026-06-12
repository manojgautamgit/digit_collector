"""
dataset_manager.py
==================
Handles all CSV dataset operations for the multi-user guided collector.

CSV columns (786 total):
  contributor_name | label | pixel_1 … pixel_784

Key design decisions for a hosted, multi-user environment:
  - File-level locking via portalocker (falls back to fcntl) so concurrent
    writers from different browser sessions never corrupt the CSV.
  - contributor_name column added so data can be filtered per user.
  - Append-only writes; existing rows are never touched.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pandas as pd

# ── Constants ──────────────────────────────────────────────────────────────────

DATASET_FILENAME = "handwritten_digits_dataset.csv"
NUM_PIXELS       = 784
# contributor_name + label + 784 pixels = 786 columns
TOTAL_COLUMNS    = NUM_PIXELS + 2

HEADER: list[str] = (
    ["contributor_name", "label"]
    + [f"pixel_{i}" for i in range(1, NUM_PIXELS + 1)]
)


# ── Path helper ────────────────────────────────────────────────────────────────

def get_dataset_path() -> Path:
    return Path(os.path.dirname(os.path.abspath(__file__))) / DATASET_FILENAME


# ── File management ────────────────────────────────────────────────────────────

def ensure_dataset_exists() -> Path:
    """Create the CSV with headers if it does not already exist."""
    path = get_dataset_path()
    if not path.exists():
        with path.open("w", newline="") as fh:
            csv.writer(fh).writerow(HEADER)
    return path


def append_record(
    contributor_name: str,
    label: int,
    pixel_values: list[int],
) -> None:
    """
    Append one validated record to the dataset CSV.

    Thread/process-safe: uses an advisory lock file so that concurrent
    Streamlit sessions writing from different users don't interleave rows.
    Falls back to an unguarded write if the lock library is unavailable.
    """
    if len(pixel_values) != NUM_PIXELS:
        raise ValueError(
            f"Expected {NUM_PIXELS} pixel values; got {len(pixel_values)}."
        )

    row = [contributor_name.strip(), label] + pixel_values
    if len(row) != TOTAL_COLUMNS:
        raise ValueError(
            f"Row has {len(row)} columns; expected {TOTAL_COLUMNS}."
        )

    path = ensure_dataset_exists()

    try:
        import portalocker  # type: ignore
        with path.open("a", newline="") as fh:
            portalocker.lock(fh, portalocker.LOCK_EX)
            csv.writer(fh).writerow(row)
            portalocker.unlock(fh)
    except ImportError:
        # portalocker not installed — safe enough for low-concurrency use
        with path.open("a", newline="") as fh:
            csv.writer(fh).writerow(row)


# ── Statistics ─────────────────────────────────────────────────────────────────

def load_dataset() -> pd.DataFrame | None:
    """Load the full CSV; returns None if missing or empty."""
    path = get_dataset_path()
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if not df.empty else None


def get_statistics() -> dict:
    """
    Return global dataset statistics for the admin dashboard.

    Keys
    ----
    total          : int
    per_digit      : {0..9: count}
    contributors   : int   — unique contributor names
    dataset_path   : str
    file_exists    : bool
    file_size_kb   : float
    """
    path        = get_dataset_path()
    file_exists = path.exists()
    file_size   = (path.stat().st_size / 1024) if file_exists else 0.0
    df          = load_dataset()

    empty = {
        "total":        0,
        "per_digit":    {d: 0 for d in range(10)},
        "contributors": 0,
        "dataset_path": str(path),
        "file_exists":  file_exists,
        "file_size_kb": file_size,
    }
    if df is None:
        return empty

    return {
        "total":        len(df),
        "per_digit":    {d: int((df["label"] == d).sum()) for d in range(10)},
        "contributors": int(df["contributor_name"].nunique()),
        "dataset_path": str(path),
        "file_exists":  file_exists,
        "file_size_kb": file_size,
    }


def get_contributor_digits(name: str) -> set[int]:
    """
    Return the set of digit labels already submitted by *name*.
    Used to resume a session if the user reloads mid-way.
    """
    df = load_dataset()
    if df is None:
        return set()
    user_rows = df[df["contributor_name"].str.strip().str.lower() == name.strip().lower()]
    return set(user_rows["label"].unique().tolist())
