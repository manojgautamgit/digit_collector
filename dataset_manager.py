"""
dataset_manager.py  —  Google Sheets backend
=============================================
Replaces the local CSV with a Google Sheet so data persists across
Streamlit Cloud restarts and is accessible from anywhere.

Sheet structure (columns A → ABI, i.e. 786 columns):
  contributor_name | label | pixel_1 | pixel_2 | … | pixel_784

Authentication uses a GCP Service Account whose credentials are stored
in Streamlit secrets (st.secrets["gcp_service_account"]).

Dependencies:
    pip install gspread google-auth
"""

from __future__ import annotations

import time
from functools import lru_cache

import streamlit as st

# ── Constants ──────────────────────────────────────────────────────────────────

SHEET_ID     = "1kKHbUoKDM-75Jts_AVcyhqBdr3zQCZCd5YbPDv8c-jQ"
WORKSHEET    = "Sheet1"          # tab name inside the Google Sheet
NUM_PIXELS   = 784
TOTAL_COLS   = NUM_PIXELS + 2    # contributor_name + label + 784 pixels = 786

HEADER: list[str] = (
    ["contributor_name", "label"]
    + [f"pixel_{i}" for i in range(1, NUM_PIXELS + 1)]
)

# How many times to retry a Sheets API call on transient errors
MAX_RETRIES = 3
RETRY_DELAY = 2   # seconds


# ── Google Sheets client (cached per session) ─────────────────────────────────

@st.cache_resource
def _get_sheet():
    """
    Authenticate with the Google Sheets API and return the worksheet object.
    Cached so we only authenticate once per Streamlit session.
    """
    import gspread
    from google.oauth2.service_account import Credentials

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]

    creds_dict = dict(st.secrets["gcp_service_account"])
    # Streamlit stores multiline strings with literal \n — gspread needs real newlines
    if "private_key" in creds_dict:
        creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")

    creds  = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    client = gspread.authorize(creds)
    sheet  = client.open_by_key(SHEET_ID)
    return sheet.worksheet(WORKSHEET)


def _retry(fn, *args, **kwargs):
    """Call fn(*args, **kwargs), retrying up to MAX_RETRIES on API errors."""
    import gspread
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except gspread.exceptions.APIError as exc:
            last_exc = exc
            time.sleep(RETRY_DELAY * (attempt + 1))
    raise last_exc


# ── Public API ─────────────────────────────────────────────────────────────────

def ensure_dataset_exists() -> None:
    """
    Make sure the header row exists in the sheet.
    If the sheet is empty, write the header. Safe to call on every startup.
    """
    ws = _get_sheet()
    first_row = _retry(ws.row_values, 1)
    if not first_row or first_row[0] != "contributor_name":
        _retry(ws.insert_row, HEADER, index=1)


def append_record(
    contributor_name: str,
    label: int,
    pixel_values: list[int],
) -> None:
    """
    Append one record as a new row at the bottom of the sheet.

    Parameters
    ----------
    contributor_name : str   — display name entered by the user
    label            : int   — digit class 0-9
    pixel_values     : list  — 784 ints in [0, 255]
    """
    if len(pixel_values) != NUM_PIXELS:
        raise ValueError(
            f"Expected {NUM_PIXELS} pixel values; got {len(pixel_values)}."
        )

    row = [contributor_name.strip(), label] + pixel_values

    if len(row) != TOTAL_COLS:
        raise ValueError(
            f"Row has {len(row)} columns; expected {TOTAL_COLS}."
        )

    ws = _get_sheet()
    _retry(ws.append_row, row, value_input_option="RAW")


def get_statistics() -> dict:
    """
    Read the sheet and return summary statistics for the dashboard.

    Returns
    -------
    dict with keys:
        total        : int
        per_digit    : {0..9: count}
        contributors : int
        file_size_kb : float  (approximate, based on row count)
        file_exists  : bool
        dataset_path : str    (Google Sheets URL)
    """
    try:
        ws      = _get_sheet()
        records = _retry(ws.get_all_values)
    except Exception:
        return _empty_stats()

    # First row is header — skip it
    data_rows = records[1:] if len(records) > 1 else []

    total      = len(data_rows)
    per_digit  = {d: 0 for d in range(10)}
    names_seen = set()

    for row in data_rows:
        if len(row) < 2:
            continue
        try:
            d = int(row[1])
            if 0 <= d <= 9:
                per_digit[d] += 1
        except (ValueError, IndexError):
            pass
        if row[0]:
            names_seen.add(row[0].strip().lower())

    # Rough size estimate: ~1.5 KB per row (786 small integers)
    approx_kb = total * 1.5

    return {
        "total":        total,
        "per_digit":    per_digit,
        "contributors": len(names_seen),
        "file_size_kb": approx_kb,
        "file_exists":  True,
        "dataset_path": f"https://docs.google.com/spreadsheets/d/{SHEET_ID}",
    }


def get_contributor_digits(name: str) -> set[int]:
    """
    Return the set of digit labels already submitted by *name*.
    Used at login to resume a partial session.
    Case-insensitive name matching.
    """
    try:
        ws      = _get_sheet()
        records = _retry(ws.get_all_values)
    except Exception:
        return set()

    name_lower = name.strip().lower()
    digits: set[int] = set()

    for row in records[1:]:      # skip header
        if len(row) < 2:
            continue
        if row[0].strip().lower() == name_lower:
            try:
                digits.add(int(row[1]))
            except ValueError:
                pass

    return digits


def get_contributor_pixel_vectors(name: str) -> list[dict]:
    """
    Return all previously saved rows for *name* as a list of dicts:
        [{"label": int, "pixels": np.ndarray(784,)}, ...]

    Used by the similarity check before saving a new submission.
    Fetches all sheet data in a single API call to minimise quota usage.
    Returns an empty list on any error (fail-open: dont block the user).
    """
    import numpy as np

    try:
        ws      = _get_sheet()
        records = _retry(ws.get_all_values)
    except Exception:
        return []

    name_lower = name.strip().lower()
    vectors: list[dict] = []

    for row in records[1:]:          # skip header
        if len(row) < TOTAL_COLS:
            continue
        if row[0].strip().lower() != name_lower:
            continue
        try:
            label  = int(row[1])
            pixels = np.array([int(v) for v in row[2:2 + NUM_PIXELS]],
                               dtype=np.float32)
            vectors.append({"label": label, "pixels": pixels})
        except (ValueError, IndexError):
            pass

    return vectors


def get_column_count() -> int:
    return TOTAL_COLS


def _empty_stats() -> dict:
    return {
        "total":        0,
        "per_digit":    {d: 0 for d in range(10)},
        "contributors": 0,
        "file_size_kb": 0.0,
        "file_exists":  False,
        "dataset_path": f"https://docs.google.com/spreadsheets/d/{SHEET_ID}",
    }
