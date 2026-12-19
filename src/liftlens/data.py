"""Data access for the Hillstrom MineThatData e-mail experiment.

Download with checksum verification, schema validation, DuckDB loading,
feature construction and the fixed train/test split.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"
SQL_DIR = PROJECT_ROOT / "sql"

DATA_URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
EXPECTED_SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
EXPECTED_ROWS = 64_000

EXPECTED_COLUMNS: list[str] = [
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
    "segment",
    "visit",
    "conversion",
    "spend",
]
BINARY_COLUMNS: list[str] = ["mens", "womens", "newbie", "visit", "conversion"]

# Labels exactly as they appear in the file (note the source's spelling "Surburban").
CONTROL = "No E-Mail"
WOMENS = "Womens E-Mail"
MENS = "Mens E-Mail"
SEGMENTS: list[str] = [MENS, WOMENS, CONTROL]
ZIP_CODES: list[str] = ["Rural", "Surburban", "Urban"]
CHANNELS: list[str] = ["Multichannel", "Phone", "Web"]

FEATURE_COLUMNS: list[str] = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    *[f"zip_code_{z}" for z in ZIP_CODES],
    *[f"channel_{c}" for c in CHANNELS],
]

SEED = 42
TEST_SIZE = 0.30

MANUAL_INSTRUCTIONS = f"""
Could not download the Hillstrom dataset automatically.

Please download it manually from:
    {DATA_URL}
and save it as:
    {RAW_PATH}

Then run `make data` again to verify the checksum and schema.
"""


class SchemaError(ValueError):
    """Raised when the raw data does not match the expected schema."""


class ChecksumError(ValueError):
    """Raised when the raw file's SHA-256 differs from the published value."""


# ---------------------------------------------------------------------------
# Download and checksum
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: Path, expected: str = EXPECTED_SHA256) -> None:
    """Raise ChecksumError if the file's SHA-256 is not ``expected``."""
    actual = sha256_file(path)
    if actual != expected:
        raise ChecksumError(
            f"SHA-256 mismatch for {path}:\n  expected {expected}\n  actual   {actual}\n"
            "Stopping: the file differs from the published dataset."
        )


def download(path: Path = RAW_PATH, url: str = DATA_URL, timeout: float = 60.0) -> bool:
    """Download the CSV to ``path`` if absent. Return True if the file is present afterwards.

    On a network failure, prints manual download instructions and returns False.
    """
    if path.exists():
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:
            out.write(resp.read())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        print(f"Download failed: {exc}", file=sys.stderr)
        print(MANUAL_INSTRUCTIONS, file=sys.stderr)
        return False
    tmp.replace(path)
    return True


# ---------------------------------------------------------------------------
# Schema validation and loading
# ---------------------------------------------------------------------------


def validate(df: pd.DataFrame, expected_rows: int | None = EXPECTED_ROWS) -> None:
    """Validate the raw Hillstrom schema; raise SchemaError on any mismatch.

    Checks: exact column names and order, row count (if ``expected_rows`` is given),
    no nulls, ``segment`` takes exactly the three known labels, and binary columns
    contain only 0 and 1.
    """
    cols = list(df.columns)
    if cols != EXPECTED_COLUMNS:
        missing = sorted(set(EXPECTED_COLUMNS) - set(cols))
        extra = sorted(set(cols) - set(EXPECTED_COLUMNS))
        raise SchemaError(f"Column mismatch. Missing: {missing}; unexpected: {extra}; got {cols}")
    if expected_rows is not None and len(df) != expected_rows:
        raise SchemaError(f"Expected {expected_rows} rows, got {len(df)}")
    null_counts = df.isna().sum()
    if null_counts.any():
        raise SchemaError(f"Null values found: {null_counts[null_counts > 0].to_dict()}")
    seg_values = set(df["segment"].unique())
    if seg_values != set(SEGMENTS):
        raise SchemaError(f"Unexpected segment values: {sorted(seg_values)}; expected {SEGMENTS}")
    for col in BINARY_COLUMNS:
        bad = set(pd.unique(df[col])) - {0, 1}
        if bad:
            raise SchemaError(f"Binary column {col!r} has values other than 0/1: {sorted(bad)}")
    for col, allowed in (("zip_code", ZIP_CODES), ("channel", CHANNELS)):
        bad = set(df[col].unique()) - set(allowed)
        if bad:
            raise SchemaError(f"Unexpected {col} values: {sorted(bad)}; expected {allowed}")


def load_raw(path: Path = RAW_PATH, expected_rows: int | None = EXPECTED_ROWS) -> pd.DataFrame:
    """Load and validate the CSV. Adds ``customer_id`` = 0-based row number in the file."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make data` first.")
    df = pd.read_csv(path)
    validate(df, expected_rows=expected_rows)
    df.insert(0, "customer_id", np.arange(len(df), dtype=np.int64))
    return df


def connect(df: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection with ``df`` registered as table ``hillstrom``."""
    con = duckdb.connect()
    con.register("hillstrom_df", df)
    con.execute("CREATE TABLE hillstrom AS SELECT * FROM hillstrom_df")
    con.unregister("hillstrom_df")
    return con


def run_sql(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    """Run ``sql/<name>`` on ``con`` and return the result as a DataFrame."""
    query = (SQL_DIR / name).read_text(encoding="utf-8")
    return con.execute(query).df()


# ---------------------------------------------------------------------------
# Comparisons, features and splits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """One treatment arm against the no-email control."""

    name: str
    treatment: str
    control: str = CONTROL


PRIMARY = Comparison("womens_vs_none", WOMENS)
SECONDARY = Comparison("mens_vs_none", MENS)
COMPARISONS: list[Comparison] = [PRIMARY, SECONDARY]


def comparison_frame(df: pd.DataFrame, comp: Comparison) -> pd.DataFrame:
    """Rows in the treatment or control arm, with ``t`` = 1 for treatment, 0 for control.

    The original row order (and ``customer_id``) is preserved; the index is reset.
    """
    sub = df[df["segment"].isin([comp.treatment, comp.control])].copy()
    sub["t"] = (sub["segment"] == comp.treatment).astype(np.int8)
    return sub.reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model features, with a fixed one-hot column order.

    recency, history, mens, womens, newbie, one-hot zip_code and channel.
    ``history_segment`` is dropped (it duplicates ``history``).
    """
    x = df[["recency", "history", "mens", "womens", "newbie"]].astype(float).copy()
    for z in ZIP_CODES:
        x[f"zip_code_{z}"] = (df["zip_code"] == z).astype(float)
    for c in CHANNELS:
        x[f"channel_{c}"] = (df["channel"] == c).astype(float)
    x = x[FEATURE_COLUMNS]
    if "customer_id" in df.columns:
        # Keep customer IDs on the index so leakage checks can see which rows reach fit().
        x.index = pd.Index(df["customer_id"].to_numpy(), name="customer_id")
    return x


def split_indices(
    t: np.ndarray, y: np.ndarray, test_size: float = TEST_SIZE, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Positional train/test indices, stratified by treatment x outcome (4 strata)."""
    t = np.asarray(t).astype(int)
    y = np.asarray(y).astype(int)
    strata = t * 2 + y
    idx = np.arange(len(t))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=strata
    )
    return np.sort(train_idx), np.sort(test_idx)


def comparison_split(
    df: pd.DataFrame, comp: Comparison, outcome: str = "conversion"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and test frames for a comparison, stratified by treatment x ``outcome``."""
    sub = comparison_frame(df, comp)
    tr, te = split_indices(sub["t"].to_numpy(), sub[outcome].to_numpy())
    return sub.iloc[tr].reset_index(drop=True), sub.iloc[te].reset_index(drop=True)


def main() -> int:
    """`make data`: download, verify checksum, validate schema, print a summary."""
    if not download(RAW_PATH):
        return 1
    try:
        verify_checksum(RAW_PATH)
        df = load_raw(RAW_PATH)
    except (ChecksumError, SchemaError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"OK: {RAW_PATH} ({len(df):,} rows), SHA-256 verified, schema valid.")
    print(df["segment"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
