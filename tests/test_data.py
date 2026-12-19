"""Schema validation, loading, features and the split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from liftlens import data
from tests.conftest import make_raw, requires_data


def test_valid_frame_passes(raw_small: pd.DataFrame) -> None:
    data.validate(raw_small, expected_rows=None)


def test_missing_column_fails(raw_small: pd.DataFrame) -> None:
    with pytest.raises(data.SchemaError, match="Missing"):
        data.validate(raw_small.drop(columns=["spend"]), expected_rows=None)


def test_wrong_row_count_fails(raw_small: pd.DataFrame) -> None:
    with pytest.raises(data.SchemaError, match="rows"):
        data.validate(raw_small)  # default expects 64,000


def test_unexpected_segment_fails(raw_small: pd.DataFrame) -> None:
    bad = raw_small.copy()
    bad.loc[0, "segment"] = "Kids E-Mail"
    with pytest.raises(data.SchemaError, match="segment"):
        data.validate(bad, expected_rows=None)


def test_nulls_fail(raw_small: pd.DataFrame) -> None:
    bad = raw_small.copy()
    bad["history"] = bad["history"].astype(float)
    bad.loc[3, "history"] = np.nan
    with pytest.raises(data.SchemaError, match="Null"):
        data.validate(bad, expected_rows=None)


def test_non_binary_fails(raw_small: pd.DataFrame) -> None:
    bad = raw_small.copy()
    bad.loc[0, "conversion"] = 2
    with pytest.raises(data.SchemaError, match="conversion"):
        data.validate(bad, expected_rows=None)


def test_load_raw_from_fixture_csv(tmp_path) -> None:
    path = tmp_path / "h.csv"
    make_raw(90).to_csv(path, index=False)
    df = data.load_raw(path, expected_rows=90)
    assert df["customer_id"].tolist() == list(range(90))
    with pytest.raises(data.SchemaError):
        data.load_raw(path)  # wrong row count


def test_checksum(tmp_path) -> None:
    path = tmp_path / "x.csv"
    path.write_bytes(b"abc")
    sha_abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    data.verify_checksum(path, sha_abc)
    with pytest.raises(data.ChecksumError):
        data.verify_checksum(path, "0" * 64)


def test_features_shape_and_order(small: pd.DataFrame) -> None:
    x = data.build_features(small)
    assert list(x.columns) == data.FEATURE_COLUMNS
    assert "history_segment" not in x.columns
    onehot_zip = x[[c for c in x.columns if c.startswith("zip_code_")]].sum(axis=1)
    assert (onehot_zip == 1).all()


def test_split_is_stratified_and_deterministic() -> None:
    rng = np.random.default_rng(1)
    t = rng.integers(0, 2, 2000)
    y = rng.binomial(1, 0.1, 2000)
    tr1, te1 = data.split_indices(t, y)
    tr2, te2 = data.split_indices(t, y)
    assert np.array_equal(te1, te2) and np.array_equal(tr1, tr2)
    assert len(np.intersect1d(tr1, te1)) == 0 and len(tr1) + len(te1) == 2000
    assert len(te1) == 600
    for s in range(4):
        share_all = np.mean(t * 2 + y == s)
        share_te = np.mean((t * 2 + y)[te1] == s)
        assert abs(share_all - share_te) < 0.01


@requires_data
def test_real_data_checksum_and_labels(real: pd.DataFrame) -> None:
    data.verify_checksum(data.RAW_PATH)
    assert len(real) == data.EXPECTED_ROWS
    assert set(real["zip_code"]) == set(data.ZIP_CODES)
    assert set(real["channel"]) == set(data.CHANNELS)


def test_download_failure_prints_instructions(tmp_path, monkeypatch, capsys) -> None:
    import urllib.error

    def boom(*a, **k):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(data.urllib.request, "urlopen", boom)
    assert data.download(tmp_path / "h.csv") is False
    err = capsys.readouterr().err
    assert "download it manually" in err and "hillstrom.csv" in err
    assert not (tmp_path / "h.csv").exists()
