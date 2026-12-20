"""Shared data access: raw texts, fixed splits, and fixed labels.

Every model (Phase A and Phase B) should read data through these functions so that
text normalization, split assignment, and class order stay identical everywhere.
See data/README.md for the underlying files and the decisions behind them.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
SPLITS = DATA / "splits"
LABELS = DATA / "labels"

DATASETS = ("onestop", "hatexplain", "hatecheck", "unfair_tos")
_SPLIT_FILE = {"onestop": "onestop_cv.csv"}


def _read_onestop_file(path: Path) -> str:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # one file (WNL Ships noise-int.txt) is cp1252
        text = raw.decode("cp1252")
    return " ".join(text.split())  # collapse paragraph breaks and repeated spaces


def _is_kept_char(ch: str) -> bool:
    # Keep letters, digits, whitespace, and emoji/pictographs (HateXplain keeps emoji tokens).
    cp = ord(ch)
    return ch.isalnum() or ch.isspace() or cp >= 0x1F000 or 0x2600 <= cp <= 0x27BF


def normalize_hatecheck(text: str) -> str:
    """Make raw HateCheck text look like HateXplain's preprocessed tokens.

    HateXplain posts are lowercased, apostrophes are dropped ("don't" -> "dont"),
    and most punctuation is removed (emoji are kept). HateCheck must be evaluated in
    the same format, otherwise the format difference itself becomes a distribution shift.
    """
    text = re.sub(r"['’‘`]", "", text.lower())  # don't -> dont, i'm -> im
    text = "".join(ch if _is_kept_char(ch) else " " for ch in text)
    return " ".join(text.split())


@cache
def load_texts(dataset: str) -> pd.DataFrame:
    """Return a DataFrame with columns [sample_id, text] in split-file order."""
    if dataset == "onestop":
        split = load_split("onestop")
        texts = [_read_onestop_file(RAW / p) for p in split["source_path"]]
        return pd.DataFrame({"sample_id": split["sample_id"], "text": texts})
    if dataset == "hatexplain":
        data = json.loads((RAW / "hatexplain" / "dataset.json").read_text())
        ids = load_split("hatexplain")["sample_id"]
        return pd.DataFrame({"sample_id": ids, "text": [" ".join(data[i]["post_tokens"]) for i in ids]})
    if dataset == "hatecheck":
        cases = pd.read_csv(RAW / "hatecheck" / "test_suite_cases.csv")
        return pd.DataFrame({
            "sample_id": cases["case_id"].astype(str),
            "text": cases["test_case"].map(normalize_hatecheck),
        })
    if dataset == "unfair_tos":
        parts = []
        for raw_split, split in (("train", "train"), ("validation", "val"), ("test", "test")):
            df = pd.read_parquet(RAW / "unfair_tos" / f"{raw_split}.parquet")
            parts.append(pd.DataFrame({
                "sample_id": [f"{split}-{i:05d}" for i in range(len(df))],
                "text": df["text"].map(lambda t: " ".join(t.split())),
            }))
        return pd.concat(parts, ignore_index=True)
    raise ValueError(f"unknown dataset: {dataset}")


@cache
def load_split(dataset: str) -> pd.DataFrame:
    df = pd.read_csv(SPLITS / _SPLIT_FILE.get(dataset, f"{dataset}.csv"), dtype={"sample_id": str})
    return df


@cache
def load_labels(dataset: str) -> pd.DataFrame:
    return pd.read_csv(LABELS / f"{dataset}.csv", dtype={"sample_id": str})


@cache
def label_maps() -> dict:
    return json.loads((LABELS / "label_maps.json").read_text())


def train_ids(dataset: str) -> pd.Series:
    """Sample ids used for label-free fitting decisions (feature selection).

    OneStopEnglish uses CV, so every text is a training text in three of five folds;
    feature selection there uses all texts but only label-free statistics.
    HateCheck is test-only and never used for fitting.
    """
    split = load_split(dataset)
    if dataset == "onestop":
        return split["sample_id"]
    if dataset == "hatecheck":
        raise ValueError("HateCheck is evaluation-only")
    return split.loc[split["split"] == "train", "sample_id"]
