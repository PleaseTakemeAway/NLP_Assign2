"""Model-ready feature tables (shared feature-data contract, docs/PHASE_A.md §4.9).

One table per (dataset, fold): sample_id, dataset, split, labels, and the normalized
features f__<name> in feature-spec order. All four classifiers read these tables, so they
see identical inputs. The normalizer is fitted on the table's training rows only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml

from common.data import DATA, ROOT, load_labels, load_split
from phase_a.features.normalize import QuantileNormalizer

VERSION = "v0"
N_FOLDS = 5
PROCESSED = DATA / "processed" / "phase_a"
SPEC_DIR = ROOT / "configs" / "phase_a" / "features"
SPEC_OF = {"onestop": "onestop", "hatexplain": "hatexplain", "hatecheck": "hatexplain", "unfair_tos": "unfair_tos"}


def feature_names(dataset: str) -> list[str]:
    spec = yaml.safe_load((SPEC_DIR / f"{SPEC_OF[dataset]}_{VERSION}.yaml").read_text())
    return [f["name"] for f in spec["features"]]


def _suffix(fold: int | None) -> str:
    return f"_f{fold}" if fold is not None else ""


def table_path(dataset: str, fold: int | None = None):
    return PROCESSED / dataset / f"features_{VERSION}{_suffix(fold)}.parquet"


def normalizer_path(dataset: str, fold: int | None = None):
    return PROCESSED / SPEC_OF[dataset] / f"normalizer_{VERSION}{_suffix(fold)}.json"


def _assemble(dataset: str, split_col: str, normalizer: QuantileNormalizer | None, fit: bool):
    names = feature_names(dataset)
    raw = pd.read_parquet(PROCESSED / dataset / f"candidates_{VERSION}.parquet", columns=["sample_id", *names])
    split = load_split(dataset)
    meta = split[["sample_id", "dataset"]].assign(split=split[split_col])
    if "group_id" in split:
        meta["group_id"] = split["group_id"]
    if "dup_of_train" in split:
        meta["dup_of_train"] = split["dup_of_train"]
    labels = load_labels(dataset).drop(columns=["functionality", "target_ident"], errors="ignore")
    df = meta.merge(labels, on="sample_id", validate="one_to_one").merge(raw, on="sample_id", validate="one_to_one")
    assert len(df) == len(split), f"{dataset}: lost rows while joining"

    if fit:
        normalizer = QuantileNormalizer(names).fit(df.loc[df["split"] == "train", names])
    z = normalizer.transform(df[names])
    out = df.drop(columns=names)
    out[[f"f__{n}" for n in names]] = z.to_numpy()
    return out, normalizer


def build_all() -> list[str]:
    """Build every table and normalizer; returns log lines."""
    logs = []
    jobs: list[tuple[str, int | None, str]] = [("onestop", k, f"split_f{k}") for k in range(N_FOLDS)]
    jobs += [("hatexplain", None, "split"), ("unfair_tos", None, "split")]
    fitted = {}
    for dataset, fold, split_col in jobs:
        table, norm = _assemble(dataset, split_col, None, fit=True)
        table.to_parquet(table_path(dataset, fold), index=False)
        norm.save(normalizer_path(dataset, fold))
        fitted[dataset] = norm
        logs.append(_summary(dataset, fold, table))
    # HateCheck is evaluation-only: transform with the HateXplain-train normalizer.
    table, _ = _assemble("hatecheck", "split", fitted["hatexplain"], fit=False)
    table.to_parquet(table_path("hatecheck"), index=False)
    logs.append(_summary("hatecheck", None, table))
    return logs


def _summary(dataset: str, fold: int | None, table: pd.DataFrame) -> str:
    f = table.filter(like="f__")
    sizes = table["split"].value_counts().to_dict()
    return (f"[ok] {dataset}{_suffix(fold)}: {sizes} d={f.shape[1]} "
            f"range=[{f.min().min():.2f}, {f.max().max():.2f}] NaN={int(f.isna().sum().sum())}")


@dataclass
class FeatureTable:
    """Arrays for one split of one (dataset, fold) table."""
    sample_id: np.ndarray
    X: np.ndarray          # (n, d) normalized features in spec order
    y: np.ndarray          # (n,) class index, or (n, C) multi-hot for multi-label
    feature_names: list[str]
    class_names: list[str]
    dup_of_train: np.ndarray | None = None  # 1 = val/test text also in train (HateXplain, UNFAIR-ToS)


def load_table(dataset: str, split: str, fold: int | None = None) -> FeatureTable:
    from common.data import label_maps

    if dataset == "onestop" and fold is None:
        raise ValueError("OneStopEnglish uses 5-fold CV: pass fold=0..4")
    df = pd.read_parquet(table_path(dataset, fold))
    df = df[df["split"] == split]
    names = feature_names(dataset)
    classes = label_maps()[dataset]["classes"]
    if dataset == "unfair_tos":
        y = df[[f"label__{c}" for c in classes]].to_numpy(dtype=np.float32)
    else:
        y = df["label"].to_numpy(dtype=np.int64)
    dup = df["dup_of_train"].to_numpy(dtype=bool) if "dup_of_train" in df else None
    return FeatureTable(df["sample_id"].to_numpy(), df[[f"f__{n}" for n in names]].to_numpy(dtype=np.float32),
                        y, names, classes, dup)
