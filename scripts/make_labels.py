"""Build the fixed label tables shared by every model and by Phase B.

Inputs : data/raw/ (scripts/download_data.py) and data/splits/ (scripts/make_splits.py)
Outputs: data/labels/<dataset>.csv and data/labels/label_maps.json (committed to git)

Label decisions (docs/PHASE_A.md §3):
- OneStopEnglish: 3-class ordinal reading level (ele < int < adv).
- HateXplain: 3-class majority vote of the 3 annotators (normal / offensive / hatespeech).
  Only posts in the official split are kept, and all of them have a majority label.
- HateCheck: binary gold label. HateXplain-trained models are scored on it by mapping
  their prediction hatespeech -> hateful, offensive/normal -> non-hateful.
- UNFAIR-ToS: 8-label multi-label (multi-hot); rows with no label are "fair" clauses.

Usage:
    uv run python scripts/make_labels.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "data" / "labels"

LABEL_MAPS = {
    "onestop": {"type": "multiclass", "classes": ["ele", "int", "adv"]},
    "hatexplain": {"type": "multiclass", "classes": ["normal", "offensive", "hatespeech"]},
    "hatecheck": {
        "type": "binary",
        "classes": ["non-hateful", "hateful"],
        "from_hatexplain_prediction": {"normal": "non-hateful", "offensive": "non-hateful", "hatespeech": "hateful"},
    },
    "unfair_tos": {
        "type": "multilabel",
        "classes": [
            "limitation_of_liability", "unilateral_termination", "unilateral_change", "content_removal",
            "contract_by_using", "choice_of_law", "jurisdiction", "arbitration",
        ],
    },
}


def index_of(dataset: str) -> dict[str, int]:
    return {name: i for i, name in enumerate(LABEL_MAPS[dataset]["classes"])}


def onestop() -> pd.DataFrame:
    split = pd.read_csv(SPLITS / "onestop_cv.csv")
    name = split["sample_id"].str.rsplit("__", n=1).str[1]
    return pd.DataFrame({"sample_id": split["sample_id"], "label": name.map(index_of("onestop")), "label_name": name})


def hatexplain() -> pd.DataFrame:
    data = json.loads((RAW / "hatexplain" / "dataset.json").read_text())
    split = pd.read_csv(SPLITS / "hatexplain.csv")
    rows = []
    for pid in split["sample_id"]:
        votes = Counter(a["label"] for a in data[pid]["annotators"])
        name, n_agree = votes.most_common(1)[0]
        assert n_agree >= 2, f"{pid} has no majority label but is in the official split"
        rows.append({"sample_id": pid, "label": index_of("hatexplain")[name], "label_name": name, "n_agree": n_agree})
    return pd.DataFrame(rows)


def hatecheck() -> pd.DataFrame:
    cases = pd.read_csv(RAW / "hatecheck" / "test_suite_cases.csv")
    return pd.DataFrame({
        "sample_id": cases["case_id"].astype(str),
        "label": cases["label_gold"].map(index_of("hatecheck")),
        "label_name": cases["label_gold"],
        "functionality": cases["functionality"],
        "target_ident": cases["target_ident"],
    })


def unfair_tos() -> pd.DataFrame:
    classes = LABEL_MAPS["unfair_tos"]["classes"]
    frames = []
    for raw_split, split in (("train", "train"), ("validation", "val"), ("test", "test")):
        part = pd.read_parquet(RAW / "unfair_tos" / f"{raw_split}.parquet")
        multi_hot = pd.DataFrame(
            [[int(i in set(labels)) for i in range(len(classes))] for labels in part["labels"]],
            columns=[f"label__{c}" for c in classes],
        )
        multi_hot.insert(0, "sample_id", [f"{split}-{i:05d}" for i in range(len(part))])
        frames.append(multi_hot)
    df = pd.concat(frames, ignore_index=True)
    df["n_labels"] = df.filter(like="label__").sum(axis=1)
    return df


def main() -> None:
    if not SPLITS.is_dir():
        raise SystemExit("data/splits/ not found. Run: uv run python scripts/make_splits.py")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (("onestop", onestop), ("hatexplain", hatexplain),
                        ("hatecheck", hatecheck), ("unfair_tos", unfair_tos)):
        df = build()
        split_file = SPLITS / ("onestop_cv.csv" if name == "onestop" else f"{name}.csv")
        split_ids = pd.read_csv(split_file, usecols=["sample_id"])["sample_id"].astype(str)
        assert df["sample_id"].is_unique and set(df["sample_id"]) == set(split_ids), f"{name}: ids differ from splits"
        assert df.notna().drop(columns=["target_ident"], errors="ignore").all().all(), f"{name}: missing labels"
        df.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
        if "label_name" in df:
            summary = df["label_name"].value_counts().to_dict()
        else:
            summary = {c.removeprefix("label__"): int(df[c].sum()) for c in df.filter(like="label__")}
        print(f"[ok] {name}.csv rows={len(df)} {summary}")
    (OUT / "label_maps.json").write_text(json.dumps(LABEL_MAPS, indent=2) + "\n")
    print("[ok] label_maps.json")


if __name__ == "__main__":
    main()
