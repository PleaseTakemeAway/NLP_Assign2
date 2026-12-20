"""Build the fixed train/val/test split files shared by every model and by Phase B.

Inputs : data/raw/ (run scripts/download_data.py first)
Outputs: data/splits/*.csv (committed to git; regenerate only via this script)

Split policy (docs/PHASE_A.md §3.0):
- OneStopEnglish: grouped 5-fold CV over articles (all three levels of an article stay together).
  For fold k: test = articles in cv_fold k, val = cv_fold (k+1) % 5, train = the other three folds.
  The resolved assignment is written explicitly as columns split_f0 ... split_f4.
- HateXplain: official post_id_divisions.json (posts without a majority label are not in it).
- UNFAIR-ToS: official LexGLUE train/validation/test.
- HateCheck: test only (behavioural evaluation of HateXplain-trained models).
- HateXplain / UNFAIR-ToS val/test rows whose normalized text also occurs in train get
  dup_of_train=1. They stay in the split; the flag enables a de-duplicated sensitivity analysis.

Usage:
    uv run python scripts/make_splits.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "splits"

N_FOLDS = 5
ONESTOP_SEED = 20261128  # fixed; changing it changes every OneStopEnglish result
ONESTOP_LEVELS = {  # level -> path pattern under data/raw/onestop/Texts-SeparatedByReadingLevel/
    "ele": "Ele-Txt/{article}-ele.txt",
    # The outer Int-Txt/*.txt copy has a header line and stripped punctuation (format leakage).
    # Use the nested copy, which matches the Ele/Adv formatting (data/README.md §3.1).
    "int": "Int-Txt/Int-Txt/{article}-int.txt",
    "adv": "Adv-Txt/{article}-adv.txt",
}


def norm_text(text: str) -> str:
    return " ".join(text.lower().split())


def onestop() -> pd.DataFrame:
    base = RAW / "onestop" / "Texts-SeparatedByReadingLevel"
    articles = sorted(p.name.removesuffix("-ele.txt") for p in (base / "Ele-Txt").glob("*-ele.txt"))
    for level, pattern in ONESTOP_LEVELS.items():
        missing = [a for a in articles if not (base / pattern.format(article=a)).is_file()]
        assert not missing, f"OneStopEnglish {level}: missing files for {missing[:3]}"

    shuffled = articles.copy()
    random.Random(ONESTOP_SEED).shuffle(shuffled)
    fold_of = {a: i % N_FOLDS for i, a in enumerate(shuffled)}

    rows = []
    for article in articles:
        fold = fold_of[article]
        for level, pattern in ONESTOP_LEVELS.items():
            row = {
                "sample_id": f"{article}__{level}",
                "dataset": "onestop",
                "group_id": article,
                "source_path": f"onestop/Texts-SeparatedByReadingLevel/{pattern.format(article=article)}",
                "cv_fold": fold,
            }
            for k in range(N_FOLDS):
                row[f"split_f{k}"] = "test" if fold == k else "val" if fold == (k + 1) % N_FOLDS else "train"
            rows.append(row)
    return pd.DataFrame(rows)


def flag_duplicates(df: pd.DataFrame, texts: pd.Series) -> pd.DataFrame:
    train_texts = set(texts[df["split"] == "train"])
    df["dup_of_train"] = ((df["split"] != "train") & texts.isin(train_texts)).astype(int)
    return df


def hatexplain() -> pd.DataFrame:
    data = json.loads((RAW / "hatexplain" / "dataset.json").read_text())
    divisions = json.loads((RAW / "hatexplain" / "post_id_divisions.json").read_text())
    rows = [
        {"sample_id": pid, "dataset": "hatexplain", "split": {"val": "val"}.get(split, split)}
        for split, ids in divisions.items()
        for pid in ids
    ]
    df = pd.DataFrame(rows).sort_values(["split", "sample_id"], ignore_index=True)
    assert df["sample_id"].is_unique and df["sample_id"].isin(data.keys()).all()
    texts = df["sample_id"].map(lambda pid: norm_text(" ".join(data[pid]["post_tokens"])))
    return flag_duplicates(df, texts)


def unfair_tos() -> pd.DataFrame:
    frames = []
    for raw_split, split in (("train", "train"), ("validation", "val"), ("test", "test")):
        part = pd.read_parquet(RAW / "unfair_tos" / f"{raw_split}.parquet")
        # No IDs upstream; the pinned parquet row order (checksum-verified) makes these stable.
        part = pd.DataFrame({
            "sample_id": [f"{split}-{i:05d}" for i in range(len(part))],
            "dataset": "unfair_tos",
            "split": split,
            "text": part["text"],
        })
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    df = flag_duplicates(df, df["text"].map(norm_text))
    return df.drop(columns="text")


def hatecheck() -> pd.DataFrame:
    cases = pd.read_csv(RAW / "hatecheck" / "test_suite_cases.csv")
    assert cases["case_id"].is_unique
    return pd.DataFrame({"sample_id": cases["case_id"].astype(str), "dataset": "hatecheck", "split": "test"})


def main() -> None:
    if not RAW.is_dir():
        raise SystemExit("data/raw/ not found. Run: uv run python scripts/download_data.py")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (("onestop_cv", onestop), ("hatexplain", hatexplain),
                        ("unfair_tos", unfair_tos), ("hatecheck", hatecheck)):
        df = build()
        df.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
        if "split" in df:
            summary = df.groupby("split").size().to_dict()
            if "dup_of_train" in df:
                summary["dup_of_train"] = int(df["dup_of_train"].sum())
        else:
            summary = {f"fold{k}": int((df["cv_fold"] == k).sum()) for k in range(N_FOLDS)}
        print(f"[ok] {name}.csv rows={len(df)} {summary}")


if __name__ == "__main__":
    main()
