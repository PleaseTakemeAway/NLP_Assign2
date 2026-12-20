"""Extract raw candidate features for every sample (Phase A fixed extractor psi).

Output: data/processed/phase_a/<dataset>/candidates_v0.parquet (+ .meta.json)
        (git-ignored; regenerate with this script)

Usage:
    uv run python scripts/extract_features.py                # all datasets
    uv run python scripts/extract_features.py onestop        # selected datasets
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import time

from common.data import DATA, DATASETS, load_texts
from phase_a.features.extract import RARE_ZIPF_THRESHOLD, SPACY_MODEL, extract_candidates
from phase_a.features.lexicon import lexicon_version

VERSION = "v0"
OUT = DATA / "processed" / "phase_a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(DATASETS)}")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    if unknown := set(args.datasets) - set(DATASETS):
        parser.error(f"unknown dataset(s): {', '.join(sorted(unknown))}")

    for dataset in args.datasets or DATASETS:
        start = time.time()
        texts = load_texts(dataset)
        feats = extract_candidates(dataset, texts, workers=args.workers)
        out_dir = OUT / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"candidates_{VERSION}.parquet"
        feats.to_parquet(path, index=False)
        meta = {
            "version": VERSION,
            "dataset": dataset,
            "n_samples": len(feats),
            "n_candidates": feats.shape[1] - 1,
            "spacy_model": f"{SPACY_MODEL}=={md.version('en-core-web-sm')}",
            "packages": {p: md.version(p) for p in ("spacy", "lftk", "wordfreq")},
            "rare_zipf_threshold": RARE_ZIPF_THRESHOLD,
            "lexicons": {"identity_terms": lexicon_version("identity_terms"),
                         "unfair_tos": lexicon_version("unfair_tos"), "hurtlex": "v1.2@d4d5cf1 (conservative)"},
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        n_nan = int(feats.drop(columns="sample_id").isna().sum().sum())
        print(f"[ok] {dataset}: {feats.shape[0]} samples x {feats.shape[1] - 1} candidates, "
              f"NaN={n_nan}, {time.time() - start:.0f}s -> {path.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
