"""Phase B Stage 1: fine-tune roberta-base + concept heads to predict the Phase A features.

Labels are not used. Each run saves ĉ (predicted concepts) and h (frozen-encoder text
representations) for Stage 2 and the Reference, plus per-concept quality metrics (S1).

Prerequisite: uv run python scripts/build_feature_tables.py   (Phase A feature tables)
Usage:
    uv run python scripts/run_stage1.py                                  # all datasets, seeds 0-2
    uv run python scripts/run_stage1.py --datasets hatexplain --seeds 0
    uv run python scripts/run_stage1.py --datasets onestop --folds 0 1
    uv run python scripts/run_stage1.py --summary-only                   # re-aggregate saved runs
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from phase_b.stage1 import FOLDS, RESULTS, collect_runs, concept_table, load_config, run_and_save


def summarize() -> pd.DataFrame:
    runs = collect_runs()
    if runs.empty:
        return runs
    out = RESULTS / "summary"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "stage1_runs.csv", index=False, lineterminator="\n", float_format="%.4f")
    concept_table().to_csv(out / "concept_quality.csv", index=False, lineterminator="\n", float_format="%.4f")
    cols = [c for c in runs if c.endswith(("r2_mean", "r2_median", "frac_r2_ge_0.5", "spearman_mean"))
            or c in ("train_test_r2_gap", "best_epoch", "fit_seconds")]
    agg = runs.groupby("dataset")[cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "n_runs", runs.groupby("dataset").size())
    agg.reset_index().to_csv(out / "stage1_summary.csv", index=False, lineterminator="\n", float_format="%.4f")
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="*", default=list(FOLDS), choices=list(FOLDS))
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="default: seeds in stage1.yaml")
    parser.add_argument("--folds", nargs="*", type=int, default=None, help="OneStopEnglish folds (default: all)")
    parser.add_argument("--save-encoder", action="store_true", help="also save the fine-tuned encoder (~500 MB)")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    if not args.summary_only:
        seeds = args.seeds if args.seeds is not None else load_config()["seeds"]
        for dataset in args.datasets:
            folds = FOLDS[dataset] if dataset != "onestop" or args.folds is None else args.folds
            for fold in folds:
                for seed in seeds:
                    start = time.time()
                    print(f"[run] {dataset} fold={fold} seed={seed}", flush=True)
                    r = run_and_save(dataset, fold, seed, save_encoder=args.save_encoder,
                                     log=lambda s: print(s, flush=True))
                    extra = f" hatecheck R²={r['hatecheck']['r2_mean']:.3f}" if "hatecheck" in r else ""
                    print(f"[ok] {r['exp_id']}: test R² mean={r['test']['r2_mean']:.3f} "
                          f"median={r['test']['r2_median']:.3f} ρ={r['test']['spearman_mean']:.3f} "
                          f"(train R² {r['train']['r2_mean']:.3f}, best epoch {r['best_epoch']}){extra} "
                          f"({time.time() - start:.0f}s)", flush=True)
    agg = summarize()
    if not agg.empty:
        cols = [c for c in agg.columns if c.endswith("_mean") and ("r2_mean" in c or "spearman" in c)]
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(agg[["n_runs", *cols]].round(3))


if __name__ == "__main__":
    main()
