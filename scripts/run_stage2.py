"""Phase B Stage 2: train the Phase A classifiers on predicted concepts ĉ (tune on val, then all seeds).

Prerequisite: Stage 1 + cross-fitting (scripts/run_stage1.py, scripts/run_crossfit.py).
Usage:
    uv run python scripts/run_stage2.py                                   # all datasets and models, input ĉ
    uv run python scripts/run_stage2.py --datasets onestop --models linear gam
    uv run python scripts/run_stage2.py --summary-only                    # re-aggregate saved runs
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from phase_b.stage2 import FOLDS, INPUTS, MODELS, RESULTS, collect_runs, load_config, run_and_save, tune


def summarize() -> pd.DataFrame:
    runs = collect_runs()
    out = RESULTS / "summary"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "metrics_all.csv", index=False, lineterminator="\n", float_format="%.4f")
    metric_cols = [c for c in runs if c.startswith(("test_", "hatecheck_")) or c == "n_params"]
    keys = ["dataset", "input", "model"]
    agg = runs.groupby(keys)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "n_runs", runs.groupby(keys).size())
    agg.reset_index().to_csv(out / "stage2_summary.csv", index=False, lineterminator="\n", float_format="%.4f")
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="*", default=list(FOLDS), choices=list(FOLDS))
    parser.add_argument("--models", nargs="*", default=list(MODELS), choices=MODELS)
    parser.add_argument("--input", default=None, choices=INPUTS, help="default: stage2.yaml")
    parser.add_argument("--train-input", default=None, choices=("crossfit", "main"), help="default: stage2.yaml")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    inp, train_input = args.input or cfg["input"], args.train_input or cfg["train_input"]
    if not args.summary_only:
        for dataset in args.datasets:
            key = "micro_f1" if dataset == "unfair_tos" else "macro_f1"
            for model in args.models:
                for fold in FOLDS[dataset]:
                    start = time.time()
                    best = tune(dataset, model, fold, inp, train_input)
                    scores = [run_and_save(dataset, model, best, fold, s, inp, train_input)["test"][key]
                              for s in cfg["seeds"]]
                    fold_txt = f" fold {fold}" if fold is not None else ""
                    print(f"[ok] {dataset}{fold_txt} {model} ({inp}): best={best} test {key}="
                          f"{pd.Series(scores).mean():.3f}±{pd.Series(scores).std():.3f} "
                          f"({time.time() - start:.0f}s)", flush=True)
    agg = summarize()
    cols = [c for c in agg.columns if c.endswith("_mean") and any(k in c for k in ("macro_f1", "micro_f1", "accuracy"))]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(agg[["n_runs", *cols]].round(3))


if __name__ == "__main__":
    main()
