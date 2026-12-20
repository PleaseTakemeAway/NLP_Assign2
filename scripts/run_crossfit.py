"""Phase B Stage 1 cross-fitting: out-of-sample ĉ and h for the training texts.

Train ĉ from the main Stage 1 model is over-accurate (the encoder saw those texts), so
Stage 2 should be trained on cross-fitted train ĉ instead (see src/phase_b/crossfit.py).
Requires the main Stage 1 run of the same (dataset, fold, seed).

Usage:
    uv run python scripts/run_crossfit.py                                # all datasets/folds, seeds 0-2
    uv run python scripts/run_crossfit.py --datasets onestop             # one dataset
    uv run python scripts/run_crossfit.py --datasets hatexplain --seeds 0
"""

from __future__ import annotations

import argparse
import time

from phase_b.crossfit import crossfit_and_save
from phase_b.stage1 import FOLDS, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="*", default=list(FOLDS), choices=list(FOLDS))
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="default: seeds in stage1.yaml")
    parser.add_argument("--folds", nargs="*", type=int, default=None, help="OneStopEnglish folds (default: all)")
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else load_config()["seeds"]
    for dataset in args.datasets:
        folds = FOLDS[dataset] if dataset != "onestop" or args.folds is None else args.folds
        for fold in folds:
            for seed in seeds:
                start = time.time()
                print(f"[run] crossfit {dataset} fold={fold} seed={seed}", flush=True)
                r = crossfit_and_save(dataset, fold, seed, log=lambda s: print(s, flush=True))
                print(f"[ok] {r['exp_id']}: train R² cross-fitted={r['train_crossfit']['r2_mean']:.3f} "
                      f"(test {r['test']['r2_mean']:.3f}) ({time.time() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
