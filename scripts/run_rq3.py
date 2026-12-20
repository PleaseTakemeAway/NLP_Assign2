"""RQ3: faithfulness and stability of feature attributions (docs/PHASE_A.md §8.3, §9.6).

Prerequisites: final runs in results/phase_a/runs and checkpoints/phase_a (run_baselines.py).
Design and definitions: src/phase_a/faithfulness.py.
Outputs (results/phase_a/rq3/), one file per dataset run is merged into:
  faithfulness_detail.csv     per (run, method, k): comprehensiveness / sufficiency (+ random)
  perturbation_detail.csv     per (run, method): Lipschitz estimate, rank Spearman, top-5 Jaccard
  seed_detail.csv             per (dataset, fold, model, method, seed pair): global/local agreement
  faithfulness_summary.csv    mean/std over runs per (dataset, model, method, k); k = "aopc" is the mean over k
  stability_summary.csv       seed and perturbation stability per (dataset, model, method)

Usage:
    uv run python scripts/run_rq3.py                       # all datasets
    uv run python scripts/run_rq3.py --datasets onestop
"""

from __future__ import annotations

import argparse
import itertools
import time
import zlib

import numpy as np
import pandas as pd

from phase_a.experiment import RESULTS
from phase_a.faithfulness import (METHODS, attribute, eval_set, faithfulness, perturbation_stability,
                                  seed_pair_stability, summarize)
from phase_a.interpret import LoadedModel, final_runs

OUT = RESULTS / "rq3"
DATASETS = ("onestop", "hatexplain", "unfair_tos")
SEED_STOCHASTIC = ("gam", "mlp", "kan1", "kandeep")  # Linear (lbfgs) is deterministic across seeds


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def run_dataset(dataset: str) -> tuple[list, list, list]:
    faith, pert, seed_rows = [], [], []
    cache: dict[tuple, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for exp_id in final_runs([dataset]):
        t0 = time.time()
        lm = LoadedModel(exp_id)
        es = eval_set(lm)
        key = {"exp_id": exp_id, "dataset": lm.dataset, "model": lm.model, "fold": lm.fold, "seed": lm.seed}
        for method in METHODS[lm.model]:
            E = attribute(lm, method, es.X, es.target, es.b)
            for r in faithfulness(lm, es, E, _rng(exp_id, method, "faith")):
                faith.append({**key, "method": method, "n_eval": len(es.X), **r})
            pert.append({**key, "method": method,
                         **perturbation_stability(lm, method, es, E, _rng(exp_id, method, "pert"))})
            cache.setdefault((lm.fold, lm.model, method), {})[lm.seed] = (E, es.target)
        print(f"[ok] {exp_id} ({time.time() - t0:.1f}s)", flush=True)

    for (fold, model, method), by_seed in cache.items():
        if model not in SEED_STOCHASTIC:
            continue
        for sa, sb in itertools.combinations(sorted(by_seed), 2):
            (Ea, ta), (Eb, tb) = by_seed[sa], by_seed[sb]
            seed_rows.append({"dataset": dataset, "fold": fold, "model": model, "method": method,
                              "seed_a": sa, "seed_b": sb,
                              **seed_pair_stability(Ea, ta, Eb, tb, _rng(dataset, fold, model, method, sa, sb))})
    return faith, pert, seed_rows


def _merge(path, new: pd.DataFrame, datasets) -> pd.DataFrame:
    """Replace the rows of the re-run datasets in an existing detail file."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["dataset"].isin(datasets)], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    faith, pert, seed = [], [], []
    for ds in args.datasets:
        f, p, s = run_dataset(ds)
        faith += f
        pert += p
        seed += s
    faith = _merge(OUT / "faithfulness_detail.csv", pd.DataFrame(faith).round(5), args.datasets)
    pert = _merge(OUT / "perturbation_detail.csv", pd.DataFrame(pert).round(5), args.datasets)
    seed = _merge(OUT / "seed_detail.csv", pd.DataFrame(seed).round(5), args.datasets)
    fsum, ssum = summarize(faith, pert, seed)
    fsum.round(4).to_csv(OUT / "faithfulness_summary.csv", index=False)
    ssum.round(4).to_csv(OUT / "stability_summary.csv", index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
