"""RQ3 on Phase B: faithfulness and stability of attributions over ĉ (docs/PHASE_B.md §7).

Definitions are Phase A's (src/phase_a/faithfulness.py); only the evaluation inputs change:

- evaluation rows: test ĉ of the run's Stage 1 encoder seed (multiclass: predicted class;
  multilabel: every gold-positive (row, label) pair), the same rows and order for every seed;
- reference point b: the Phase A training median of ψ, unchanged, so that "removing" a concept
  means the same value in both phases (§7);
- perturbation: the Phase A perturbation space (σ = 0.05 in the normalized space, raw-zero
  concepts fixed), applied to ĉ;
- seed stability: seed s differs in both the Stage 1 encoder and the classifier, so Linear is
  included too (in Phase A it is deterministic and excluded).
"""

from __future__ import annotations

import itertools
import time
import zlib

import numpy as np

from phase_a.faithfulness import (METHODS, EvalSet, attribute, faithfulness, perturbation_stability,
                                  reference_point, seed_pair_stability)
from phase_b.rq1 import final_runs, load
from phase_b.stage2 import load_inputs


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def eval_set(lm) -> EvalSet:
    te = load_inputs(lm.dataset, "test", lm.fold, lm.seed)
    b = reference_point(lm.dataset, lm.fold)
    if lm.task == "multilabel":
        row, target = np.nonzero(te.y)
    else:
        row = np.arange(len(te.X))
        target = lm.predict_proba(te.X).argmax(axis=1)
    return EvalSet(te.X[row], target.astype(np.int64), row, b)


def run_dataset(dataset: str, log=print) -> tuple[list, list, list]:
    faith, pert, seed_rows = [], [], []
    cache: dict[tuple, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for exp_id in final_runs([dataset]):
        t0 = time.time()
        lm = load(exp_id)
        es = eval_set(lm)
        key = {"exp_id": exp_id, "dataset": lm.dataset, "model": lm.model, "fold": lm.fold, "seed": lm.seed}
        for method in METHODS[lm.model]:
            E = attribute(lm, method, es.X, es.target, es.b)
            for r in faithfulness(lm, es, E, _rng(exp_id, method, "faith")):
                faith.append({**key, "method": method, "n_eval": len(es.X), **r})
            pert.append({**key, "method": method,
                         **perturbation_stability(lm, method, es, E, _rng(exp_id, method, "pert"))})
            cache.setdefault((lm.fold, lm.model, method), {})[lm.seed] = (E, es.target)
        log(f"[ok] {exp_id} ({time.time() - t0:.1f}s)")

    for (fold, model, method), by_seed in cache.items():
        for sa, sb in itertools.combinations(sorted(by_seed), 2):
            (Ea, ta), (Eb, tb) = by_seed[sa], by_seed[sb]
            seed_rows.append({"dataset": dataset, "fold": fold, "model": model, "method": method,
                              "seed_a": sa, "seed_b": sb,
                              **seed_pair_stability(Ea, ta, Eb, tb, _rng(dataset, fold, model, method, sa, sb))})
    return faith, pert, seed_rows
