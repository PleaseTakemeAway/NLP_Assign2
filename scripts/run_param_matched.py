"""RQ2 control: parameter-matched MLP baseline (proposal, docs/PHASE_A.md §8.2), both phases.

For each (phase, dataset, fold), the target size is the mean trainable-parameter count of the
final KAN-deep runs (seeds 0-2). A 1-hidden-layer ReLU MLP is sized to it:
    n_params = d*w + w + w*C + C   ->   w = round((target - C) / (d + 1 + C))
Learning rate and weight decay are those of the tuned MLP of the same (phase, dataset, fold);
training is the Phase A MLP procedure (early stopping on validation loss). Seeds 0-2.
Phase A trains on ψ, Phase B on ĉ (cross-fitted train ĉ, encoder seed = classifier seed).

Output: results/phase_b/rq2/{param_matched_runs.csv, param_matched.csv}
"""

from __future__ import annotations

import json
import time

import pandas as pd
import yaml

from common.data import ROOT
from phase_a import experiment as A
from phase_a.features.table import load_table
from phase_b import stage2 as B

OUT = ROOT / "results" / "phase_b" / "rq2"
PRIMARY = {"onestop": "macro_f1", "hatexplain": "macro_f1", "unfair_tos": "micro_f1"}
SEEDS = (0, 1, 2)
RUNS = {"A": (A.RESULTS / "runs", lambda ds, m, f: f"A-{A.ABBR[ds]}-{m}-fv0{'' if f is None else f'-f{f}'}"),
        "B": (B.RESULTS / "runs", lambda ds, m, f: f"B-{B.ABBR[ds]}-{m}-chat-fv0{'' if f is None else f'-f{f}'}")}


def _run_dir(phase: str, dataset: str, tag: str, fold, seed: int):
    root, prefix = RUNS[phase]
    return root / f"{prefix(dataset, tag, fold)}-s{seed}"


def _find(phase: str, dataset: str, family: str, fold, seed: int):
    """Run dir of the tuned model of a family (MLP tag carries its depth: mlp1 / mlp2)."""
    root, prefix = RUNS[phase]
    tags = ["mlp1", "mlp2"] if family == "mlp" else ["kan2"]
    for t in tags:
        d = root / f"{prefix(dataset, t, fold)}-s{seed}"
        if d.exists():
            return d
    raise FileNotFoundError(f"{phase} {dataset} {family} fold={fold} seed={seed}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, metric in PRIMARY.items():
        for fold in A.FOLDS[dataset]:
            tr = load_table(dataset, "train", fold)
            d, C = tr.X.shape[1], len(tr.class_names)
            for phase in ("A", "B"):
                kan = [json.loads((_find(phase, dataset, "kandeep", fold, s) / "metrics.json").read_text())
                       for s in SEEDS]
                target = sum(m["n_params"] for m in kan) / len(kan)
                tuned = yaml.safe_load((_find(phase, dataset, "mlp", fold, 0) / "config.yaml").read_text())["params"]
                width = max(2, round((target - C) / (d + 1 + C)))
                params = {"layers": 1, "width": width, "lr": tuned["lr"], "weight_decay": tuned["weight_decay"]}
                for seed in SEEDS:
                    t0 = time.time()
                    res = (A.run(dataset, "mlp", params, fold, seed) if phase == "A"
                           else B.run(dataset, "mlp", params, fold, seed))
                    m = res["metrics"]
                    rows.append({"phase": phase, "dataset": dataset, "fold": fold, "seed": seed, "width": width,
                                 "n_params": m["n_params"], "kandeep_n_params": round(target, 1),
                                 "test_score": m["test"][metric], "test_auroc": m["test"]["auroc_macro"],
                                 "kandeep_score": kan[seed]["test"][metric],
                                 "mlp_tuned_score": json.loads((_find(phase, dataset, "mlp", fold, seed)
                                                                / "metrics.json").read_text())["test"][metric]})
                    print(f"[ok] {phase} {dataset} fold={fold} seed={seed} width={width} "
                          f"({m['n_params']} vs KAN-deep {target:.0f}): {metric}={m['test'][metric]:.3f} "
                          f"({time.time() - t0:.1f}s)", flush=True)
    runs = pd.DataFrame(rows)
    fmt = dict(index=False, lineterminator="\n", float_format="%.4f")
    runs.to_csv(OUT / "param_matched_runs.csv", **fmt)
    runs["matched_minus_kandeep"] = runs["test_score"] - runs["kandeep_score"]
    agg = (runs.groupby(["phase", "dataset"], as_index=False)
           .agg(n=("seed", "size"), width_mean=("width", "mean"), n_params=("n_params", "mean"),
                kandeep_n_params=("kandeep_n_params", "mean"), mlp_matched=("test_score", "mean"),
                mlp_tuned=("mlp_tuned_score", "mean"), kandeep=("kandeep_score", "mean"),
                matched_minus_kandeep=("matched_minus_kandeep", "mean"),
                diff_std=("matched_minus_kandeep", "std"),
                frac_matched_better=("matched_minus_kandeep", lambda s: (s > 0).mean())))
    agg.to_csv(OUT / "param_matched.csv", **fmt)
    with pd.option_context("display.width", 200):
        print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
