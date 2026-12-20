"""RQ2 sensitivity: does KAN-deep catch up when its optimisation budget is widened?

The main protocol trains KAN-deep with full-batch Adam, lr 0.01 and a patience of 150 steps,
and stops after 200-400 steps. This script re-tunes KAN-deep, on ψ (Phase A) and on ĉ
(Phase B, cross-fitted train ĉ), over the main structure grid crossed with optimisation
settings:

    hidden {4, 8, 16} x lamb {1e-3, 1e-2} x grid {5, 5->10}          (configs/phase_a/models/kan.yaml)
  x lr {1e-3, 3e-3, 1e-2}
  x batch {full, 128}

  full batch: patience 10 checks (500 steps), caps 5000 / 1500 / 1500 steps
  batch 128:  the MLP baseline's schedule (validation check per epoch, patience 30 epochs),
              caps 500 / 200 / 200 epochs

As in the main protocol, every grid point is trained with seed 0 and the best one by the
validation selection metric is retrained with seeds 0-2. Main results are not overwritten.

Usage:
  run_kandeep_optim.py tune  --phase A --dataset hatexplain [--fold k] --shard i --shards n
  run_kandeep_optim.py final --phase A --dataset hatexplain [--fold k]
  run_kandeep_optim.py summary

Output: results/phase_b/rq2/kandeep_optim/{tuning/*.csv, runs/*.csv, summary.csv}
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time

import pandas as pd
import torch

from common.data import ROOT
from phase_a import experiment as A
from phase_a.features.table import load_table
from phase_a.metrics import SELECTION_METRIC, evaluate, tune_thresholds
from phase_a.models.kan import KANModel
from phase_b import stage2 as B

OUT = ROOT / "results" / "phase_b" / "rq2" / "kandeep_optim"
PRIMARY = {"onestop": "macro_f1", "hatexplain": "macro_f1", "unfair_tos": "micro_f1"}
SEEDS = (0, 1, 2)
LRS, BATCHES = (0.001, 0.003, 0.01), (None, 128)
FIXED_OVERRIDES = {
    "patience_evals": 10,
    "max_steps": {"train": 5000, "extension": 1500, "finetune": 1500},
    "minibatch": {"patience_epochs": 30, "max_epochs": {"train": 500, "extension": 200, "finetune": 200}},
}


def fixed() -> dict:
    return {**copy.deepcopy(A.model_config()["kan_fixed"]), **FIXED_OVERRIDES}


def grid() -> list[dict]:
    return [{**s, "lr": lr, "batch_size": bs} for s, lr, bs in itertools.product(A.grid("kandeep"), LRS, BATCHES)]


def tag(phase: str, dataset: str, fold) -> str:
    return f"{phase}-{A.ABBR[dataset]}" + ("" if fold is None else f"-f{fold}")


def tables(phase: str, dataset: str, fold, seed: int):
    if phase == "A":
        return tuple(load_table(dataset, s, fold) for s in ("train", "val", "test"))
    return tuple(B.load_inputs(dataset, s, fold, seed) for s in ("train", "val", "test"))


def run(phase: str, dataset: str, fold, seed: int, params: dict) -> dict:
    task = A.TASK[dataset]
    tr, va, te = tables(phase, dataset, fold, seed)
    est = KANModel(task, tr.X.shape[1], len(tr.class_names), params, seed, fixed())
    t0 = time.time()
    est.fit(tr.X, tr.y, va.X, va.y)
    p_val, p_test = est.predict_proba(va.X), est.predict_proba(te.X)
    th = tune_thresholds(va.y, p_val) if task == "multilabel" else None
    val, test = evaluate(task, va.y, p_val, tr.class_names, th), evaluate(task, te.y, p_test, tr.class_names, th)
    return {**params, "val_score": val[SELECTION_METRIC[task]], "test_score": test[PRIMARY[dataset]],
            "test_auroc": test["auroc_macro"], "n_params": est.n_params,
            "steps": json.dumps({s["stage"]: s["steps"] for s in est.log["stages"]}),
            "pruning_accepted": est.log["pruning_accepted"], "active_edges": est.log["active_edges_final"],
            "fit_seconds": round(time.time() - t0, 1)}


def _save(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n", float_format="%.4f")


def tune(a) -> None:
    path = OUT / "tuning" / f"{tag(a.phase, a.dataset, a.fold)}-shard{a.shard}.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []  # resume an interrupted shard
    done = {r["config"] for r in rows}
    for i, params in enumerate(grid()):
        if i % a.shards != a.shard or i in done:
            continue
        try:
            row = run(a.phase, a.dataset, a.fold, 0, params)
        except FloatingPointError as e:  # diverged: recorded, never selected
            row = {**params, "val_score": float("nan"), "error": str(e)}
        rows.append({"config": i, **row})
        print(f"[tune] {tag(a.phase, a.dataset, a.fold)} #{i} {params} val={row['val_score']:.4f} "
              f"({row.get('fit_seconds', 0)}s)", flush=True)
        _save(pd.DataFrame(rows), path)


def final(a) -> None:
    t = tag(a.phase, a.dataset, a.fold)
    tuning = pd.concat(pd.read_csv(p) for p in sorted((OUT / "tuning").glob(f"{t}-shard*.csv")))
    if len(tuning) != len(grid()):
        raise RuntimeError(f"{t}: {len(tuning)} of {len(grid())} grid points tuned")
    best = grid()[int(tuning.sort_values("config").set_index("config")["val_score"].idxmax())]
    rows = []
    for seed in SEEDS:
        row = run(a.phase, a.dataset, a.fold, seed, best)
        rows.append({"phase": a.phase, "dataset": a.dataset, "fold": a.fold, "seed": seed, **row})
        print(f"[final] {t} seed={seed} {best} test={row['test_score']:.4f} ({row['fit_seconds']}s)", flush=True)
    _save(pd.DataFrame(rows), OUT / "runs" / f"{t}.csv")


def _main_score(phase: str, dataset: str, family: str, fold, seed: int) -> float:
    root, prefix = (A.RESULTS / "runs", f"A-{A.ABBR[dataset]}-") if phase == "A" else \
                   (B.RESULTS / "runs", f"B-{B.ABBR[dataset]}-")
    mid = "-fv0" if phase == "A" else "-chat-fv0"
    tags = {"mlp": ["mlp1", "mlp2"], "kandeep": ["kan2"], "kan1": ["kan1"]}[family]
    for tg in tags:
        d = root / f"{prefix}{tg}{mid}{'' if fold is None else f'-f{fold}'}-s{seed}"
        if d.exists():
            return json.loads((d / "metrics.json").read_text())["test"][PRIMARY[dataset]]
    raise FileNotFoundError(f"{phase} {dataset} {family} fold={fold} seed={seed}")


def summary(_a) -> None:
    runs = pd.concat(pd.read_csv(p) for p in sorted((OUT / "runs").glob("*.csv")))
    runs["fold"] = runs["fold"].astype("Int64")
    for fam in ("kandeep", "kan1", "mlp"):
        runs[f"main_{fam}"] = [_main_score(r.phase, r.dataset, fam, None if pd.isna(r.fold) else int(r.fold), r.seed)
                               for r in runs.itertuples()]
    pm = pd.read_csv(OUT.parent / "param_matched_runs.csv")
    pm["fold"] = pm["fold"].astype("Int64")
    runs = runs.merge(pm[["phase", "dataset", "fold", "seed", "test_score"]].rename(
        columns={"test_score": "matched_mlp"}), on=["phase", "dataset", "fold", "seed"], how="left")
    for ref in ("main_kandeep", "main_kan1", "main_mlp", "matched_mlp"):
        runs[f"new_minus_{ref}"] = runs["test_score"] - runs[ref]
    _save(runs, OUT / "runs_all.csv")
    agg = runs.groupby(["phase", "dataset"]).agg(
        n=("test_score", "size"), kandeep_new=("test_score", "mean"), kandeep_main=("main_kandeep", "mean"),
        kan1=("main_kan1", "mean"), mlp=("main_mlp", "mean"), matched_mlp=("matched_mlp", "mean"),
        new_minus_main=("new_minus_main_kandeep", "mean"), new_minus_kan1=("new_minus_main_kan1", "mean"),
        frac_gt_kan1=("new_minus_main_kan1", lambda d: (d > 0).mean()),
        new_minus_mlp=("new_minus_main_mlp", "mean"), new_minus_matched=("new_minus_matched_mlp", "mean"),
        frac_gt_matched=("new_minus_matched_mlp", lambda d: (d > 0).mean()),
        n_params=("n_params", "mean"), fit_seconds=("fit_seconds", "mean")).reset_index()
    _save(agg, OUT / "summary.csv")
    print(agg.round(4).to_string(index=False))
    chosen = runs[runs["seed"] == 0][["phase", "dataset", "fold", "hidden", "lamb", "grid", "lr", "batch_size", "steps"]]
    print(chosen.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "final", "summary"])
    ap.add_argument("--phase", choices=["A", "B"])
    ap.add_argument("--dataset", choices=list(PRIMARY))
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    {"tune": tune, "final": final, "summary": summary}[args.mode](args)
