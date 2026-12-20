"""Phase A experiment runner: tuning on validation, final multi-seed runs, result records.

Layout (docs/PHASE_A.md §10):
  results/phase_a/tuning/<abbr>-<model>[-f<k>].csv        every grid point, seed 0, val score (git)
  results/phase_a/runs/<exp_id>/{meta.json,config.yaml,metrics.json}   final runs (git)
  results/phase_a/runs/<exp_id>/hatecheck_functionality.csv           HateXplain runs only (git)
  checkpoints/phase_a/<exp_id>/{model.*, predictions_test.parquet}    (git-ignored)
"""

from __future__ import annotations

import importlib.metadata as md
import itertools
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common.data import ROOT, label_maps, load_labels
from phase_a.features.table import VERSION, load_table
from phase_a.metrics import SELECTION_METRIC, evaluate, tune_thresholds
from phase_a.models.baselines import build_model

ABBR = {"onestop": "ose", "hatexplain": "hx", "unfair_tos": "ut"}
TASK = {"onestop": "multiclass", "hatexplain": "multiclass", "unfair_tos": "multilabel"}
FOLDS = {"onestop": list(range(5)), "hatexplain": [None], "unfair_tos": [None]}
RESULTS = ROOT / "results" / "phase_a"
CHECKPOINTS = ROOT / "checkpoints" / "phase_a"
MODEL_DIR = ROOT / "configs" / "phase_a" / "models"
MODEL_FILES = {"linear": "baselines.yaml", "gam": "baselines.yaml", "mlp": "baselines.yaml",
               "kan1": "kan.yaml", "kandeep": "kan.yaml"}


def model_config() -> dict:
    """baselines.yaml (seeds, baseline grids) merged with kan.yaml (KAN grids + fixed settings)."""
    base = yaml.safe_load((MODEL_DIR / "baselines.yaml").read_text())
    kan = yaml.safe_load((MODEL_DIR / "kan.yaml").read_text())
    return {**base, "models": {**base["models"], **kan["models"]}, "kan_fixed": kan["fixed"]}


def grid(model: str) -> list[dict]:
    space = model_config()["models"][model]
    keys = list(space)
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


def model_tag(model: str, params: dict) -> str:
    if model == "mlp":
        return f"mlp{params['layers']}"
    if model == "kandeep":
        return "kan2"
    return model


def depth(model: str, params: dict):
    if model == "mlp":
        return params["layers"]
    if model in ("kan1", "kandeep"):
        return 1 if params["hidden"] is None else 2
    return ""


def exp_id(dataset: str, model: str, params: dict, fold: int | None, seed: int) -> str:
    fold_part = f"-f{fold}" if fold is not None else ""
    return f"A-{ABBR[dataset]}-{model_tag(model, params)}-f{VERSION}{fold_part}-s{seed}"


def run(dataset: str, model: str, params: dict, fold: int | None, seed: int) -> dict:
    task = TASK[dataset]
    tr, va, te = (load_table(dataset, s, fold) for s in ("train", "val", "test"))
    est = build_model(model, task, tr.X.shape[1], len(tr.class_names), params, seed,
                      kan_fixed=model_config()["kan_fixed"])
    start = time.time()
    est.fit(tr.X, tr.y, va.X, va.y)
    fit_seconds = time.time() - start

    p_val, p_test = est.predict_proba(va.X), est.predict_proba(te.X)
    thresholds = tune_thresholds(va.y, p_val) if task == "multilabel" else None
    result = {
        "estimator": est, "task": task, "p_test": p_test, "test_ids": te.sample_id, "thresholds": thresholds,
        "metrics": {
            "val": evaluate(task, va.y, p_val, tr.class_names, thresholds),
            "test": evaluate(task, te.y, p_test, tr.class_names, thresholds),
            "n_params": est.n_params,
            "fit_seconds": round(fit_seconds, 2),
        },
    }
    if hasattr(est, "predict_proba_pre_prune"):  # KAN: also report the model before pruning
        pv, pt = est.predict_proba_pre_prune(va.X), est.predict_proba_pre_prune(te.X)
        th = tune_thresholds(va.y, pv) if task == "multilabel" else None
        result["metrics"]["val_pre_prune"] = evaluate(task, va.y, pv, tr.class_names, th)
        result["metrics"]["test_pre_prune"] = evaluate(task, te.y, pt, tr.class_names, th)
        result["metrics"]["kan"] = est.log
    if te.dup_of_train is not None:  # sensitivity analysis without test texts duplicated in train
        keep = ~te.dup_of_train
        result["metrics"]["test_dedup"] = evaluate(task, te.y[keep], p_test[keep], tr.class_names, thresholds)
    if thresholds is not None:
        result["metrics"]["thresholds"] = dict(zip(tr.class_names, map(float, thresholds)))
    if hasattr(est, "epochs_trained"):
        result["metrics"]["epochs_trained"] = est.epochs_trained
    return result


def selection_score(dataset: str, metrics: dict) -> float:
    return metrics["val"][SELECTION_METRIC[TASK[dataset]]]


def tune(dataset: str, model: str, fold: int | None) -> dict:
    """Train every grid point with the tuning seed; return the best params (val selection metric)."""
    seed = model_config()["tuning_seed"]
    candidates = grid(model)
    rows = []
    for params in candidates:
        m = run(dataset, model, params, fold, seed)["metrics"]
        rows.append({**params, "val_score": selection_score(dataset, m), "n_params": m["n_params"],
                     "fit_seconds": m["fit_seconds"]})
    table = pd.DataFrame(rows)
    out = RESULTS / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    fold_part = f"-f{fold}" if fold is not None else ""
    table.to_csv(out / f"{ABBR[dataset]}-{model}{fold_part}.csv", index=False, lineterminator="\n")
    # Return the original dict: reading the row back from the DataFrame would turn ints into floats.
    return candidates[int(table["val_score"].idxmax())]


def _provenance() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", "src", "scripts", "configs")),
        "python": platform.python_version(),
        "packages": {p: md.version(p) for p in ("torch", "scikit-learn", "interpret-core", "numpy")},
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _hatecheck(est, run_dir: Path) -> dict:
    hc = load_table("hatecheck", "test")
    pred = est.predict_proba(hc.X).argmax(axis=1)
    mapping = label_maps()["hatecheck"]["from_hatexplain_prediction"]
    hx_classes = label_maps()["hatexplain"]["classes"]
    hc_classes = label_maps()["hatecheck"]["classes"]
    pred_bin = np.array([hc_classes.index(mapping[hx_classes[p]]) for p in pred])
    m = evaluate("multiclass", hc.y, np.eye(2)[pred_bin], hc_classes)
    m.pop("auroc_macro")  # hard mapped predictions have no meaningful ranking score
    meta = load_labels("hatecheck").set_index("sample_id").loc[hc.sample_id]
    func = (pd.DataFrame({"functionality": meta["functionality"].to_numpy(),
                          "gold": meta["label_name"].to_numpy(), "correct": pred_bin == hc.y})
            .groupby(["functionality", "gold"], as_index=False)
            .agg(n=("correct", "size"), accuracy=("correct", "mean")))
    func.to_csv(run_dir / "hatecheck_functionality.csv", index=False, lineterminator="\n", float_format="%.4f")
    return m


def run_and_save(dataset: str, model: str, params: dict, fold: int | None, seed: int) -> dict:
    eid = exp_id(dataset, model, params, fold, seed)
    result = run(dataset, model, params, fold, seed)
    run_dir, ckpt_dir = RESULTS / "runs" / eid, CHECKPOINTS / eid
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics = result["metrics"]
    if dataset == "hatexplain":
        metrics["hatecheck"] = _hatecheck(result["estimator"], run_dir)
    config = {"exp_id": eid, "dataset": dataset, "model": model, "params": params, "fold": fold, "seed": seed,
              "feature_spec": f"configs/phase_a/features/{'hatexplain' if dataset == 'hatexplain' else dataset}_{VERSION}.yaml",
              "split": f"split_f{fold}" if fold is not None else "split",
              "model_config": f"configs/phase_a/models/{MODEL_FILES[model]}",
              "selection_metric": SELECTION_METRIC[TASK[dataset]]}
    if model in ("kan1", "kandeep"):
        config["kan_fixed"] = model_config()["kan_fixed"]
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "meta.json").write_text(json.dumps({"exp_id": eid, **_provenance(),
                                                   "artifact_uri": str(ckpt_dir.relative_to(ROOT))}, indent=2) + "\n")
    result["estimator"].save(ckpt_dir)
    classes = load_table(dataset, "test", fold).class_names
    pd.DataFrame(result["p_test"], columns=[f"p__{c}" for c in classes]).assign(
        sample_id=result["test_ids"]).to_parquet(ckpt_dir / "predictions_test.parquet", index=False)
    return {"exp_id": eid, **metrics}


def collect_runs() -> pd.DataFrame:
    """Flatten every saved run into one row (results/phase_a/summary/metrics_all.csv)."""
    rows = []
    for run_dir in sorted((RESULTS / "runs").glob("A-*")):
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        m = json.loads((run_dir / "metrics.json").read_text())
        meta = json.loads((run_dir / "meta.json").read_text())
        # Group by model family; the tuned MLP depth may differ per OneStopEnglish fold, so keep it separate.
        row = {"exp_id": cfg["exp_id"], "dataset": cfg["dataset"], "model": cfg["model"],
               "depth": depth(cfg["model"], cfg["params"]), "fold": cfg["fold"], "seed": cfg["seed"],
               "n_params": m["n_params"], "git_commit": meta["git_commit"][:7], "git_dirty": meta["git_dirty"]}
        for part in ("val", "test", "test_dedup", "test_pre_prune", "hatecheck"):
            for k, v in m.get(part, {}).items():
                if not k.startswith("f1__"):
                    row[f"{part}_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)
