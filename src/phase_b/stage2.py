"""Phase B Stage 2: Phase A classifiers trained on predicted concepts ĉ (docs/PHASE_B.md §4).

The Stage 1 encoder and concept heads are frozen; only the classifier f is trained, with the
same models, grids, early stopping, KAN pruning rule, and metrics as Phase A. Only the input
matrix changes: ψ (Phase A features) -> ĉ (concepts predicted from the text).

  train ĉ            cross-fitted (out-of-sample) predictions, src/phase_b/crossfit.py
  val/test/HateCheck ĉ from the main Stage 1 model of the same (dataset, fold, seed)
  labels, splits     Phase A feature tables (identical test sets across phases)

The same loader also serves the Reference inputs: the encoder representation h (input="h")
and its PCA to d = #concepts components (input="hpca", dimension-matched to ĉ). Both take h
from the main Stage 1 encoder for every split. Cross-fitted h is not used: each inner fold's h
comes from a different fine-tuned encoder whose coordinate axes need not agree with each other
or with the main encoder (unlike ĉ, whose coordinates are the shared concept targets). h is
quantile-normalized to [-1, 1] on train, like ψ, ĉ, and hpca, so it fits the fixed KAN grid.

Layout:
  results/phase_b/stage2/tuning/<abbr>-<model>-<input>[-f<k>].csv
  results/phase_b/stage2/runs/<exp_id>/{config.yaml, metrics.json, meta.json[, hatecheck_functionality.csv]}
  checkpoints/phase_b/stage2/<exp_id>/{model.*, predictions_test.parquet}   (git-ignored)
"""

from __future__ import annotations

import dataclasses
import functools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA

from common.data import ROOT, label_maps, load_labels
from phase_a.experiment import TASK, grid, model_config, model_tag
from phase_a.experiment import depth as model_depth
from phase_a.features.normalize import QuantileNormalizer
from phase_a.features.table import VERSION, FeatureTable, load_table
from phase_a.metrics import SELECTION_METRIC, evaluate, tune_thresholds
from phase_a.models.baselines import build_model
from phase_b import stage1

CONFIG = ROOT / "configs" / "phase_b" / "stage2.yaml"
RESULTS = ROOT / "results" / "phase_b" / "stage2"
CHECKPOINTS = ROOT / "checkpoints" / "phase_b" / "stage2"
ABBR, FOLDS = stage1.ABBR, stage1.FOLDS
MODELS = ("linear", "gam", "mlp", "kan1", "kandeep")
INPUTS = ("chat", "h", "hpca")


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def input_tag(inp: str, train_input: str) -> str:
    """'chat' / 'h' / 'hpca' for the main protocol; '_insample' marks the in-sample train ĉ ablation.

    train_input only changes ĉ: h and hpca always come from the main encoder (see module doc).
    """
    return inp if train_input == "crossfit" or inp != "chat" else f"{inp}_insample"


def exp_id(dataset: str, model: str, params: dict, inp: str, train_input: str, fold: int | None, seed: int) -> str:
    fold_part = f"-f{fold}" if fold is not None else ""
    return f"B-{ABBR[dataset]}-{model_tag(model, params)}-{input_tag(inp, train_input)}-f{VERSION}{fold_part}-s{seed}"


# --- inputs ------------------------------------------------------------------------------
def _rows(ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    pos = pd.Series(np.arange(len(ids)), index=ids)
    missing = ~np.isin(wanted, ids)
    if missing.any():
        raise KeyError(f"{missing.sum()} samples missing from Stage 1 outputs, e.g. {wanted[missing][:3]}")
    return pos.loc[wanted].to_numpy()


def _h(ckpt: Path, split: str, ids: np.ndarray) -> np.ndarray:
    """h from the main Stage 1 encoder (h.npz), for any split."""
    z = np.load(ckpt / "h.npz", allow_pickle=True)
    return z[f"{split}__h"].astype(np.float32)[_rows(z[f"{split}__ids"], ids)]


@functools.lru_cache(maxsize=8)
def _h_norm_fit(dataset: str, fold: int | None, seed: int) -> QuantileNormalizer:
    """Phase A quantile normalization of the 768 h coordinates to [-1, 1], fitted on train h."""
    ckpt = stage1.CHECKPOINTS / stage1.exp_id(dataset, fold, seed)
    h_tr = _h(ckpt, "train", load_table(dataset, "train", fold).sample_id)
    names = [f"h{i}" for i in range(h_tr.shape[1])]
    return QuantileNormalizer(names).fit(pd.DataFrame(h_tr, columns=names))


@functools.lru_cache(maxsize=8)
def _hpca_fit(dataset: str, fold: int | None, seed: int, d: int):
    """PCA of train h to d components (d = number of concepts), then the Phase A quantile
    normalization to [-1, 1], both fitted on the training h of the main encoder only.

    Dimension-matched, unnamed counterpart of ĉ: separates the cost of naming the bottleneck
    from the cost of shrinking it (S2), and keeps KAN/GAM tractable on h.
    """
    ckpt = stage1.CHECKPOINTS / stage1.exp_id(dataset, fold, seed)
    ids = load_table(dataset, "train", fold).sample_id
    h_tr = _h(ckpt, "train", ids)
    pca = PCA(n_components=d, svd_solver="full").fit(h_tr)
    names = [f"pc{i + 1}" for i in range(d)]
    norm = QuantileNormalizer(names).fit(pd.DataFrame(pca.transform(h_tr), columns=names))
    return pca, norm


def load_inputs(dataset: str, split: str, fold: int | None, seed: int, inp: str = "chat",
                train_input: str = "crossfit") -> FeatureTable:
    """Phase A table (labels, ids, dup flags) with X replaced by ĉ or h from Stage 1 encoder `seed`.

    split="hatecheck" returns the HateCheck test table with ĉ/h from the HateXplain encoder.
    """
    table = load_table("hatecheck", "test") if split == "hatecheck" else load_table(dataset, split, fold)
    ckpt = stage1.CHECKPOINTS / stage1.exp_id(dataset, fold, seed)
    if inp == "chat":
        crossfit = split == "train" and train_input == "crossfit"
        if crossfit:
            df = pd.read_parquet(ckpt / "concepts_crossfit.parquet")
        else:
            df = pd.read_parquet(ckpt / "concepts.parquet")
            df = df[df["split"] == split]
        cols = [f"chat__{n}" for n in table.feature_names]
        X = df[cols].to_numpy(dtype=np.float32)[_rows(df["sample_id"].to_numpy(), table.sample_id)]
        names = table.feature_names
    elif inp == "h":
        norm = _h_norm_fit(dataset, fold, seed)
        names = norm.feature_names
        X = norm.transform(pd.DataFrame(_h(ckpt, split, table.sample_id), columns=names)).to_numpy(dtype=np.float32)
    elif inp == "hpca":
        pca, norm = _hpca_fit(dataset, fold, seed, len(table.feature_names))
        names = norm.feature_names
        z = pca.transform(_h(ckpt, split, table.sample_id))
        X = norm.transform(pd.DataFrame(z, columns=names)).to_numpy(dtype=np.float32)
    else:
        raise ValueError(inp)
    assert np.isfinite(X).all()
    return dataclasses.replace(table, X=np.ascontiguousarray(X), feature_names=names)


# --- training ------------------------------------------------------------------------------
def run(dataset: str, model: str, params: dict, fold: int | None, seed: int, inp: str = "chat",
        train_input: str = "crossfit", encoder_seed: int | None = None) -> dict:
    """Same procedure as phase_a.experiment.run, on Stage 1 inputs.

    `seed` is the classifier seed; the inputs come from Stage 1 encoder `encoder_seed`
    (default: the same seed, the main protocol).
    """
    task = TASK[dataset]
    enc = seed if encoder_seed is None else encoder_seed
    tr, va, te = (load_inputs(dataset, s, fold, enc, inp, train_input) for s in ("train", "val", "test"))
    est = build_model(model, task, tr.X.shape[1], len(tr.class_names), params, seed,
                      kan_fixed=model_config()["kan_fixed"])
    start = time.time()
    est.fit(tr.X, tr.y, va.X, va.y)
    fit_seconds = time.time() - start

    p_val, p_test = est.predict_proba(va.X), est.predict_proba(te.X)
    thresholds = tune_thresholds(va.y, p_val) if task == "multilabel" else None
    metrics = {
        "val": evaluate(task, va.y, p_val, tr.class_names, thresholds),
        "test": evaluate(task, te.y, p_test, tr.class_names, thresholds),
        "n_params": est.n_params,
        "fit_seconds": round(fit_seconds, 2),
    }
    if hasattr(est, "predict_proba_pre_prune"):
        pv, pt = est.predict_proba_pre_prune(va.X), est.predict_proba_pre_prune(te.X)
        th = tune_thresholds(va.y, pv) if task == "multilabel" else None
        metrics["val_pre_prune"] = evaluate(task, va.y, pv, tr.class_names, th)
        metrics["test_pre_prune"] = evaluate(task, te.y, pt, tr.class_names, th)
        metrics["kan"] = est.log
    if te.dup_of_train is not None:
        keep = ~te.dup_of_train
        metrics["test_dedup"] = evaluate(task, te.y[keep], p_test[keep], tr.class_names, thresholds)
    if thresholds is not None:
        metrics["thresholds"] = dict(zip(tr.class_names, map(float, thresholds)))
    if hasattr(est, "epochs_trained"):
        metrics["epochs_trained"] = est.epochs_trained
    return {"estimator": est, "metrics": metrics, "p_test": p_test, "test_ids": te.sample_id,
            "class_names": tr.class_names}


def tune(dataset: str, model: str, fold: int | None, inp: str = "chat", train_input: str = "crossfit") -> dict:
    """Every grid point on encoder seed = classifier seed = tuning_seed; best by validation."""
    seed = load_config()["tuning_seed"]
    key = SELECTION_METRIC[TASK[dataset]]
    candidates = grid(model)
    rows = []
    for params in candidates:
        m = run(dataset, model, params, fold, seed, inp, train_input)["metrics"]
        rows.append({**params, "val_score": m["val"][key], "n_params": m["n_params"], "fit_seconds": m["fit_seconds"]})
    table = pd.DataFrame(rows)
    out = RESULTS / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    fold_part = f"-f{fold}" if fold is not None else ""
    table.to_csv(out / f"{ABBR[dataset]}-{model}-{input_tag(inp, train_input)}{fold_part}.csv",
                 index=False, lineterminator="\n")
    return candidates[int(table["val_score"].idxmax())]


def _hatecheck(est, seed: int, inp: str, run_dir: Path, train_input: str = "crossfit") -> dict:
    """HateXplain classifier on HateCheck, mapped to hateful / non-hateful (as in Phase A)."""
    hc = load_inputs("hatexplain", "hatecheck", None, seed, inp, train_input)
    pred = est.predict_proba(hc.X).argmax(axis=1)
    maps = label_maps()
    mapping, hx_classes, hc_classes = (maps["hatecheck"]["from_hatexplain_prediction"],
                                       maps["hatexplain"]["classes"], maps["hatecheck"]["classes"])
    pred_bin = np.array([hc_classes.index(mapping[hx_classes[p]]) for p in pred])
    m = evaluate("multiclass", hc.y, np.eye(2)[pred_bin], hc_classes)
    m.pop("auroc_macro")
    meta = load_labels("hatecheck").set_index("sample_id").loc[hc.sample_id]
    (pd.DataFrame({"functionality": meta["functionality"].to_numpy(), "gold": meta["label_name"].to_numpy(),
                   "correct": pred_bin == hc.y})
     .groupby(["functionality", "gold"], as_index=False).agg(n=("correct", "size"), accuracy=("correct", "mean"))
     .to_csv(run_dir / "hatecheck_functionality.csv", index=False, lineterminator="\n", float_format="%.4f"))
    return m


def run_and_save(dataset: str, model: str, params: dict, fold: int | None, seed: int, inp: str = "chat",
                 train_input: str = "crossfit") -> dict:
    eid = exp_id(dataset, model, params, inp, train_input, fold, seed)
    result = run(dataset, model, params, fold, seed, inp, train_input)
    run_dir, ckpt_dir = RESULTS / "runs" / eid, CHECKPOINTS / eid
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics = result["metrics"]
    if dataset == "hatexplain":
        metrics["hatecheck"] = _hatecheck(result["estimator"], seed, inp, run_dir, train_input)
    s1_id = stage1.exp_id(dataset, fold, seed)
    config = {"exp_id": eid, "dataset": dataset, "model": model, "params": params, "fold": fold, "seed": seed,
              "input": inp, "train_input": train_input, "stage1_run": s1_id,
              "split": f"split_f{fold}" if fold is not None else "split",
              "model_config": f"configs/phase_a/models/{'kan' if model.startswith('kan') else 'baselines'}.yaml",
              "selection_metric": SELECTION_METRIC[TASK[dataset]]}
    if model in ("kan1", "kandeep"):
        config["kan_fixed"] = model_config()["kan_fixed"]
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    meta = {"exp_id": eid, **stage1._provenance(stage1.load_config()),
            "artifact_uri": str(ckpt_dir.relative_to(ROOT))}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    result["estimator"].save(ckpt_dir)
    pd.DataFrame(result["p_test"], columns=[f"p__{c}" for c in result["class_names"]]).assign(
        sample_id=result["test_ids"]).to_parquet(ckpt_dir / "predictions_test.parquet", index=False)
    return {"exp_id": eid, **metrics}


def collect_runs() -> pd.DataFrame:
    rows = []
    for run_dir in sorted((RESULTS / "runs").glob("B-*")):
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        m = json.loads((run_dir / "metrics.json").read_text())
        meta = json.loads((run_dir / "meta.json").read_text())
        row = {"exp_id": cfg["exp_id"], "dataset": cfg["dataset"], "model": cfg["model"],
               "input": input_tag(cfg["input"], cfg["train_input"]), "depth": model_depth(cfg["model"], cfg["params"]),
               "fold": cfg["fold"], "seed": cfg["seed"], "n_params": m["n_params"],
               "code_sha256": meta["code_sha256"][:12]}
        for part in ("val", "test", "test_dedup", "test_pre_prune", "hatecheck"):
            for k, v in m.get(part, {}).items():
                if not k.startswith("f1__"):
                    row[f"{part}_{k}"] = v
        if "kan" in m:
            row["pruning_accepted"] = m["kan"]["pruning_accepted"]
        rows.append(row)
    return pd.DataFrame(rows)
