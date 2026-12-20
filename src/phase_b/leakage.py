"""Concept leakage check: does ĉ carry label information that the true concepts ψ do not?

Stage 1 never sees labels, but ĉ = heads(encoder(text)) can still deviate from ψ in a
label-correlated way (the encoder sees the whole text). Then a Stage 2 classifier can use
those deviations, and attributions to "concept k" no longer mean "the linguistic value k".

Tests (same splits, same classifiers and tuning protocol as Stage 2):
  1. Incremental information: classifier on [ψ] vs [ψ, ĉ]. Linear and MLP; the MLP guards
     against counting a mere nonlinear re-encoding of ψ as new information.
  2. Residual probe: r⊥ = ĉ − (linear fit of ĉ on ψ, fitted on train). Classifier on r⊥ only.
     Chance level = AUROC 0.5. Also per concept (one logistic regression per residual).
Train ĉ is the cross-fitted ĉ, so residuals are out-of-sample on every split.

Output: results/phase_b/leakage/{runs.csv, summary.csv, per_concept.csv, meta.json}
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import ROOT
from phase_a.experiment import TASK, grid
from phase_a.features.table import load_table
from phase_a.metrics import SELECTION_METRIC, evaluate, tune_thresholds
from phase_a.models.baselines import build_model
from phase_b import stage1
from phase_b.stage2 import load_inputs

RESULTS = ROOT / "results" / "phase_b" / "leakage"
INPUT_SETS = ("psi", "chat", "psi+chat", "resid")
MODELS = ("linear", "mlp")


def residualize(psi_tr: np.ndarray, chat_tr: np.ndarray, psi: np.ndarray, chat: np.ndarray) -> np.ndarray:
    """ĉ minus its least-squares prediction from [1, ψ] (coefficients fitted on train only)."""
    design = lambda P: np.c_[np.ones(len(P)), P]
    coef, *_ = np.linalg.lstsq(design(psi_tr), chat_tr, rcond=None)
    return (chat - design(psi) @ coef).astype(np.float32)


def build_inputs(dataset: str, fold: int | None, seed: int) -> dict:
    """{split: {input_set: X}} plus labels, for one Stage 1 encoder seed."""
    out = {}
    tabs = {s: load_table(dataset, s, fold) for s in ("train", "val", "test")}
    chats = {s: load_inputs(dataset, s, fold, seed) for s in tabs}
    for s in tabs:
        assert (tabs[s].sample_id == chats[s].sample_id).all()
    for s in tabs:
        psi, chat = tabs[s].X, chats[s].X
        resid = residualize(tabs["train"].X, chats["train"].X, psi, chat)
        out[s] = {"psi": psi, "chat": chat, "psi+chat": np.c_[psi, chat], "resid": resid, "y": tabs[s].y}
    out["class_names"], out["concept_names"] = tabs["train"].class_names, tabs["train"].feature_names
    return out


def fit_eval(dataset: str, model: str, params: dict, seed: int, data: dict, inp: str) -> dict:
    task = TASK[dataset]
    tr, va, te = data["train"], data["val"], data["test"]
    est = build_model(model, task, tr[inp].shape[1], len(data["class_names"]), params, seed)
    est.fit(tr[inp], tr["y"], va[inp], va["y"])
    p_val, p_test = est.predict_proba(va[inp]), est.predict_proba(te[inp])
    th = tune_thresholds(va["y"], p_val) if task == "multilabel" else None
    return {"val": evaluate(task, va["y"], p_val, data["class_names"], th),
            "test": evaluate(task, te["y"], p_test, data["class_names"], th)}


def per_concept(dataset: str, data: dict) -> pd.DataFrame:
    """Test macro AUROC of a logistic regression on one residual concept (C=1, no tuning)."""
    task, rows = TASK[dataset], []
    tr, te = data["train"], data["test"]
    for k, name in enumerate(data["concept_names"]):
        x_tr, x_te = tr["resid"][:, [k]], te["resid"][:, [k]]
        if task == "multilabel":
            aucs = []
            for j in range(tr["y"].shape[1]):
                if 0 < te["y"][:, j].sum() < len(te["y"]):
                    p = LogisticRegression(max_iter=2000).fit(x_tr, tr["y"][:, j]).predict_proba(x_te)[:, 1]
                    aucs.append(roc_auc_score(te["y"][:, j], p))
            auc = float(np.mean(aucs))
        else:
            p = LogisticRegression(max_iter=2000).fit(x_tr, tr["y"]).predict_proba(x_te)
            auc = evaluate("multiclass", te["y"], p, data["class_names"])["auroc_macro"]
        rows.append({"concept": name, "resid_auroc": auc,
                     "resid_std": float(tr["resid"][:, k].std())})
    return pd.DataFrame(rows)


def run_dataset(dataset: str, seeds: list[int], tuning_seed: int = 0, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = SELECTION_METRIC[TASK[dataset]]
    runs, concepts = [], []
    for fold in stage1.FOLDS[dataset]:
        data = {s: build_inputs(dataset, fold, s) for s in seeds}
        for model in MODELS:
            for inp in INPUT_SETS:
                # tune on (encoder seed, classifier seed) = tuning_seed, as in Stage 2
                scores = [(fit_eval(dataset, model, p, tuning_seed, data[tuning_seed], inp)["val"][key], i)
                          for i, p in enumerate(grid(model))]
                best = grid(model)[max(scores)[1]]
                for s in seeds:
                    m = fit_eval(dataset, model, best, s, data[s], inp)
                    runs.append({"dataset": dataset, "fold": fold, "seed": s, "model": model, "input": inp,
                                 "params": json.dumps(best), **{f"test_{k}": v for k, v in m["test"].items()
                                                               if not k.startswith("f1__")}})
                log(f"  {dataset} fold={fold} {model} {inp}: test {key}="
                    f"{np.mean([r[f'test_{key}'] for r in runs[-len(seeds):]]):.3f}")
        for s in seeds:
            concepts.append(per_concept(dataset, data[s]).assign(dataset=dataset, fold=fold, seed=s))
    return pd.DataFrame(runs), pd.concat(concepts, ignore_index=True)
