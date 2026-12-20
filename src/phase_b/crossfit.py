"""Cross-fitted training concepts for Phase B Stage 2 (docs/PHASE_B.md §8).

Problem: the Stage 1 encoder has seen its training texts, so train ĉ is far more accurate
than val/test ĉ (OneStopEnglish: train R² ≈ 0.95 vs test ≈ 0.42). A Stage 2 classifier
trained on train ĉ would then meet noisier concepts at test time than it learned from.

Fix: split the training texts into K inner folds; for each inner fold, fine-tune a fresh
encoder + heads on the other K-1 folds (early stopping on the outer validation split, never
on test) and predict ĉ and h for the held-out fold. Every train ĉ is then an out-of-sample
prediction, like val/test ĉ. Val/test ĉ keep coming from the main Stage 1 model.

Inner folds: OneStopEnglish reuses its article-grouped CV folds (the three CV folds that
form the outer training set), so the three versions of an article never straddle an inner
split. HateXplain / UNFAIR-ToS have no document ids, so texts are grouped by their
normalized form (lowercase, collapsed whitespace) and whole groups are assigned to a seeded
random inner fold: a duplicated text (e.g. a boilerplate ToS clause) never sits on both
sides of an inner split, which would make its "out-of-sample" ĉ effectively in-sample.

Output (next to the main run):
  checkpoints/phase_b/stage1/<exp_id>/concepts_crossfit.parquet   sample_id, chat__* (train rows)
  checkpoints/phase_b/stage1/<exp_id>/h_crossfit.npz             train__ids, train__h
  results/phase_b/stage1/runs/<exp_id>/metrics.json              + "train_crossfit", "crossfit"
  results/phase_b/stage1/runs/<exp_id>/concept_metrics.csv       + rows with split=train_crossfit
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch

from common.data import load_split
from phase_b.concepts import ConceptData, concept_metrics, head_partition, load_concepts, summarize
from phase_b.encoder import ConceptModel
from phase_b.stage1 import (CHECKPOINTS, RESULTS, Tokenized, exp_id, load_config, predict, set_seed, train)

N_INNER = 3


def _norm_text(text: str) -> str:
    return " ".join(text.lower().split())  # same normalization as scripts/make_splits.py duplicate flags


def inner_folds(dataset: str, fold: int | None, sample_ids: np.ndarray, seed: int,
                texts: list[str] | None = None) -> np.ndarray:
    """Inner-fold index (0..K-1) for each training text.

    `texts` (non-OneStop datasets): identical normalized texts are kept in one inner fold.
    Without texts every sample is its own group.
    """
    if dataset == "onestop":
        cv = load_split("onestop").set_index("sample_id").loc[sample_ids, "cv_fold"].to_numpy()
        levels = sorted(set(cv))
        assert len(levels) == N_INNER, f"expected {N_INNER} CV folds in the outer train set, got {levels}"
        return np.array([levels.index(v) for v in cv])
    keys = [_norm_text(t) for t in texts] if texts is not None else list(range(len(sample_ids)))
    group = pd.factorize(pd.Series(keys))[0]
    n_groups = int(group.max()) + 1
    # Shuffle groups, then deal them to the currently smallest fold (largest groups first) so the
    # folds stay balanced in samples. Without duplicates this is a plain shuffled K-way split.
    rng = np.random.default_rng(10_000 + seed)
    sizes = np.bincount(group, minlength=n_groups)
    order = rng.permutation(n_groups)
    order = order[np.argsort(-sizes[order], kind="stable")]
    load, fold_of_group = np.zeros(N_INNER, dtype=int), np.empty(n_groups, dtype=int)
    for g in order:
        k = int(np.argmin(load))
        fold_of_group[g], load[k] = k, load[k] + sizes[g]
    return fold_of_group[group]


def _subset(data: ConceptData, idx: np.ndarray) -> ConceptData:
    return ConceptData(data.sample_id[idx], [data.texts[i] for i in idx], data.C[idx], data.concept_names)


def crossfit_and_save(dataset: str, fold: int | None, seed: int, log=print) -> dict:
    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    cfg = load_config()
    enc_cfg, ds_cfg = cfg["encoder"], cfg["datasets"][dataset]
    eid = exp_id(dataset, fold, seed)
    run_dir, ckpt_dir = RESULTS / "runs" / eid, CHECKPOINTS / eid
    if not (run_dir / "metrics.json").exists():
        raise FileNotFoundError(f"{eid}: run the main Stage 1 model first")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if cfg["optim"].get("precision") == "bf16" and device.type == "cuda" else None

    tok = AutoTokenizer.from_pretrained(enc_cfg["name"], revision=enc_cfg["revision"])
    partition = head_partition(dataset, cfg["concept_groups"])
    tr, va = load_concepts(dataset, "train", fold), load_concepts(dataset, "val", fold)
    va_tok = Tokenized(va, tok, enc_cfg["chunk_tokens"])
    inner = inner_folds(dataset, fold, tr.sample_id, seed, texts=tr.texts)

    n, d = len(tr.sample_id), len(tr.concept_names)
    c_hat, h_out = np.full((n, d), np.nan, dtype=np.float32), None
    inner_log, t0 = [], time.time()
    for j in range(N_INNER):
        fit_idx, out_idx = np.flatnonzero(inner != j), np.flatnonzero(inner == j)
        set_seed(seed * 100 + j + 1)  # fresh, reproducible init per inner model
        encoder = AutoModel.from_pretrained(enc_cfg["name"], revision=enc_cfg["revision"], add_pooling_layer=False)
        model = ConceptModel(encoder, partition).to(device)
        log(f"  inner {j}: fit {len(fit_idx)} / predict {len(out_idx)}")
        model, history, best_epoch = train(
            model, Tokenized(_subset(tr, fit_idx), tok, enc_cfg["chunk_tokens"]), va_tok, ds_cfg, cfg["optim"],
            tok.pad_token_id, seed * 100 + j + 1, device, log, clip=tuple(cfg["output_clip"]))
        out_tok = Tokenized(_subset(tr, out_idx), tok, enc_cfg["chunk_tokens"])
        c_raw, h = predict(model, out_tok, ds_cfg["batch_size"] * 2, tok.pad_token_id, device, dtype)
        c_hat[out_idx] = np.clip(c_raw, *cfg["output_clip"])
        if h_out is None:
            h_out = np.zeros((n, h.shape[1]), dtype=np.float32)
        h_out[out_idx] = h
        inner_log.append({"inner": j, "n_fit": int(len(fit_idx)), "n_out": int(len(out_idx)),
                          "best_epoch": best_epoch,
                          "best_val_mse": float(history[best_epoch - 1]["val_mse"])})
        del model, encoder
        torch.cuda.empty_cache()
    assert not np.isnan(c_hat).any()

    pc = concept_metrics(tr.C, c_hat, tr.concept_names).assign(split="train_crossfit")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    metrics["train_crossfit"] = {**summarize(pc), "mse": float(((c_hat - tr.C) ** 2).mean())}
    metrics["crossfit"] = {"n_inner": N_INNER, "inner": inner_log, "seconds": round(time.time() - t0, 1),
                           "inner_split": "cv_fold (article-grouped)" if dataset == "onestop"
                                         else "random, duplicate texts grouped"}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    old = pd.read_csv(run_dir / "concept_metrics.csv")
    pd.concat([old[old["split"] != "train_crossfit"], pc]).to_csv(
        run_dir / "concept_metrics.csv", index=False, lineterminator="\n", float_format="%.4f")

    frame = pd.DataFrame({"sample_id": tr.sample_id})
    frame[[f"chat__{c}" for c in tr.concept_names]] = c_hat
    frame.to_parquet(ckpt_dir / "concepts_crossfit.parquet", index=False)
    np.savez(ckpt_dir / "h_crossfit.npz", train__ids=tr.sample_id, train__h=h_out)
    return {"exp_id": eid, "train_crossfit": metrics["train_crossfit"], "test": metrics["test"],
            "seconds": metrics["crossfit"]["seconds"]}
