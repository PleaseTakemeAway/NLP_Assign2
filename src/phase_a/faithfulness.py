"""RQ3: faithfulness and stability of feature attributions (docs/PHASE_A.md §7.2, §8.3).

Design (decided 2026-11-30):

- Reference point b: per-feature training median in the normalized space. It is both the value a
  "removed" feature is replaced with and the baseline of every attribution, so for additive models
  the attribution of feature i is exactly the change of the target score when x_i is replaced by b_i.
  For zero-inflated features b_i = -1, i.e. raw value 0 ("feature absent").
- Target score: for multiclass, the logit of the target class centred across classes (the same
  quantity as the RQ1 native terms); for multilabel, the logit of the target label.
- Evaluation set: multiclass -> every test row with its predicted class as target;
  multilabel -> every (test row, gold-positive label) pair.
- Attribution methods (signed, (n, d)):
    native : Linear, GAM, KAN-1 -- term_i(x_i) - term_i(b_i) of the target class
    eq3    : KAN-1, KAN-deep   -- proposal eq. (3), sum_j |phi_{0,j,i}(x_i)| (non-negative)
    ig     : MLP, KAN-deep     -- Integrated Gradients of the target score, baseline b
  For additive models native == IG == exact score difference (tests/test_faithfulness.py).
- Ranking: by |e_i|, ties broken uniformly at random (features removed by KAN pruning have e_i = 0).
- Faithfulness (DeYoung et al., 2020) on the target probability, top-k by count, k in K:
    comprehensiveness = p(x) - p(x with top-k replaced by b)          (higher = more faithful)
    sufficiency       = p(x) - p(x with all but top-k replaced by b)  (lower  = more faithful)
  plus the same quantities for random rankings (lower bound / reference).
- Stability:
    seed         : global importance g = mean |e| over the evaluation set; Spearman and top-5
                   Jaccard between seeds of the same (dataset, fold, model, method); local Spearman
                   of |e(x)| on rows where both seeds explain the same target.
    perturbation : Gaussian noise (sigma in the normalized space) on features whose raw value is
                   non-zero; raw-zero features stay fixed so no absent word "appears". Reports the
                   local Lipschitz estimate max ||e(x) - e(x')|| / ||x - x'|| (scale-dependent) and
                   the scale-free mean Spearman / top-5 Jaccard between |e(x)| and |e(x')|.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients

from phase_a.features.normalize import QuantileNormalizer
from phase_a.features.table import load_table, normalizer_path
from phase_a.interpret import LoadedModel

KS = (1, 3, 5, 10)
TOP_J = 5
N_RANDOM = 5
IG_STEPS = 50
IG_BATCH = 256
N_PERTURB_ROWS = 300
N_PERTURB = 20
SIGMA = 0.05
METHODS = {"linear": ("native",), "gam": ("native",), "kan1": ("native", "eq3"),
           "kandeep": ("eq3", "ig"), "mlp": ("ig",)}


# --- evaluation set and reference point -----------------------------------------------
@dataclass
class EvalSet:
    X: np.ndarray        # (n, d) one row per (sample, target) pair
    target: np.ndarray   # (n,) class / label index whose score is explained
    row: np.ndarray      # (n,) index of the sample in the test table
    b: np.ndarray        # (d,) reference point (training median)


def reference_point(dataset: str, fold) -> np.ndarray:
    return np.median(load_table(dataset, "train", fold).X, axis=0).astype(np.float32)


def eval_set(lm: LoadedModel) -> EvalSet:
    te = load_table(lm.dataset, "test", lm.fold)
    b = reference_point(lm.dataset, lm.fold)
    if lm.task == "multilabel":
        row, target = np.nonzero(te.y)
    else:
        row = np.arange(len(te.X))
        target = lm.predict_proba(te.X).argmax(axis=1)
    return EvalSet(te.X[row], target.astype(np.int64), row, b)


# --- scores ---------------------------------------------------------------------------
def _torch_logits(lm: LoadedModel, X: torch.Tensor) -> torch.Tensor:
    if lm.model == "mlp":
        lm.est.net.eval()
        return lm.est.net(X)
    if lm.model in ("kan1", "kandeep"):
        return lm.est(X)
    raise ValueError(f"{lm.model} is not a torch model")


def _centre(logits, task: str):
    return logits - logits.mean(axis=1, keepdims=True) if task == "multiclass" else logits


def target_scores(lm: LoadedModel, X: np.ndarray) -> np.ndarray:
    """(n, C) score whose change the attributions explain (centred logits / label logits)."""
    if lm.model in ("linear", "gam"):
        if lm.task == "multilabel":
            logits = np.column_stack([m.decision_function(X) for m in lm.est])
        else:
            logits = lm.est.decision_function(X)
    else:
        with torch.no_grad():
            logits = _torch_logits(lm, torch.tensor(X, dtype=torch.float32)).numpy()
    return _centre(np.asarray(logits, dtype=np.float64), lm.task)


def target_proba(lm: LoadedModel, X: np.ndarray, target: np.ndarray) -> np.ndarray:
    return lm.predict_proba(X.astype(np.float32))[np.arange(len(X)), target]


# --- attributions ---------------------------------------------------------------------
def attribute(lm: LoadedModel, method: str, X: np.ndarray, target: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed attribution (n, d) of the target score of each row."""
    X = X.astype(np.float32)
    n, d = X.shape
    if method == "native":
        E = np.empty((n, d))
        ar = np.arange(n)
        for i in range(d):
            terms = lm.native_terms(i, X[:, i], d)               # (n, C)
            base = lm.native_terms(i, b[i:i + 1], d)[0]           # (C,)
            E[:, i] = terms[ar, target] - base[target]
        return E
    if method == "eq3":
        with torch.no_grad():
            post = lm.est.act_fun[0](torch.tensor(X))[2]          # (n, out, in), pruned edges masked
        return post.abs().sum(dim=1).numpy().astype(np.float64)
    if method == "ig":
        ig = IntegratedGradients(lambda x: _centre(_torch_logits(lm, x), lm.task))
        out = []
        for s in range(0, n, IG_BATCH):
            x = torch.tensor(X[s:s + IG_BATCH])
            attr = ig.attribute(x, baselines=torch.tensor(b).expand_as(x), n_steps=IG_STEPS,
                                target=torch.tensor(target[s:s + IG_BATCH]))
            out.append(attr.detach().numpy())
        return np.concatenate(out).astype(np.float64)
    raise ValueError(method)


# --- rankings -------------------------------------------------------------------------
def rank_order(E: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Feature indices per row by decreasing |e|; exact ties broken uniformly at random."""
    return np.lexsort((rng.random(E.shape), -np.abs(E)), axis=-1)


def _top_mask(order: np.ndarray, k: int) -> np.ndarray:
    M = np.zeros(order.shape, dtype=bool)
    np.put_along_axis(M, order[:, :k], True, axis=1)
    return M


def rowwise_spearman(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Spearman per row (average ranks for ties); NaN where a row is constant."""
    from scipy.stats import rankdata

    ra, rb = rankdata(A, axis=1), rankdata(B, axis=1)
    ra, rb = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(1) / den, np.nan)


def jaccard_rows(Ma: np.ndarray, Mb: np.ndarray) -> np.ndarray:
    return (Ma & Mb).sum(1) / (Ma | Mb).sum(1)


# --- faithfulness ---------------------------------------------------------------------
def faithfulness(lm: LoadedModel, es: EvalSet, E: np.ndarray, rng: np.random.Generator) -> list[dict]:
    """Mean comprehensiveness / sufficiency per k for the attribution ranking and random rankings."""
    n, d = es.X.shape
    p0 = target_proba(lm, es.X, es.target)
    # Total effect p(x) - p(b): comprehensiveness at k = d and sufficiency at k = 0. Raw values depend
    # on how confident a model is, so cross-model comparisons use the fractions of this total.
    full_drop = float(np.mean(p0 - target_proba(lm, np.repeat(es.b[None], n, 0), es.target)))
    orders = {"attr": [rank_order(E, rng)],
              "random": [np.argsort(rng.random((n, d)), axis=1) for _ in range(N_RANDOM)]}
    rows = []
    for k in KS:
        if k > d:
            continue
        res = {}
        for name, order_list in orders.items():
            comp, suff = [], []
            for order in order_list:
                M = _top_mask(order, k)
                Xc = np.where(M, es.b, es.X)   # top-k removed
                Xs = np.where(M, es.X, es.b)   # only top-k kept
                pc, ps = np.split(target_proba(lm, np.vstack([Xc, Xs]), np.tile(es.target, 2)), 2)
                comp.append(np.mean(p0 - pc))
                suff.append(np.mean(p0 - ps))
            res[name] = (float(np.mean(comp)), float(np.mean(suff)))
        rows.append({"k": k, "full_drop": full_drop, "comprehensiveness": res["attr"][0], "sufficiency": res["attr"][1],
                     "comprehensiveness_random": res["random"][0], "sufficiency_random": res["random"][1]})
    return rows


# --- perturbation stability -----------------------------------------------------------
def perturbation_space(dataset: str, fold) -> tuple[QuantileNormalizer, np.ndarray]:
    """Normalizer and per-feature lower bound for perturbed non-zero values.

    For a feature whose raw minimum is 0, -1 means "absent"; a perturbed present value is kept
    above the smallest present training value instead of being clipped into absence."""
    norm = QuantileNormalizer.load(normalizer_path(dataset, fold))
    X = load_table(dataset, "train", fold).X
    raw_min = norm.inverse_transform(pd.DataFrame(-np.ones((1, X.shape[1])), columns=norm.feature_names))
    floor = np.full(X.shape[1], -1.0)
    for i in np.flatnonzero(raw_min.to_numpy()[0] == 0):
        present = X[:, i][X[:, i] > -1]
        floor[i] = present.min() if len(present) else -1.0
    return norm, floor


def perturbation_stability(lm: LoadedModel, method: str, es: EvalSet, E: np.ndarray,
                           rng: np.random.Generator) -> dict:
    norm, floor = perturbation_space(lm.dataset, lm.fold)
    idx = np.sort(rng.choice(len(es.X), size=min(N_PERTURB_ROWS, len(es.X)), replace=False))
    X0, t0, E0 = es.X[idx], es.target[idx], E[idx]
    raw = norm.inverse_transform(pd.DataFrame(X0, columns=norm.feature_names)).to_numpy()
    movable = raw != 0
    Xr = np.repeat(X0, N_PERTURB, axis=0)
    noise = rng.normal(0.0, SIGMA, Xr.shape) * np.repeat(movable, N_PERTURB, axis=0)
    Xp = np.clip(Xr + noise, floor, 1.0).astype(np.float32)
    Xp = np.where(np.repeat(movable, N_PERTURB, axis=0), Xp, Xr)
    Ep = attribute(lm, method, Xp, np.repeat(t0, N_PERTURB), es.b)
    Er = np.repeat(E0, N_PERTURB, axis=0)

    dx = np.linalg.norm(Xr - Xp, axis=1)
    de = np.linalg.norm(Er - Ep, axis=1)
    ok = dx > 0
    ratio = np.full(len(dx), np.nan)
    ratio[ok] = de[ok] / dx[ok]
    lipschitz = np.nanmax(ratio.reshape(-1, N_PERTURB), axis=1)
    rho = rowwise_spearman(np.abs(Er), np.abs(Ep))
    jac = jaccard_rows(_top_mask(rank_order(Er, rng), TOP_J), _top_mask(rank_order(Ep, rng), TOP_J))
    return {"n_rows": len(idx), "lipschitz_mean": float(np.nanmean(lipschitz)),
            "lipschitz_median": float(np.nanmedian(lipschitz)),
            "rank_spearman": float(np.nanmean(rho)), "top5_jaccard": float(np.mean(jac)),
            "attr_norm_mean": float(np.mean(np.linalg.norm(E0, axis=1)))}


# --- seed stability -------------------------------------------------------------------
def global_importance(E: np.ndarray) -> np.ndarray:
    return np.abs(E).mean(axis=0)


def seed_pair_stability(Ea: np.ndarray, ta: np.ndarray, Eb: np.ndarray, tb: np.ndarray,
                        rng: np.random.Generator) -> dict:
    """Ea/Eb: attributions of two seeds on the same evaluation rows (same order)."""
    from scipy.stats import spearmanr

    ga, gb = global_importance(Ea), global_importance(Eb)
    top = lambda g: set(np.lexsort((rng.random(g.shape), -g))[:TOP_J])
    A, B = top(ga), top(gb)
    same = ta == tb
    local = rowwise_spearman(np.abs(Ea[same]), np.abs(Eb[same])) if same.any() else np.array([np.nan])
    return {"global_spearman": float(spearmanr(ga, gb).statistic), "global_top5_jaccard": len(A & B) / len(A | B),
            "local_spearman": float(np.nanmean(local)), "same_target_rate": float(same.mean())}


# --- summaries (shared by Phase A and Phase B RQ3) ----------------------------------------
def _mean_std(df: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    agg = df.groupby(keys)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg.insert(0, "n", df.groupby(keys).size())
    return agg.reset_index()


def summarize(faith: pd.DataFrame, pert: pd.DataFrame, seed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = ["comprehensiveness", "sufficiency", "comprehensiveness_random", "sufficiency_random"]
    aopc = (faith.groupby(["exp_id", "dataset", "model", "method"], as_index=False)[raw + ["full_drop"]].mean()
            .assign(k="aopc"))
    both = pd.concat([faith.assign(k=faith["k"].astype(str)), aopc], ignore_index=True)
    # Fractions of the total effect p(x) - p(b): comparable across models of different confidence.
    for c in raw:
        both[f"{c}_frac"] = both[c] / both["full_drop"]
    cols = ["full_drop"] + raw + [f"{c}_frac" for c in raw]
    fsum = _mean_std(both, ["dataset", "model", "method", "k"], cols)
    order = {k: i for i, k in enumerate([*map(str, sorted(faith["k"].unique())), "aopc"])}
    fsum = fsum.sort_values(["dataset", "model", "method", "k"], key=lambda s: s.map(order) if s.name == "k" else s)

    psum = _mean_std(pert, ["dataset", "model", "method"],
                     ["rank_spearman", "top5_jaccard", "lipschitz_median", "attr_norm_mean"])
    psum.columns = ["dataset", "model", "method"] + [f"perturb_{c}" for c in psum.columns[3:]]
    ssum = _mean_std(seed, ["dataset", "model", "method"],
                     ["global_spearman", "global_top5_jaccard", "local_spearman"])
    ssum.columns = ["dataset", "model", "method"] + [f"seed_{c}" for c in ssum.columns[3:]]
    return fsum, psum.merge(ssum, on=["dataset", "model", "method"], how="left")
