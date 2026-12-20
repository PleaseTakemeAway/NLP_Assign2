"""RQ1: shape functions and linguistic alignment (docs/PHASE_A.md §8.1).

Two shape-function definitions, both evaluated on a per-feature grid of training quantiles
(in the normalized [-1, 1] space; the transform is monotone, so directions match raw units):

- native  (Linear, GAM, KAN-1): the model's own additive term for feature i.
    Linear: w_{c,i} * z;  GAM (EBM): term score;  KAN-1: first-layer edge phi_{0,c,i}(z).
    These sum to the logits up to per-class intercepts (tests/test_interpret.py). For softmax (multiclass) models the term is centred
    across classes, s_{c,i} = f_{c,i} - mean_c' f_{c',i}, which is the feature's effect on
    the log-odds of class c against the class average. Multilabel terms are used as is.
- pd (all models, incl. MLP and KAN-deep): partial dependence of the mean log p_c over a
    fixed reference sample of training rows when feature i is set to z.
    KAN-deep's first-layer edges feed hidden nodes, not classes, so it has no native
    class-specific shape function (§7.2, limitation 2).

Direction of a curve: Spearman rho between z and s(z) (sign of s(z_max) - s(z_min) when
there are only two grid points). |rho| >= RHO_MIN counts as a direction; otherwise "flat".
A (feature, class, expected sign) pair is "aligned", "opposite", or "flat".
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr

from phase_a.experiment import CHECKPOINTS, RESULTS, TASK
from phase_a.features.table import SPEC_DIR, SPEC_OF, VERSION, load_table

RHO_MIN = 0.3
N_GRID = 21
N_REF = 300
DATA_P = 0.01  # data direction: significance level of the sample-level Spearman correlation
NATIVE_MODELS = ("linear", "gam", "kan1")


# --- loading ---------------------------------------------------------------------------
def run_config(exp_id: str, results=RESULTS) -> dict:
    return yaml.safe_load((results / "runs" / exp_id / "config.yaml").read_text())


class LoadedModel:
    """A saved final run with predict_proba and (where defined) native shape terms.

    `results` / `checkpoints` default to Phase A; Phase B passes its Stage 2 directories.
    """

    def __init__(self, exp_id: str, results=RESULTS, checkpoints=CHECKPOINTS):
        self.exp_id = exp_id
        cfg = run_config(exp_id, results)
        self.dataset, self.model, self.params = cfg["dataset"], cfg["model"], cfg["params"]
        self.fold, self.seed = cfg["fold"], cfg["seed"]
        self.task = TASK[self.dataset]
        ckpt = checkpoints / exp_id
        if self.model in ("linear", "gam"):
            self.est = joblib.load(ckpt / "model.joblib")  # multilabel: list of per-label models
        elif self.model == "mlp":
            from phase_a.models.baselines import MLPModel

            state = torch.load(ckpt / "model.pt", weights_only=False)
            tr = load_table(self.dataset, "train", self.fold)
            self.est = MLPModel(self.task, tr.X.shape[1], len(tr.class_names), state["params"], self.seed)
            self.est.net.load_state_dict(state["state_dict"])
        else:
            from kan import KAN

            self.est = KAN.loadckpt(str(ckpt / "kan"))
            self.est.save_act = False
            self.est.symbolic_enabled = False

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model in ("linear", "gam"):
            if self.task == "multilabel":
                return np.column_stack([m.predict_proba(X)[:, 1] for m in self.est])
            return self.est.predict_proba(X)
        if self.model == "mlp":
            return self.est.predict_proba(X)
        with torch.no_grad():
            logits = self.est(torch.tensor(X, dtype=torch.float32))
        return (torch.sigmoid(logits) if self.task == "multilabel" else torch.softmax(logits, 1)).numpy()

    def native_terms(self, i: int, z: np.ndarray, n_features: int) -> np.ndarray:
        """Additive term of feature i at values z -> (len(z), C); centred for multiclass."""
        X = np.zeros((len(z), n_features), dtype=np.float32)
        X[:, i] = z
        if self.model == "linear":
            models = self.est if self.task == "multilabel" else [self.est]
            coefs = np.vstack([m.coef_ for m in models])  # (C, d) (binary per-label rows when multilabel)
            terms = np.outer(z, coefs[:, i])
        elif self.model == "gam":
            if self.task == "multilabel":
                terms = np.column_stack([m.eval_terms(X)[:, i] for m in self.est])
            else:
                terms = self.est.eval_terms(X)[:, i, :]
        elif self.model == "kan1":
            with torch.no_grad():
                terms = self.est.act_fun[0](torch.tensor(X))[2][:, :, i].numpy()  # postacts (n, out, in)
        else:
            raise ValueError(f"{self.model} has no native class-specific shape function")
        if self.task == "multiclass":
            terms = terms - terms.mean(axis=1, keepdims=True)
        return terms


# --- curves and directions -------------------------------------------------------------
def grid_points(train_X: np.ndarray, i: int) -> np.ndarray:
    return np.unique(np.quantile(train_X[:, i], np.linspace(0, 1, N_GRID)))


def pd_curve(lm: LoadedModel, X_ref: np.ndarray, i: int, z: np.ndarray) -> np.ndarray:
    """Mean log p_c over the reference rows with feature i set to each z -> (len(z), C)."""
    stacked = np.repeat(X_ref[None], len(z), axis=0)
    stacked[:, :, i] = z[:, None]
    proba = lm.predict_proba(stacked.reshape(-1, X_ref.shape[1]).astype(np.float32))
    logp = np.log(np.clip(proba, 1e-12, 1.0)).reshape(len(z), len(X_ref), -1)
    return logp.mean(axis=1)


def direction(z: np.ndarray, s: np.ndarray) -> tuple[float, str]:
    if len(z) < 2 or np.ptp(s) < 1e-9:
        return 0.0, "flat"
    rho = float(np.sign(s[-1] - s[0])) if len(z) == 2 else float(spearmanr(z, s).statistic)
    if np.isnan(rho) or abs(rho) < RHO_MIN:
        return (0.0 if np.isnan(rho) else rho), "flat"
    return rho, ("+" if rho > 0 else "-")


def data_direction(dataset: str, fold, i: int, cls: str) -> tuple[float, str]:
    """Empirical direction in the training data: sample-level Spearman correlation between the
    feature and membership in the class (or label); a direction only if p < DATA_P.

    It separates "the expectation is wrong for this corpus" from "the model deviates from the
    data" when a model curve is not aligned with the expectation. (A bin-level correlation was
    tried first and is unsuitable for zero-inflated features: one large zero bin against several
    noisy non-zero bins hides a clear presence effect.)"""
    tr = load_table(dataset, "train", fold)
    c = tr.class_names.index(cls)
    target = tr.y[:, c] if tr.y.ndim == 2 else (tr.y == c).astype(float)
    if np.ptp(tr.X[:, i]) == 0:
        return 0.0, "flat"
    res = spearmanr(tr.X[:, i], target)
    rho, p = float(res.statistic), float(res.pvalue)
    if np.isnan(rho) or p >= DATA_P:
        return (0.0 if np.isnan(rho) else rho), "flat"
    return rho, ("+" if rho > 0 else "-")


def expected_pairs(dataset: str) -> list[tuple[str, int, str, str]]:
    """[(feature, feature index, class, expected sign)] from the feature spec."""
    spec = yaml.safe_load((SPEC_DIR / f"{SPEC_OF[dataset]}_{VERSION}.yaml").read_text())
    return [(f["name"], i, c, sign) for i, f in enumerate(spec["features"]) for c, sign in f["expected"].items()]


def alignment_rows(exp_id: str, lm: LoadedModel | None = None, train_X: np.ndarray | None = None) -> list[dict]:
    """Phase A by default; Phase B passes its loaded model and its own training inputs (ĉ)."""
    lm = lm or LoadedModel(exp_id)
    tr = load_table(lm.dataset, "train", lm.fold)
    if train_X is not None:
        assert train_X.shape == tr.X.shape
        tr.X = train_X
    rng = np.random.default_rng(0)
    X_ref = tr.X[rng.choice(len(tr.X), size=min(N_REF, len(tr.X)), replace=False)]
    rows = []
    for name, i, cls, expected in expected_pairs(lm.dataset):
        z = grid_points(tr.X, i)
        c = tr.class_names.index(cls)
        methods = {"pd": pd_curve(lm, X_ref, i, z)}
        if lm.model in NATIVE_MODELS:
            methods["native"] = lm.native_terms(i, z, tr.X.shape[1])
        for method, curve in methods.items():
            rho, observed = direction(z, curve[:, c])
            status = "flat" if observed == "flat" else ("aligned" if observed == expected else "opposite")
            # KAN-1: a "flat" curve may simply be a feature removed by pruning. For softmax models the
            # curve is centred across classes, so it is zero only if the edges of feature i to *all*
            # classes are pruned; for multilabel, the edge to label c alone decides.
            pruned = False
            if lm.model == "kan1":
                mask = lm.est.act_fun[0].mask  # (in_dim, out_dim)
                pruned = bool((mask[i, c] if lm.task == "multilabel" else mask[i, :].sum()).item() == 0)
            rows.append({"exp_id": exp_id, "dataset": lm.dataset, "model": lm.model, "fold": lm.fold,
                         "seed": lm.seed, "method": method, "feature": name, "class": cls,
                         "expected": expected, "rho": round(rho, 4), "status": status, "n_grid": len(z),
                         "feature_pruned": pruned})
    return rows


def final_runs(datasets=("onestop", "hatexplain", "unfair_tos")) -> list[str]:
    abbr = {"onestop": "ose", "hatexplain": "hx", "unfair_tos": "ut"}
    return sorted(p.name for d in datasets for p in (RESULTS / "runs").glob(f"A-{abbr[d]}-*"))


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    """Alignment rate per run, then mean/std over runs per (dataset, model, method)."""
    per_run = (detail.assign(aligned=detail["status"] == "aligned", opposite=detail["status"] == "opposite",
                             flat=detail["status"] == "flat")
               .groupby(["dataset", "model", "method", "exp_id"])[["aligned", "opposite", "flat"]].mean())
    agg = per_run.groupby(["dataset", "model", "method"]).agg(["mean", "std"])
    agg.columns = [f"{a}_rate_{b}" for a, b in agg.columns]
    agg.insert(0, "n_runs", per_run.groupby(["dataset", "model", "method"]).size())
    agg.insert(1, "n_pairs", detail.groupby(["dataset", "model", "method"])["feature"].size()
               // agg["n_runs"])
    return agg.reset_index()
