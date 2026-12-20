"""RQ1 on Phase B: linguistic alignment of shape functions learned on ĉ (docs/PHASE_B.md §7).

Same definitions as Phase A (src/phase_a/interpret.py): native terms (Linear, GAM, KAN-1) and
partial dependence (all models), direction = Spearman ρ over a training-quantile grid,
|ρ| >= 0.3, scored against the expected sign in the feature spec. Differences:

- the grid and the PD reference rows come from each model's own training input, the
  cross-fitted train ĉ of its Stage 1 encoder seed;
- the data direction is computed on train ĉ (what the classifier saw), and the Phase A data
  direction on ψ is kept for reference;
- every pair carries a reliability flag for its concept (§12.5): test R² < 0.5 (S1) or
  residual AUROC >= 0.55 (concept leakage). Summaries are reported for all pairs and for
  reliable pairs only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common.data import ROOT
from phase_a import interpret as A
from phase_b import stage2

RESULTS = ROOT / "results" / "phase_b" / "rq1"
R2_MIN, RESID_AUROC_MAX = 0.5, 0.55


def final_runs(datasets=("onestop", "hatexplain", "unfair_tos")) -> list[str]:
    abbr = stage2.ABBR
    return sorted(p.name for d in datasets for p in (stage2.RESULTS / "runs").glob(f"B-{abbr[d]}-*-chat-fv0*"))


def load(exp_id: str) -> A.LoadedModel:
    return A.LoadedModel(exp_id, results=stage2.RESULTS, checkpoints=stage2.CHECKPOINTS)


def alignment_rows(exp_id: str) -> list[dict]:
    lm = load(exp_id)
    train_X = stage2.load_inputs(lm.dataset, "train", lm.fold, lm.seed).X
    return A.alignment_rows(exp_id, lm=lm, train_X=train_X)


def data_direction(X: np.ndarray, y: np.ndarray, c: int, i: int) -> tuple[float, str]:
    """Same rule as phase_a.interpret.data_direction, on a given input matrix."""
    target = y[:, c] if y.ndim == 2 else (y == c).astype(float)
    if np.ptp(X[:, i]) == 0:
        return 0.0, "flat"
    res = spearmanr(X[:, i], target)
    rho, p = float(res.statistic), float(res.pvalue)
    if np.isnan(rho) or p >= A.DATA_P:
        return (0.0 if np.isnan(rho) else rho), "flat"
    return rho, ("+" if rho > 0 else "-")


def concept_flags() -> pd.DataFrame:
    """Per (dataset, concept): test R² (S1), residual AUROC (leakage), and the reliability flag."""
    q = pd.read_csv(ROOT / "results" / "phase_b" / "stage1" / "summary" / "concept_quality.csv")
    q = q[q["split"] == "test"][["dataset", "concept", "r2_mean"]].rename(columns={"r2_mean": "test_r2"})
    lk = pd.read_csv(ROOT / "results" / "phase_b" / "leakage" / "per_concept.csv")[["dataset", "concept", "resid_auroc"]]
    f = q.merge(lk, on=["dataset", "concept"], how="left", validate="one_to_one")
    f["low_r2"] = f["test_r2"] < R2_MIN
    f["leaky"] = f["resid_auroc"] >= RESID_AUROC_MAX
    f["reliable"] = ~(f["low_r2"] | f["leaky"])
    return f


def compute(datasets=("onestop", "hatexplain", "unfair_tos"), log=print) -> pd.DataFrame:
    runs = final_runs(datasets)
    rows = []
    for k, eid in enumerate(runs, 1):
        rows += alignment_rows(eid)
        if k % 15 == 0 or k == len(runs):
            log(f"  {k}/{len(runs)} runs")
    detail = pd.DataFrame(rows)

    # data directions on train ĉ (per encoder seed and fold) and on ψ (Phase A, per fold)
    dirs = []
    for (dataset, fold, seed), _ in detail.groupby(["dataset", "fold", "seed"], dropna=False):
        fold = None if pd.isna(fold) else int(fold)
        chat = stage2.load_inputs(dataset, "train", fold, seed)
        for name, i, cls, _exp in A.expected_pairs(dataset):
            c = chat.class_names.index(cls)
            rho_b, d_b = data_direction(chat.X, chat.y, c, i)
            rho_a, d_a = A.data_direction(dataset, fold, i, cls)
            dirs.append({"dataset": dataset, "fold": fold, "seed": seed, "feature": name, "class": cls,
                         "data_rho": round(rho_b, 4), "data_direction": d_b,
                         "data_direction_psi": d_a})
    dirs = pd.DataFrame(dirs)
    detail["fold"] = detail["fold"].astype("Int64")
    dirs["fold"] = dirs["fold"].astype("Int64")
    detail = detail.merge(dirs, on=["dataset", "fold", "seed", "feature", "class"], how="left", validate="many_to_one")
    detail["observed"] = np.where(detail["status"] == "aligned", detail["expected"],
                                  np.where(detail["status"] == "flat", "flat",
                                           np.where(detail["expected"] == "+", "-", "+")))
    detail["agrees_with_data"] = detail["observed"] == detail["data_direction"]
    flags = concept_flags().rename(columns={"concept": "feature"})
    detail = detail.merge(flags, on=["dataset", "feature"], how="left", validate="many_to_one")
    assert detail["reliable"].notna().all()
    return detail


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    """Alignment rates for all pairs and for reliable-concept pairs (Phase A's summary rule)."""
    parts = [A.summarize(detail).assign(pairs="all"),
             A.summarize(detail[detail["reliable"].astype(bool)]).assign(pairs="reliable")]
    return pd.concat(parts, ignore_index=True)


def phase_a_detail(seeds=(0, 1, 2)) -> pd.DataFrame:
    a = pd.read_csv(ROOT / "results" / "phase_a" / "rq1" / "alignment_detail.csv")
    return a[a["seed"].isin(seeds)]


def compare_with_phase_a(detail_b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(1) alignment rates A vs B on matched seeds, all and reliable pairs;
    (2) per-pair direction agreement: does the model on ĉ learn the same direction as on ψ?"""
    a = phase_a_detail()
    rel = concept_flags().rename(columns={"concept": "feature"})[["dataset", "feature", "reliable"]]
    a = a.merge(rel, on=["dataset", "feature"], how="left")
    rates = []
    for pairs, (da, db) in {"all": (a, detail_b),
                            "reliable": (a[a["reliable"].astype(bool)], detail_b[detail_b["reliable"].astype(bool)])}.items():
        sa, sb = A.summarize(da), A.summarize(db)
        m = sa.merge(sb, on=["dataset", "model", "method"], suffixes=("_A", "_B"))
        rates.append(m.assign(pairs=pairs))
    rates = pd.concat(rates, ignore_index=True)
    cols = ["pairs", "dataset", "model", "method", "n_pairs_A", "n_pairs_B", "aligned_rate_mean_A",
            "aligned_rate_mean_B", "opposite_rate_mean_A", "opposite_rate_mean_B", "flat_rate_mean_A",
            "flat_rate_mean_B"]
    rates = rates[cols]

    keys = ["dataset", "model", "method", "fold", "seed", "feature", "class"]
    da, db = a.copy(), detail_b.copy()
    for d in (da, db):
        d["fold"] = d["fold"].fillna(-1).astype(int)
    m = da[keys + ["observed"]].merge(db[keys + ["observed", "reliable"]], on=keys, suffixes=("_A", "_B"))
    m["same"] = m["observed_A"] == m["observed_B"]
    m["both_directional"] = (m["observed_A"] != "flat") & (m["observed_B"] != "flat")
    m["flipped"] = m["both_directional"] & ~m["same"]
    agree = (m.groupby(["dataset", "model", "method", "reliable"])
             .agg(n=("same", "size"), same_direction=("same", "mean"), flipped=("flipped", "mean"))
             .reset_index())
    return rates, agree
