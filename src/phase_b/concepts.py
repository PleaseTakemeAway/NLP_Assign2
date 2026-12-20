"""Concept targets and concept-quality metrics for Phase B (docs/PHASE_B.md §5, §7).

Concepts are exactly the Phase A features: same names, same order, same normalized
values (quantile -> [-1, 1], fitted on train). Stage 1 regresses them from text.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from common.data import load_texts
from phase_a.features.table import SPEC_DIR, SPEC_OF, VERSION, load_table


@dataclass
class ConceptData:
    """Texts and concept targets of one split of one (dataset, fold) table."""
    sample_id: np.ndarray
    texts: list[str]
    C: np.ndarray            # (n, d) normalized Phase A features
    concept_names: list[str]


def spec_groups(dataset: str) -> dict[str, str]:
    """Feature name -> spec group (task / lexical / surface / syntactic / discourse)."""
    spec = yaml.safe_load((SPEC_DIR / f"{SPEC_OF[dataset]}_{VERSION}.yaml").read_text())
    return {f["name"]: f["group"] for f in spec["features"]}


def head_partition(dataset: str, concept_groups: dict[str, list[str]]) -> dict[str, list[int]]:
    """Head name -> indices of its concepts in spec order. Heads without concepts are dropped."""
    groups = spec_groups(dataset)
    names = list(groups)
    parts = {head: [i for i, n in enumerate(names) if groups[n] in members]
             for head, members in concept_groups.items()}
    parts = {h: idx for h, idx in parts.items() if idx}
    covered = sorted(i for idx in parts.values() for i in idx)
    if covered != list(range(len(names))):
        missing = [names[i] for i in set(range(len(names))) - set(covered)]
        raise ValueError(f"{dataset}: concepts not covered by any head: {missing}")
    return parts


def load_concepts(dataset: str, split: str, fold: int | None = None) -> ConceptData:
    table = load_table(dataset, split, fold)
    texts = load_texts(dataset).set_index("sample_id").loc[table.sample_id, "text"].tolist()
    return ConceptData(table.sample_id, texts, table.X, table.feature_names)


def concept_metrics(C: np.ndarray, C_hat: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Per-concept R², Spearman ρ and MAE of predicted vs. true concepts.

    R² is relative to the split's own mean. A concept that is constant on the split
    gets NaN for R² and ρ (there is no variance to explain).
    """
    rows = []
    for j, name in enumerate(names):
        y, p = C[:, j].astype(np.float64), C_hat[:, j].astype(np.float64)
        sst = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - float(((y - p) ** 2).sum()) / sst if sst > 0 else np.nan
        rho = spearmanr(y, p).statistic if np.ptp(y) > 0 and np.ptp(p) > 0 else np.nan
        rows.append({"concept": name, "r2": r2, "spearman": float(rho), "mae": float(np.abs(y - p).mean()),
                     "frac_at_min": float((y <= y.min() + 1e-9).mean())})
    return pd.DataFrame(rows)


def summarize(per_concept: pd.DataFrame) -> dict:
    r2 = per_concept["r2"].dropna()
    return {"r2_mean": float(r2.mean()), "r2_median": float(r2.median()),
            "frac_r2_ge_0.5": float((r2 >= 0.5).mean()),
            "spearman_mean": float(per_concept["spearman"].dropna().mean()),
            "mae_mean": float(per_concept["mae"].mean())}
