"""RQ3 on Phase B (ĉ): faithfulness and stability, and comparison with Phase A (seeds 0-2).

Prerequisites: Stage 2 runs (scripts/run_stage2.py) and Phase A RQ3 (scripts/run_rq3.py).
Outputs (results/phase_b/rq3/): the Phase A file set (faithfulness_detail, perturbation_detail,
seed_detail, faithfulness_summary, stability_summary), plus
  phase_ab_faithfulness.csv   AOPC fractions, Phase A (seeds 0-2) vs Phase B
  phase_ab_stability.csv      seed and perturbation stability, Phase A (seeds 0-2) vs Phase B

Usage:
    uv run python scripts/run_rq3_phase_b.py
    uv run python scripts/run_rq3_phase_b.py --summary-only
"""

from __future__ import annotations

import argparse

import pandas as pd

from common.data import ROOT
from phase_a.faithfulness import summarize
from phase_b.rq3 import run_dataset

OUT = ROOT / "results" / "phase_b" / "rq3"
A_DIR = ROOT / "results" / "phase_a" / "rq3"
DATASETS = ("onestop", "hatexplain", "unfair_tos")
SEEDS = (0, 1, 2)
KEYS = ["dataset", "model", "method"]


def compare(fsum_b: pd.DataFrame, ssum_b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fa = pd.read_csv(A_DIR / "faithfulness_detail.csv")
    pa = pd.read_csv(A_DIR / "perturbation_detail.csv")
    sa = pd.read_csv(A_DIR / "seed_detail.csv")
    fa, pa = fa[fa["seed"].isin(SEEDS)], pa[pa["seed"].isin(SEEDS)]
    sa = sa[sa["seed_a"].isin(SEEDS) & sa["seed_b"].isin(SEEDS)]
    fsum_a, ssum_a = summarize(fa, pa, sa)

    fcols = ["comprehensiveness_frac_mean", "sufficiency_frac_mean", "comprehensiveness_random_frac_mean",
             "sufficiency_random_frac_mean", "full_drop_mean"]
    pick = lambda f: f[f["k"] == "aopc"][KEYS + fcols]
    faith = pick(fsum_a).merge(pick(fsum_b), on=KEYS, suffixes=("_A", "_B"), how="outer")
    scols = ["seed_global_spearman_mean", "seed_global_top5_jaccard_mean", "seed_local_spearman_mean",
             "perturb_rank_spearman_mean", "perturb_top5_jaccard_mean"]
    stab = ssum_a[KEYS + scols].merge(ssum_b[KEYS + scols], on=KEYS, suffixes=("_A", "_B"), how="outer")
    return faith, stab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = ("faithfulness_detail", "perturbation_detail", "seed_detail")
    if args.summary_only:
        faith, pert, seed = (pd.read_csv(OUT / f"{n}.csv") for n in names)
    else:
        parts = [run_dataset(ds, log=lambda s: print(s, flush=True)) for ds in DATASETS]
        faith, pert, seed = (pd.DataFrame([r for p in parts for r in p[j]]).round(5) for j in range(3))
        for n, df in zip(names, (faith, pert, seed)):
            df.to_csv(OUT / f"{n}.csv", index=False)
    fsum, ssum = summarize(faith, pert, seed)
    fsum.round(4).to_csv(OUT / "faithfulness_summary.csv", index=False)
    ssum.round(4).to_csv(OUT / "stability_summary.csv", index=False)
    fc, sc = compare(fsum, ssum)
    fc.round(4).to_csv(OUT / "phase_ab_faithfulness.csv", index=False)
    sc.round(4).to_csv(OUT / "phase_ab_stability.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 100):
        print(fc.round(3).to_string(index=False))
        print(sc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
