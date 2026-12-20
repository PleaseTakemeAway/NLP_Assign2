"""S2/S3: Phase A (ψ) vs Phase B inputs (ĉ, hpca, h), same classifiers, same test sets.

Inputs: psi = Phase A features; chat = Stage 2 (predicted concepts); hpca = Reference on h
reduced by PCA to #concepts dims; h = Reference on the full encoder representation.

Phase A ran seeds 0-4, Phase B seeds 0-2; the comparison uses Phase A seeds 0-2 only so the
run sets match (OneStopEnglish: 5 folds x 3 seeds = 15 runs per model, others 3 runs).
Differences (input - ψ) are computed per matched (fold, seed) pair and then averaged.

Output: results/phase_b/stage2/summary/phase_a_vs_b.csv (long format: one row per dataset, model, input)
"""

from __future__ import annotations

import pandas as pd

from common.data import ROOT

A = ROOT / "results" / "phase_a" / "summary" / "metrics_all.csv"
B = ROOT / "results" / "phase_b" / "stage2" / "summary" / "metrics_all.csv"
OUT = ROOT / "results" / "phase_b" / "stage2" / "summary" / "phase_a_vs_b.csv"
PRIMARY = {"onestop": "test_macro_f1", "hatexplain": "test_macro_f1", "unfair_tos": "test_micro_f1"}
EXTRA = ["test_accuracy", "test_auroc_macro", "test_macro_f1", "hatecheck_accuracy", "hatecheck_macro_f1"]
MODELS = ["linear", "gam", "mlp", "kan1", "kandeep"]
INPUTS = ["psi", "chat", "hpca", "h"]


def main() -> None:
    a = pd.read_csv(A).query("seed <= 2").assign(input="psi")
    b = pd.read_csv(B)
    runs = pd.concat([a, b], ignore_index=True)
    runs["fold"] = runs["fold"].fillna(-1).astype(int)
    keys = ["dataset", "model", "fold", "seed"]
    rows = []
    for dataset, primary in PRIMARY.items():
        metrics = [primary] + [m for m in EXTRA if m != primary]
        for model in MODELS:
            sub = runs[(runs.dataset == dataset) & (runs.model == model)]
            pa = sub[sub.input == "psi"].set_index(keys)
            for inp in INPUTS:
                pb = sub[sub.input == inp].set_index(keys)
                common = pa.index.intersection(pb.index)
                if len(common) == 0:
                    continue
                row = {"dataset": dataset, "model": model, "input": inp, "n_pairs": len(common), "primary": primary}
                for m in metrics:
                    if m not in pb or pb[m].isna().all():
                        continue
                    va, vb = pa.loc[common, m], pb.loc[common, m]
                    row |= {m: vb.mean(), f"{m}__std": vb.std(),
                            f"{m}__delta_vs_psi": (vb - va).mean(), f"{m}__delta_std": (vb - va).std()}
                rows.append(row)
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, lineterminator="\n", float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for dataset, primary in PRIMARY.items():
            d = out[out.dataset == dataset]
            print(f"\n{dataset} ({primary}, mean over matched runs)")
            print(d.pivot(index="model", columns="input", values=primary).reindex(MODELS)
                  [[c for c in INPUTS if c in set(d.input)]].round(3))


if __name__ == "__main__":
    main()
