"""Phase B concept leakage check (src/phase_b/leakage.py).

Usage:
    uv run python scripts/run_leakage.py                       # all datasets, seeds 0-2
    uv run python scripts/run_leakage.py --datasets onestop
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from phase_b import stage1
from phase_b.leakage import RESULTS, run_dataset
from phase_b.stage2 import load_config

PRIMARY = {"onestop": "test_macro_f1", "hatexplain": "test_macro_f1", "unfair_tos": "test_micro_f1"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="*", default=list(PRIMARY), choices=list(PRIMARY))
    args = parser.parse_args()
    cfg = load_config()

    runs, concepts = zip(*(run_dataset(d, cfg["seeds"], cfg["tuning_seed"]) for d in args.datasets))
    runs, concepts = pd.concat(runs, ignore_index=True), pd.concat(concepts, ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    fmt = dict(index=False, lineterminator="\n", float_format="%.4f")
    runs.to_csv(RESULTS / "runs.csv", **fmt)

    rows = []
    for (dataset, model), g in runs.groupby(["dataset", "model"]):
        piv = g.pivot_table(index=["fold", "seed"], columns="input",
                            values=[PRIMARY[dataset], "test_auroc_macro"], dropna=False)
        for metric in (PRIMARY[dataset], "test_auroc_macro"):
            p = piv[metric]
            gain = p["psi+chat"] - p["psi"]
            rows.append({"dataset": dataset, "model": model, "metric": metric.removeprefix("test_"),
                         **{inp: p[inp].mean() for inp in ("psi", "chat", "psi+chat", "resid")},
                         "gain_psi+chat_vs_psi": gain.mean(), "gain_std": gain.std(),
                         "gain_frac_positive": (gain > 0).mean(), "n_pairs": len(gain)})
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "summary.csv", **fmt)
    (concepts.groupby(["dataset", "concept"], as_index=False)[["resid_auroc", "resid_std"]].mean()
     .sort_values(["dataset", "resid_auroc"], ascending=[True, False]).to_csv(RESULTS / "per_concept.csv", **fmt))
    (RESULTS / "meta.json").write_text(json.dumps(stage1._provenance(stage1.load_config()), indent=2) + "\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
