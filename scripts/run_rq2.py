"""RQ2 summary for both phases: does the extra capacity of a KAN over a GAM improve accuracy?

Pairwise comparisons on the same (fold, seed) runs (Phase A: ψ, seeds 0-2 to match Phase B;
Phase B: ĉ, where a pair shares the Stage 1 encoder seed, so encoder variance cancels):

  GAM - Linear        nonlinear univariate effects
  KAN-1 - GAM         same additive structure, different function family / training
  KAN-deep - KAN-1    feature interactions (proposal)
  KAN-deep - MLP      same interaction capacity, edge functions vs node activations
  MLP - GAM           interactions in general (black-box)

Plus model size and KAN sparsity (pruning acceptance, active edges).

Output: results/phase_b/rq2/{pairwise.csv, kan_sparsity.csv}
"""

from __future__ import annotations

import json

import pandas as pd

from common.data import ROOT

OUT = ROOT / "results" / "phase_b" / "rq2"
PRIMARY = {"onestop": "test_macro_f1", "hatexplain": "test_macro_f1", "unfair_tos": "test_micro_f1"}
PAIRS = [("gam", "linear"), ("kan1", "gam"), ("kandeep", "kan1"), ("kandeep", "mlp"), ("mlp", "gam")]
SEEDS = (0, 1, 2)


def load_runs() -> pd.DataFrame:
    a = pd.read_csv(ROOT / "results" / "phase_a" / "summary" / "metrics_all.csv").assign(phase="A")
    b = pd.read_csv(ROOT / "results" / "phase_b" / "stage2" / "summary" / "metrics_all.csv")
    b = b[b["input"] == "chat"].assign(phase="B")
    runs = pd.concat([a, b], ignore_index=True)
    runs = runs[runs["seed"].isin(SEEDS)]
    runs["fold"] = runs["fold"].fillna(-1).astype(int)
    return runs


def pairwise(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (phase, dataset), g in runs.groupby(["phase", "dataset"]):
        metric = PRIMARY[dataset]
        wide = g.pivot_table(index=["fold", "seed"], columns="model", values=metric)
        size = g.groupby("model")["n_params"].mean()
        for m1, m2 in PAIRS:
            diff = (wide[m1] - wide[m2]).dropna()
            rows.append({"phase": phase, "dataset": dataset, "metric": metric.removeprefix("test_"),
                         "comparison": f"{m1} - {m2}", "score_1": wide[m1].mean(), "score_2": wide[m2].mean(),
                         "diff_mean": diff.mean(), "diff_std": diff.std(), "frac_positive": (diff > 0).mean(),
                         "n_pairs": len(diff), "n_params_1": size.get(m1), "n_params_2": size.get(m2)})
    return pd.DataFrame(rows)


def kan_sparsity() -> pd.DataFrame:
    rows = []
    for phase, runs_dir, pattern in (("A", ROOT / "results" / "phase_a" / "runs", "A-*-kan*"),
                                     ("B", ROOT / "results" / "phase_b" / "stage2" / "runs", "B-*-kan*-chat-*")):
        for d in sorted(runs_dir.glob(pattern)):
            cfg_seed = int(d.name.rsplit("-s", 1)[1])
            if cfg_seed not in SEEDS:
                continue
            m = json.loads((d / "metrics.json").read_text())
            k = m["kan"]
            rows.append({"phase": phase, "exp_id": d.name, "dataset": d.name.split("-")[1],
                         "model": "kan1" if "-kan1-" in d.name else "kandeep",
                         "pruning_accepted": k["pruning_accepted"], "edges_before": k["active_edges_before_prune"],
                         "edges_final": k["active_edges_final"]})
    df = pd.DataFrame(rows)
    return (df.groupby(["phase", "dataset", "model"], as_index=False)
            .agg(n=("exp_id", "size"), pruning_accepted=("pruning_accepted", "mean"),
                 edges_before=("edges_before", "mean"), edges_final=("edges_final", "mean")))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pw, sp = pairwise(load_runs()), kan_sparsity()
    fmt = dict(index=False, lineterminator="\n", float_format="%.4f")
    pw.to_csv(OUT / "pairwise.csv", **fmt)
    sp.to_csv(OUT / "kan_sparsity.csv", **fmt)
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(pw.round(3).to_string(index=False))
        print(sp.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
