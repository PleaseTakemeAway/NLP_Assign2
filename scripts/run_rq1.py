"""RQ1: linguistic alignment of shape functions + KAN edge-function figures.

Prerequisites: final runs in results/phase_a/runs and checkpoints/phase_a (run_baselines.py).
Outputs (results/phase_a/rq1/):
  alignment_detail.csv        one row per (run, method, feature, class)
  alignment_summary.csv       aligned / opposite / flat rates per (dataset, model, method)
  feature_directions.csv      per (dataset, feature, class): expected, data, and each model's
                              majority direction over its runs
  figures/kan1_<dataset>.png  KAN-1 edge functions (native, raw feature axis, 5 seeds)

Usage:
    uv run python scripts/run_rq1.py
    uv run python scripts/run_rq1.py --figures-only
"""

from __future__ import annotations

import argparse
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase_a.experiment import RESULTS
from phase_a.features.normalize import QuantileNormalizer
from phase_a.features.table import load_table, normalizer_path
from phase_a.interpret import (LoadedModel, alignment_rows, data_direction, expected_pairs, final_runs,
                               grid_points, summarize)

OUT = RESULTS / "rq1"
ARROW = {"+": "↑", "-": "↓", "flat": "–"}
# Reference palette (dataviz skill): one series hue, recessive neutrals, text inks.
SERIES, GRID, TEXT, TEXT2 = "#257de0", "#e6e6e6", "#191919", "#666666"
FIG_CLASS = {"onestop": ["adv"], "hatexplain": ["hatespeech", "offensive"], "unfair_tos": None}  # None = all


def compute() -> pd.DataFrame:
    rows = [r for eid in final_runs() for r in alignment_rows(eid)]
    detail = pd.DataFrame(rows)
    keys = detail[["dataset", "fold", "feature", "class"]].drop_duplicates()
    data_dir = []
    for k in keys.itertuples(index=False):
        index_of = {name: i for name, i, *_ in expected_pairs(k.dataset)}  # pairs repeat features per class
        fold = None if pd.isna(k.fold) else int(k.fold)
        rho, d = data_direction(k.dataset, fold, index_of[k.feature], k[3])
        data_dir.append({**k._asdict(), "data_rho": round(rho, 4), "data_direction": d})
    detail = detail.merge(pd.DataFrame(data_dir).rename(columns={"_3": "class"}),
                          on=["dataset", "fold", "feature", "class"], how="left")
    observed = np.where(detail["status"] == "aligned", detail["expected"],
                        np.where(detail["status"] == "flat", "flat",
                                 np.where(detail["expected"] == "+", "-", "+")))
    detail["observed"] = observed
    detail["agrees_with_data"] = detail["observed"] == detail["data_direction"]
    return detail


def feature_table(detail: pd.DataFrame) -> pd.DataFrame:
    def majority(s):
        top, n = Counter(s).most_common(1)[0]
        return f"{top} ({n}/{len(s)})"

    per_fold = detail.drop_duplicates(["dataset", "fold", "feature", "class"])  # data direction is per fold
    base = per_fold.groupby(["dataset", "feature", "class"]).agg(
        expected=("expected", "first"),
        data=("data_direction", lambda s: majority(s.tolist())))
    cols = {}
    for (model, method), g in detail.groupby(["model", "method"]):
        cols[f"{model}_{method}"] = g.groupby(["dataset", "feature", "class"])["observed"].agg(
            lambda s: majority(s.tolist()))
    return base.join(pd.DataFrame(cols)).reset_index()


def plot_kan1(dataset: str, detail: pd.DataFrame) -> None:
    fold = 0 if dataset == "onestop" else None
    runs = [r for r in final_runs([dataset]) if "-kan1-" in r and (fold is None or f"-f{fold}-" in r)]
    tr = load_table(dataset, "train", fold)
    norm = QuantileNormalizer.load(normalizer_path(dataset, fold))
    pairs = [p for p in expected_pairs(dataset) if FIG_CLASS[dataset] is None or p[2] in FIG_CLASS[dataset]]
    models = [LoadedModel(r) for r in runs]

    ncol = 5
    nrow = int(np.ceil(len(pairs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.5 * nrow), squeeze=False)
    sub = detail[(detail["model"] == "kan1") & (detail["method"] == "native")]
    if fold is not None:
        sub = sub[sub["fold"] == fold]
    for ax, (name, i, cls, expected) in zip(axes.flat, pairs):
        col = tr.X[:, i]
        c = tr.class_names.index(cls)
        lo = col.min()
        # Zero-inflated features: the quantile gap between the mass at the minimum (raw 0) and the
        # smallest non-zero value holds no training data; the spline there is unconstrained and,
        # mapped back to raw units, collapses into a vertical spike. Draw the minimum as a point
        # and the curve only over the observed non-zero range.
        point_mass = (col == lo).mean() >= 0.05
        start = np.unique(col)[1] if point_mass and len(np.unique(col)) > 1 else lo
        z = np.linspace(start, col.max(), 101).astype(np.float32)

        def raw(zs):
            frame = pd.DataFrame(-1.0, index=range(len(zs)), columns=tr.feature_names)
            frame[name] = zs
            return norm.inverse_transform(frame)[name].to_numpy()

        for lm in models:
            ax.plot(raw(z), lm.native_terms(i, z, len(tr.feature_names))[:, c],
                    color=SERIES, lw=1.5, alpha=0.75, solid_capstyle="round")
            if point_mass:
                z0 = np.array([lo], dtype=np.float32)
                ax.plot(raw(z0), lm.native_terms(i, z0, len(tr.feature_names))[:, c], "o",
                        color=SERIES, ms=5, alpha=0.75, mec="white", mew=1)
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        raw_q = norm.inverse_transform(pd.DataFrame({n: tr.X[:, j] for j, n in enumerate(tr.feature_names)}))[name]
        ax.plot(np.quantile(raw_q, np.linspace(0.05, 0.95, 19)), np.full(19, ax.get_ylim()[0]), "|",
                color=TEXT2, ms=6, alpha=0.6, clip_on=False)
        cell = sub[(sub["feature"] == name) & (sub["class"] == cls)]
        n_al = int((cell["status"] == "aligned").sum())
        n_pruned = int(cell["feature_pruned"].sum())
        data_d = cell["data_direction"].iloc[0] if len(cell) else "flat"
        # Name the class unless the figure shows a single class (OneStopEnglish: adv only).
        single_class = FIG_CLASS[dataset] is not None and len(FIG_CLASS[dataset]) == 1
        head = name if single_class else f"{name} ({cls})"
        pruned = f", {n_pruned} pruned" if n_pruned else ""
        ax.set_title(f"{head}\nexp {ARROW[expected]} · data {ARROW[data_d]} · KAN {n_al}/{len(cell)}{pruned}",
                     fontsize=7.5, color=TEXT, loc="left")
        ax.tick_params(labelsize=7, colors=TEXT2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    for ax in list(axes.flat)[len(pairs):]:
        ax.axis("off")
    scope = "fold 0, " if fold is not None else ""
    ylab = "centred logit contribution" if tr.y.ndim == 1 else "logit contribution"
    fig.suptitle(f"KAN-1 edge functions φ₀,c,i on {dataset} ({scope}{len(models)} seeds; y: {ylab}; x: raw feature value; "
                 f"dot: value 0; ticks: train 5–95% quantiles; KAN n/{len(models)} = seeds aligned with expectation)",
                 fontsize=9, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / f"kan1_{dataset}.png", dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        detail = pd.read_csv(OUT / "alignment_detail.csv")
    else:
        detail = compute()
        detail.to_csv(OUT / "alignment_detail.csv", index=False, lineterminator="\n")
        summarize(detail).to_csv(OUT / "alignment_summary.csv", index=False, lineterminator="\n", float_format="%.4f")
        feature_table(detail).to_csv(OUT / "feature_directions.csv", index=False, lineterminator="\n")
    for dataset in ("onestop", "hatexplain", "unfair_tos"):
        plot_kan1(dataset, detail)
        print(f"[ok] figure {dataset}")
    s = summarize(detail)
    with pd.option_context("display.width", 200):
        print(s[["dataset", "model", "method", "n_runs", "n_pairs", "aligned_rate_mean", "aligned_rate_std",
                 "opposite_rate_mean", "flat_rate_mean"]].round(3).to_string(index=False))
        d = detail.drop_duplicates(["dataset", "fold", "feature", "class"])
        print("\nexpectation vs data direction (per dataset, pairs x folds):")
        print(pd.crosstab(d["dataset"], d["expected"] == d["data_direction"]).rename(
            columns={True: "data matches expectation", False: "data differs"}))


if __name__ == "__main__":
    main()
