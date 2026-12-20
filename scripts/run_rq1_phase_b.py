"""RQ1 on Phase B (ĉ): linguistic alignment, comparison with Phase A, KAN-1 edge-function figures.

Prerequisites: Stage 2 runs (scripts/run_stage2.py), Phase A RQ1 (scripts/run_rq1.py),
Stage 1 concept quality and the leakage check (scripts/run_leakage.py).
Outputs (results/phase_b/rq1/):
  alignment_detail.csv         one row per (run, method, concept, class), with reliability flags
  alignment_summary.csv        aligned / opposite / flat rates per (dataset, model, method), all vs reliable pairs
  phase_ab_rates.csv           the same rates for Phase A (seeds 0-2) and Phase B side by side
  phase_ab_direction.csv       per-pair agreement between the directions learned on ψ and on ĉ
  concept_flags.csv            test R², residual AUROC, reliability per concept
  figures/kan1_<dataset>.png   KAN-1 edge functions, Phase A (grey) vs Phase B (blue)

Usage:
    uv run python scripts/run_rq1_phase_b.py
    uv run python scripts/run_rq1_phase_b.py --figures-only
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase_a import interpret as A
from phase_a.features.normalize import QuantileNormalizer
from phase_a.features.table import load_table, normalizer_path
from phase_b.rq1 import RESULTS, compare_with_phase_a, compute, concept_flags, load, summarize
from phase_b.stage2 import ABBR

ARROW = {"+": "↑", "-": "↓", "flat": "–"}
# Same palette as the Phase A figures; Phase A is the recessive (grey) reference series.
SERIES, REF, GRID, TEXT, TEXT2 = "#257de0", "#9a9a9a", "#e6e6e6", "#191919", "#666666"
FIG_CLASS = {"onestop": ["adv"], "hatexplain": ["hatespeech", "offensive"], "unfair_tos": None}
SEEDS = (0, 1, 2)
FMT = dict(index=False, lineterminator="\n", float_format="%.4f")


def plot_kan1(dataset: str, detail: pd.DataFrame, flags: pd.DataFrame) -> None:
    fold = 0 if dataset == "onestop" else None
    fpart = "-f0" if fold is not None else ""
    runs_a = [A.LoadedModel(f"A-{ABBR[dataset]}-kan1-fv0{fpart}-s{s}") for s in SEEDS]
    runs_b = [load(f"B-{ABBR[dataset]}-kan1-chat-fv0{fpart}-s{s}") for s in SEEDS]
    tr = load_table(dataset, "train", fold)
    norm = QuantileNormalizer.load(normalizer_path(dataset, fold))
    pairs = [p for p in A.expected_pairs(dataset) if FIG_CLASS[dataset] is None or p[2] in FIG_CLASS[dataset]]
    a_detail = pd.read_csv(RESULTS.parent.parent / "phase_a" / "rq1" / "alignment_detail.csv")
    flag = flags[flags["dataset"] == dataset].set_index("concept")

    ncol = 5
    nrow = int(np.ceil(len(pairs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.6 * nrow), squeeze=False)

    def native_cells(det, name, cls):
        d = det[(det["model"] == "kan1") & (det["method"] == "native") & (det["feature"] == name)
                & (det["class"] == cls) & (det["seed"].isin(SEEDS))]
        return d[d["fold"] == fold] if fold is not None else d

    for ax, (name, i, cls, expected) in zip(axes.flat, pairs):
        col = tr.X[:, i]
        lo = col.min()
        point_mass = (col == lo).mean() >= 0.05  # zero-inflated: draw the minimum as a point (see run_rq1.py)
        start = np.unique(col)[1] if point_mass and len(np.unique(col)) > 1 else lo
        z = np.linspace(start, col.max(), 101).astype(np.float32)

        def raw(zs):
            frame = pd.DataFrame(-1.0, index=range(len(zs)), columns=tr.feature_names)
            frame[name] = zs
            return norm.inverse_transform(frame)[name].to_numpy()

        c = tr.class_names.index(cls)
        for models, color, lw in ((runs_a, REF, 1.2), (runs_b, SERIES, 1.6)):
            for lm in models:
                ax.plot(raw(z), lm.native_terms(i, z, len(tr.feature_names))[:, c], color=color, lw=lw,
                        alpha=0.8, solid_capstyle="round")
                if point_mass:
                    z0 = np.array([lo], dtype=np.float32)
                    ax.plot(raw(z0), lm.native_terms(i, z0, len(tr.feature_names))[:, c], "o", color=color,
                            ms=4.5, alpha=0.8, mec="white", mew=1)
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        na = int((native_cells(a_detail, name, cls)["status"] == "aligned").sum())
        nb = int((native_cells(detail, name, cls)["status"] == "aligned").sum())
        f = flag.loc[name]
        warn = []
        if f["low_r2"]:
            warn.append(f"R² {f['test_r2']:.2f}")
        if f["leaky"]:
            warn.append(f"leak {f['resid_auroc']:.2f}")
        single = FIG_CLASS[dataset] is not None and len(FIG_CLASS[dataset]) == 1
        head = name if single else f"{name} ({cls})"
        sub = f"exp {ARROW[expected]} · A {na}/{len(SEEDS)} · B {nb}/{len(SEEDS)}"
        ax.set_title(f"{head}{'  ⚠ ' + ', '.join(warn) if warn else ''}\n{sub}", fontsize=7.5,
                     color=TEXT, loc="left")
        ax.tick_params(labelsize=7, colors=TEXT2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    for ax in list(axes.flat)[len(pairs):]:
        ax.axis("off")
    scope = "fold 0, " if fold is not None else ""
    fig.suptitle(f"KAN-1 edge functions on {dataset} ({scope}seeds 0–2): grey = Phase A (ψ), blue = Phase B (ĉ). "
                 f"x: raw concept value; A/B n/3 = seeds aligned with the expected direction; "
                 f"⚠ = unreliable concept (test R² < 0.5 or residual AUROC ≥ 0.55)",
                 fontsize=9, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / f"kan1_{dataset}.png", dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    flags = concept_flags()
    if args.figures_only:
        detail = pd.read_csv(RESULTS / "alignment_detail.csv")
    else:
        detail = compute()
        detail.to_csv(RESULTS / "alignment_detail.csv", **FMT)
        flags.to_csv(RESULTS / "concept_flags.csv", **FMT)
        summarize(detail).to_csv(RESULTS / "alignment_summary.csv", **FMT)
        rates, agree = compare_with_phase_a(detail)
        rates.to_csv(RESULTS / "phase_ab_rates.csv", **FMT)
        agree.to_csv(RESULTS / "phase_ab_direction.csv", **FMT)
        with pd.option_context("display.width", 220, "display.max_rows", 100):
            print(rates.round(3).to_string(index=False))
            print(agree.round(3).to_string(index=False))
    for dataset in ("onestop", "hatexplain", "unfair_tos"):
        plot_kan1(dataset, detail, flags)
        print(f"[ok] figure {dataset}")


if __name__ == "__main__":
    main()
