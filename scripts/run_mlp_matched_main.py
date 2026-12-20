"""Re-run parameter-matched MLP as the MAIN TABLE MLP baseline across all inputs and RQs.

Non-destructive: does NOT touch results/phase_a, results/phase_b, checkpoints/phase_a, or
checkpoints/phase_b. Writes everything under results/mlp_matched_main/ and
checkpoints/mlp_matched_main/.

Stages:
  1. Train & tune (lr in {0.001, 0.003} on seed 0) 1-hidden-layer ReLU MLP matched to
     KAN-deep's mean n_params over seeds 0-2 for each (dataset, input, fold) where KAN-deep
     was executed (psi, chat, hpca for all 3 datasets; h for onestop only). Evaluate HateCheck
     for hatexplain (psi, chat, hpca). Build phase_a_vs_b_matched.csv & mlp_matched_vs_tuned.csv.
  2. RQ2 pairwise comparisons (pairwise_matched.csv).
  3. RQ1 linguistic alignment (alignment_detail_{a,b}.csv, phase_ab_rates_matched.csv).
  4. RQ3 faithfulness & stability (detail files, phase_ab_{faithfulness,stability}_matched.csv).
  5. RQ3 encoder-fixed stability (seed_detail.csv, comparison_matched.csv).
  6. Qualitative error analysis (ut_matched_mlp_errors.csv) & updated fig_seed_overlay_models.png.
"""

from __future__ import annotations

import itertools
import json
import time
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from common.data import ROOT
from phase_a import experiment as A_exp
from phase_a import faithfulness as F
from phase_a import interpret as A_interp
from phase_a.features.table import load_table
from phase_a.metrics import SELECTION_METRIC
from phase_b import rq1 as B_rq1
from phase_b import rq3 as B_rq3
from phase_b import stage2 as B_s2

OUT = ROOT / "results" / "mlp_matched_main"
CKPT = ROOT / "checkpoints" / "mlp_matched_main"
OUT_A, CKPT_A = OUT / "phase_a", CKPT / "phase_a"
OUT_B, CKPT_B = OUT / "phase_b", CKPT / "phase_b"
OUT_EF, CKPT_EF = OUT / "rq3_encfixed", CKPT / "rq3_encfixed"

ABBR = A_exp.ABBR
TASK = A_exp.TASK
FOLDS = A_exp.FOLDS
PRIMARY = {"onestop": "test_macro_f1", "hatexplain": "test_macro_f1", "unfair_tos": "test_micro_f1"}
PRIMARY_SHORT = {"onestop": "macro_f1", "hatexplain": "macro_f1", "unfair_tos": "micro_f1"}
MODELS = ["linear", "gam", "mlp", "kan1", "kandeep"]
INPUTS_ALL = ["psi", "chat", "hpca", "h"]
SEEDS = (0, 1, 2)
LR_GRID = (0.001, 0.003)
WEIGHT_DECAY = 0.0001
PAIRS = [("gam", "linear"), ("kan1", "gam"), ("kandeep", "kan1"), ("kandeep", "mlp"), ("mlp", "gam")]
DATASETS = ("onestop", "hatexplain", "unfair_tos")
EXTRA_METRICS = ["test_accuracy", "test_auroc_macro", "test_macro_f1", "hatecheck_accuracy", "hatecheck_macro_f1"]
ENCODER_FIXED = 0
FMT = dict(index=False, lineterminator="\n", float_format="%.4f")


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def _matched_targets() -> list[tuple[str, str]]:
    return [
        ("onestop", "psi"), ("onestop", "chat"), ("onestop", "hpca"), ("onestop", "h"),
        ("hatexplain", "psi"), ("hatexplain", "chat"), ("hatexplain", "hpca"),
        ("unfair_tos", "psi"), ("unfair_tos", "chat"), ("unfair_tos", "hpca"),
    ]


def _kandeep_metrics_path(dataset: str, inp: str, fold, seed: int) -> Path:
    fpart = "" if fold is None else f"-f{fold}"
    if inp == "psi":
        return A_exp.RESULTS / "runs" / f"A-{ABBR[dataset]}-kan2-fv0{fpart}-s{seed}" / "metrics.json"
    return B_s2.RESULTS / "runs" / f"B-{ABBR[dataset]}-kan2-{inp}-fv0{fpart}-s{seed}" / "metrics.json"


def _exp_id(dataset: str, inp: str, fold, seed: int) -> str:
    fpart = "" if fold is None else f"-f{fold}"
    if inp == "psi":
        return f"A-{ABBR[dataset]}-mlp_matched-fv0{fpart}-s{seed}"
    return f"B-{ABBR[dataset]}-mlp_matched-{inp}-fv0{fpart}-s{seed}"


def _run_one(dataset: str, inp: str, params: dict, fold, seed: int) -> dict:
    if inp == "psi":
        return A_exp.run(dataset, "mlp", params, fold, seed)
    return B_s2.run(dataset, "mlp", params, fold, seed, inp=inp, train_input="crossfit")


def _metrics_row(eid: str, dataset: str, inp: str, fold, seed: int, width: int, lr: float,
                 target: float, metrics: dict) -> dict:
    row = {
        "exp_id": eid,
        "dataset": dataset,
        "model": "mlp",
        "input": inp,
        "depth": 1,
        "fold": -1 if fold is None else int(fold),
        "seed": seed,
        "width": width,
        "lr": lr,
        "n_params": metrics["n_params"],
        "kandeep_n_params": round(target, 1),
        "fit_seconds": metrics["fit_seconds"],
    }
    for part in ("val", "test", "hatecheck"):
        for k, v in metrics.get(part, {}).items():
            if not k.startswith("f1__"):
                row[f"{part}_{k}"] = v
    return row


def stage1_train_and_summarize() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== Stage 1: Train, tune, save checkpoints, evaluate HateCheck ===", flush=True)
    (OUT / "tuning").mkdir(parents=True, exist_ok=True)
    (OUT / "summary").mkdir(parents=True, exist_ok=True)

    tuning_rows = []
    run_rows = []

    for dataset, inp in _matched_targets():
        sel_key = SELECTION_METRIC[TASK[dataset]]
        for fold in FOLDS[dataset]:
            # Input dim d and class count C
            if inp == "psi":
                tr = load_table(dataset, "train", fold)
            else:
                tr = B_s2.load_inputs(dataset, "train", fold, 0, inp, "crossfit")
            d, C = tr.X.shape[1], len(tr.class_names)

            kan_n_params = [
                json.loads(_kandeep_metrics_path(dataset, inp, fold, s).read_text())["n_params"]
                for s in SEEDS
            ]
            target = sum(kan_n_params) / len(kan_n_params)
            width = max(2, round((target - C) / (d + 1 + C)))

            # Tune lr on seed 0
            best_lr, best_val = None, -float("inf")
            fold_tune = []
            for lr in LR_GRID:
                params = {"layers": 1, "width": width, "lr": lr, "weight_decay": WEIGHT_DECAY}
                res = _run_one(dataset, inp, params, fold, 0)
                val_score = float(res["metrics"]["val"][sel_key])
                fold_tune.append({
                    "dataset": dataset, "input": inp, "fold": -1 if fold is None else int(fold),
                    "width": width, "lr": lr, "n_params": res["metrics"]["n_params"],
                    "kandeep_n_params": round(target, 1), "val_score": val_score,
                    "fit_seconds": res["metrics"]["fit_seconds"], "selected": False,
                })
                if val_score > best_val:
                    best_val = val_score
                    best_lr = lr
            for r in fold_tune:
                if r["lr"] == best_lr:
                    r["selected"] = True
            tuning_rows.extend(fold_tune)

            # Final runs across seeds 0-2
            params = {"layers": 1, "width": width, "lr": best_lr, "weight_decay": WEIGHT_DECAY}
            out_root, ckpt_root = (OUT_A, CKPT_A) if inp == "psi" else (OUT_B, CKPT_B)
            for seed in SEEDS:
                t0 = time.time()
                eid = _exp_id(dataset, inp, fold, seed)
                res = _run_one(dataset, inp, params, fold, seed)
                run_dir = out_root / "runs" / eid
                ckpt_dir = ckpt_root / eid
                run_dir.mkdir(parents=True, exist_ok=True)
                ckpt_dir.mkdir(parents=True, exist_ok=True)

                metrics = res["metrics"]
                if dataset == "hatexplain" and inp in ("psi", "chat", "hpca"):
                    if inp == "psi":
                        metrics["hatecheck"] = A_exp._hatecheck(res["estimator"], run_dir)
                    else:
                        metrics["hatecheck"] = B_s2._hatecheck(res["estimator"], seed, inp, run_dir, "crossfit")

                cfg = {
                    "exp_id": eid,
                    "dataset": dataset,
                    "model": "mlp",
                    "params": params,
                    "fold": fold,
                    "seed": seed,
                    "input": inp,
                    "train_input": "crossfit" if inp != "psi" else None,
                    "kandeep_n_params_target": round(target, 1),
                }
                (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
                (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
                res["estimator"].save(ckpt_dir)
                class_names = (load_table(dataset, "train", fold).class_names
                               if inp == "psi" else res["class_names"])
                pd.DataFrame(res["p_test"], columns=[f"p__{c}" for c in class_names]).assign(
                    sample_id=res["test_ids"]).to_parquet(ckpt_dir / "predictions_test.parquet", index=False)

                row = _metrics_row(eid, dataset, inp, fold, seed, width, best_lr, target, metrics)
                run_rows.append(row)
                prim_col = PRIMARY[dataset]
                print(
                    f"[ok] {eid} w={width} lr={best_lr} params={metrics['n_params']}/{target:.0f} "
                    f"{prim_col}={row.get(prim_col, float('nan')):.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    tuning_df = pd.DataFrame(tuning_rows)
    runs_df = pd.DataFrame(run_rows)
    tuning_df.to_csv(OUT / "tuning" / "mlp_matched_tuning.csv", **FMT)
    runs_df.to_csv(OUT / "summary" / "mlp_matched_runs.csv", **FMT)

    # Build phase_a_vs_b_matched.csv
    orig_ab = pd.read_csv(ROOT / "results" / "phase_b" / "stage2" / "summary" / "phase_a_vs_b.csv")
    orig_ab["param_matched"] = np.where(orig_ab["model"] == "mlp", False, np.nan)
    # Keep object/nullable boolean neatly as string "True"/"False"/"" when saving
    orig_ab = orig_ab.copy()
    matched_keys = set(_matched_targets())

    # Replace matched MLP rows with freshly computed stats
    kept_rows = []
    for rec in orig_ab.to_dict(orient="records"):
        if rec["model"] == "mlp" and (rec["dataset"], rec["input"]) in matched_keys:
            continue
        rec["param_matched"] = ("False" if rec["model"] == "mlp" else "")
        kept_rows.append(rec)

    new_mlp_rows = []
    keys = ["fold", "seed"]
    for dataset in DATASETS:
        primary = PRIMARY[dataset]
        metrics_list = [primary] + [m for m in EXTRA_METRICS if m != primary]
        sub = runs_df[runs_df["dataset"] == dataset]
        pa = sub[sub["input"] == "psi"].set_index(keys)
        for inp in INPUTS_ALL:
            pb = sub[sub["input"] == inp]
            if len(pb) == 0:
                continue
            pb = pb.set_index(keys)
            common = pa.index.intersection(pb.index)
            row = {
                "dataset": dataset,
                "model": "mlp",
                "input": inp,
                "n_pairs": len(common),
                "primary": primary,
                "param_matched": "True",
            }
            for m in metrics_list:
                if m not in pb or pb[m].isna().all():
                    continue
                va, vb = pa.loc[common, m], pb.loc[common, m]
                row[m] = vb.mean()
                row[f"{m}__std"] = vb.std()
                row[f"{m}__delta_vs_psi"] = (vb - va).mean()
                row[f"{m}__delta_std"] = (vb - va).std()
            new_mlp_rows.append(row)

    ab_matched = pd.DataFrame(kept_rows + new_mlp_rows)
    # Restore canonical row ordering (dataset, model, input)
    ds_ord = {d: i for i, d in enumerate(DATASETS)}
    m_ord = {m: i for i, m in enumerate(MODELS)}
    i_ord = {inp: i for i, inp in enumerate(INPUTS_ALL)}
    ab_matched = ab_matched.sort_values(
        by=["dataset", "model", "input"],
        key=lambda s: s.map(ds_ord if s.name == "dataset" else (m_ord if s.name == "model" else i_ord)),
    ).reset_index(drop=True)
    # Align column order with original + param_matched
    cols = list(pd.read_csv(ROOT / "results" / "phase_b" / "stage2" / "summary" / "phase_a_vs_b.csv").columns) + ["param_matched"]
    ab_matched = ab_matched[cols]
    ab_matched.to_csv(OUT / "summary" / "phase_a_vs_b_matched.csv", **FMT)

    # Build mlp_matched_vs_tuned.csv
    a_orig = pd.read_csv(ROOT / "results" / "phase_a" / "summary" / "metrics_all.csv").query("seed <= 2").assign(input="psi")
    b_orig = pd.read_csv(ROOT / "results" / "phase_b" / "stage2" / "summary" / "metrics_all.csv")
    orig_runs = pd.concat([a_orig, b_orig], ignore_index=True)
    orig_runs["fold"] = orig_runs["fold"].fillna(-1).astype(int)

    cmp_rows = []
    for dataset, inp in _matched_targets():
        primary = PRIMARY[dataset]
        m_sub = runs_df[(runs_df["dataset"] == dataset) & (runs_df["input"] == inp)].set_index(["fold", "seed"])
        t_sub = orig_runs[(orig_runs["dataset"] == dataset) & (orig_runs["input"] == inp) & (orig_runs["model"] == "mlp")].set_index(["fold", "seed"])
        k_sub = orig_runs[(orig_runs["dataset"] == dataset) & (orig_runs["input"] == inp) & (orig_runs["model"] == "kandeep")].set_index(["fold", "seed"])
        common = m_sub.index.intersection(t_sub.index).intersection(k_sub.index)
        diff_mk = m_sub.loc[common, primary] - k_sub.loc[common, primary]
        diff_mt = m_sub.loc[common, primary] - t_sub.loc[common, primary]
        cmp_rows.append({
            "dataset": dataset,
            "input": inp,
            "primary": primary,
            "n": len(common),
            "width_mean": m_sub.loc[common, "width"].mean(),
            "n_params_matched": m_sub.loc[common, "n_params"].mean(),
            "n_params_kandeep": k_sub.loc[common, "n_params"].mean(),
            "n_params_tuned": t_sub.loc[common, "n_params"].mean(),
            "mlp_matched": m_sub.loc[common, primary].mean(),
            "mlp_tuned": t_sub.loc[common, primary].mean(),
            "kandeep": k_sub.loc[common, primary].mean(),
            "matched_minus_kandeep": diff_mk.mean(),
            "matched_minus_kandeep_std": diff_mk.std(),
            "frac_matched_better_than_kandeep": (diff_mk > 0).mean(),
            "matched_minus_tuned": diff_mt.mean(),
        })
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(OUT / "summary" / "mlp_matched_vs_tuned.csv", **FMT)
    return runs_df, cmp_df


def stage2_rq2(runs_df: pd.DataFrame) -> None:
    print("=== Stage 2: RQ2 pairwise comparisons ===", flush=True)
    (OUT / "rq2").mkdir(parents=True, exist_ok=True)
    a = pd.read_csv(ROOT / "results" / "phase_a" / "summary" / "metrics_all.csv").query("seed <= 2")
    a = a[a["model"] != "mlp"].assign(phase="A", input="psi")
    b = pd.read_csv(ROOT / "results" / "phase_b" / "stage2" / "summary" / "metrics_all.csv")
    b = b[(b["input"] == "chat") & (b["model"] != "mlp")].assign(phase="B")

    m_a = runs_df[runs_df["input"] == "psi"].assign(phase="A")
    m_b = runs_df[runs_df["input"] == "chat"].assign(phase="B")

    runs = pd.concat([a, b, m_a, m_b], ignore_index=True)
    runs["fold"] = runs["fold"].fillna(-1).astype(int)

    rows = []
    for phase in ("A", "B"):
        for dataset, metric in PRIMARY.items():
            sub = runs[(runs["phase"] == phase) & (runs["dataset"] == dataset)]
            for m1, m2 in PAIRS:
                d1 = sub[sub["model"] == m1].set_index(["fold", "seed"])
                d2 = sub[sub["model"] == m2].set_index(["fold", "seed"])
                common = d1.index.intersection(d2.index)
                assert len(common) > 0, (phase, dataset, m1, m2)
                s1, s2 = d1.loc[common, metric], d2.loc[common, metric]
                diff = s1 - s2
                rows.append({
                    "phase": phase,
                    "dataset": dataset,
                    "metric": PRIMARY_SHORT[dataset],
                    "comparison": f"{m1} - {m2}",
                    "score_1": s1.mean(),
                    "score_2": s2.mean(),
                    "diff_mean": diff.mean(),
                    "diff_std": diff.std(),
                    "frac_positive": (diff > 0).mean(),
                    "n_pairs": len(common),
                    "n_params_1": d1.loc[common, "n_params"].mean(),
                    "n_params_2": d2.loc[common, "n_params"].mean(),
                })
    pw = pd.DataFrame(rows)
    pw.to_csv(OUT / "rq2" / "pairwise_matched.csv", **FMT)
    print(pw[pw["comparison"].isin(["kandeep - mlp", "mlp - gam"])].to_string(index=False), flush=True)


def stage3_rq1() -> None:
    print("=== Stage 3: RQ1 linguistic alignment ===", flush=True)
    (OUT / "rq1").mkdir(parents=True, exist_ok=True)

    # Phase A (psi)
    rows_a = []
    for dataset in DATASETS:
        for fold in FOLDS[dataset]:
            for seed in SEEDS:
                eid = _exp_id(dataset, "psi", fold, seed)
                lm = A_interp.LoadedModel(eid, results=OUT_A, checkpoints=CKPT_A)
                rows_a.extend(A_interp.alignment_rows(eid, lm=lm))
    detail_a = pd.DataFrame(rows_a)
    keys = detail_a[["dataset", "fold", "feature", "class"]].drop_duplicates()
    data_dir_a = []
    for k in keys.itertuples(index=False):
        index_of = {name: i for name, i, *_ in A_interp.expected_pairs(k.dataset)}
        fold = None if pd.isna(k.fold) else int(k.fold)
        rho, d = A_interp.data_direction(k.dataset, fold, index_of[k.feature], k[3])
        data_dir_a.append({**k._asdict(), "data_rho": round(rho, 4), "data_direction": d})
    detail_a = detail_a.merge(
        pd.DataFrame(data_dir_a).rename(columns={"_3": "class"}),
        on=["dataset", "fold", "feature", "class"], how="left",
    )
    detail_a["observed"] = np.where(
        detail_a["status"] == "aligned", detail_a["expected"],
        np.where(detail_a["status"] == "flat", "flat", np.where(detail_a["expected"] == "+", "-", "+")),
    )
    detail_a["agrees_with_data"] = detail_a["observed"] == detail_a["data_direction"]
    detail_a.to_csv(OUT / "rq1" / "alignment_detail_a.csv", **FMT)

    # Phase B (chat)
    rows_b = []
    for dataset in DATASETS:
        for fold in FOLDS[dataset]:
            for seed in SEEDS:
                eid = _exp_id(dataset, "chat", fold, seed)
                lm = A_interp.LoadedModel(eid, results=OUT_B, checkpoints=CKPT_B)
                train_X = B_s2.load_inputs(lm.dataset, "train", lm.fold, lm.seed).X
                rows_b.extend(A_interp.alignment_rows(eid, lm=lm, train_X=train_X))
    detail_b = pd.DataFrame(rows_b)
    dirs_b = []
    for (dataset, fold, seed), _ in detail_b.groupby(["dataset", "fold", "seed"], dropna=False):
        fold = None if pd.isna(fold) else int(fold)
        chat = B_s2.load_inputs(dataset, "train", fold, seed)
        for name, i, cls, _exp in A_interp.expected_pairs(dataset):
            c = chat.class_names.index(cls)
            rho_b, d_b = B_rq1.data_direction(chat.X, chat.y, c, i)
            rho_a, d_a = A_interp.data_direction(dataset, fold, i, cls)
            dirs_b.append({
                "dataset": dataset, "fold": fold, "seed": seed, "feature": name, "class": cls,
                "data_rho": round(rho_b, 4), "data_direction": d_b, "data_direction_psi": d_a,
            })
    dirs_b_df = pd.DataFrame(dirs_b)
    detail_b["fold"] = detail_b["fold"].astype("Int64")
    dirs_b_df["fold"] = dirs_b_df["fold"].astype("Int64")
    detail_b = detail_b.merge(dirs_b_df, on=["dataset", "fold", "seed", "feature", "class"], how="left", validate="many_to_one")
    detail_b["observed"] = np.where(
        detail_b["status"] == "aligned", detail_b["expected"],
        np.where(detail_b["status"] == "flat", "flat", np.where(detail_b["expected"] == "+", "-", "+")),
    )
    detail_b["agrees_with_data"] = detail_b["observed"] == detail_b["data_direction"]
    flags = B_rq1.concept_flags().rename(columns={"concept": "feature"})
    detail_b = detail_b.merge(flags, on=["dataset", "feature"], how="left", validate="many_to_one")
    assert detail_b["reliable"].notna().all()
    detail_b.to_csv(OUT / "rq1" / "alignment_detail_b.csv", **FMT)

    # Combine into phase_ab_rates_matched.csv
    rel = flags[["dataset", "feature", "reliable"]]
    detail_a_rel = detail_a.merge(rel, on=["dataset", "feature"], how="left")
    rate_parts = []
    for pairs_label, (da, db) in {
        "all": (detail_a_rel, detail_b),
        "reliable": (detail_a_rel[detail_a_rel["reliable"].astype(bool)], detail_b[detail_b["reliable"].astype(bool)]),
    }.items():
        sa, sb = A_interp.summarize(da), A_interp.summarize(db)
        m = sa.merge(sb, on=["dataset", "model", "method"], suffixes=("_A", "_B"))
        rate_parts.append(m.assign(pairs=pairs_label))
    mlp_rates = pd.concat(rate_parts, ignore_index=True)

    orig_rates = pd.read_csv(ROOT / "results" / "phase_b" / "rq1" / "phase_ab_rates.csv")
    cols = list(orig_rates.columns)
    kept = orig_rates[orig_rates["model"] != "mlp"]
    merged = pd.concat([kept, mlp_rates[cols]], ignore_index=True)
    merged = merged.sort_values(["pairs", "dataset", "model", "method"]).reset_index(drop=True)
    merged.to_csv(OUT / "rq1" / "phase_ab_rates_matched.csv", **FMT)
    print(mlp_rates[cols].to_string(index=False), flush=True)


def stage4_rq3() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== Stage 4: RQ3 faithfulness and stability ===", flush=True)
    (OUT / "rq3").mkdir(parents=True, exist_ok=True)

    def run_phase(phase: str, out_root: Path, ckpt_root: Path, is_b: bool):
        faith_rows, pert_rows, seed_rows = [], [], []
        cache: dict[tuple, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        for dataset in DATASETS:
            for fold in FOLDS[dataset]:
                for seed in SEEDS:
                    t0 = time.time()
                    inp = "chat" if is_b else "psi"
                    eid = _exp_id(dataset, inp, fold, seed)
                    lm = A_interp.LoadedModel(eid, results=out_root, checkpoints=ckpt_root)
                    es = B_rq3.eval_set(lm) if is_b else F.eval_set(lm)
                    key = {"exp_id": eid, "dataset": lm.dataset, "model": lm.model, "fold": lm.fold, "seed": lm.seed}
                    E = F.attribute(lm, "ig", es.X, es.target, es.b)
                    for r in F.faithfulness(lm, es, E, _rng(eid, "ig", "faith")):
                        faith_rows.append({**key, "method": "ig", "n_eval": len(es.X), **r})
                    pert_rows.append({**key, "method": "ig", **F.perturbation_stability(lm, "ig", es, E, _rng(eid, "ig", "pert"))})
                    cache.setdefault((lm.fold, lm.model, "ig"), {})[lm.seed] = (E, es.target)
                    print(f"[ok] RQ3-{phase} {eid} ({time.time()-t0:.1f}s)", flush=True)
            # seed pairs for this dataset
        for (fold, model, method), by_seed in cache.items():
            # group by dataset? cache key should include dataset! Fix below.
            pass
        return faith_rows, pert_rows

    def run_phase_clean(phase: str, out_root: Path, ckpt_root: Path, is_b: bool):
        faith_rows, pert_rows, seed_rows = [], [], []
        for dataset in DATASETS:
            cache: dict[tuple, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
            for fold in FOLDS[dataset]:
                for seed in SEEDS:
                    t0 = time.time()
                    inp = "chat" if is_b else "psi"
                    eid = _exp_id(dataset, inp, fold, seed)
                    lm = A_interp.LoadedModel(eid, results=out_root, checkpoints=ckpt_root)
                    es = B_rq3.eval_set(lm) if is_b else F.eval_set(lm)
                    key = {"exp_id": eid, "dataset": lm.dataset, "model": lm.model, "fold": lm.fold, "seed": lm.seed}
                    E = F.attribute(lm, "ig", es.X, es.target, es.b)
                    for r in F.faithfulness(lm, es, E, _rng(eid, "ig", "faith")):
                        faith_rows.append({**key, "method": "ig", "n_eval": len(es.X), **r})
                    pert_rows.append({**key, "method": "ig", **F.perturbation_stability(lm, "ig", es, E, _rng(eid, "ig", "pert"))})
                    cache.setdefault((lm.fold, lm.model, "ig"), {})[lm.seed] = (E, es.target)
                    print(f"[ok] RQ3-{phase} {eid} ({time.time()-t0:.1f}s)", flush=True)
            for (fold, model, method), by_seed in cache.items():
                for sa, sb in itertools.combinations(sorted(by_seed), 2):
                    (Ea, ta), (Eb, tb) = by_seed[sa], by_seed[sb]
                    seed_rows.append({
                        "dataset": dataset, "fold": fold, "model": model, "method": method,
                        "seed_a": sa, "seed_b": sb,
                        **F.seed_pair_stability(Ea, ta, Eb, tb, _rng(dataset, fold, model, method, sa, sb)),
                    })
        return pd.DataFrame(faith_rows).round(5), pd.DataFrame(pert_rows).round(5), pd.DataFrame(seed_rows).round(5)

    fa, pa, sa = run_phase_clean("A", OUT_A, CKPT_A, False)
    fb, pb, sb = run_phase_clean("B", OUT_B, CKPT_B, True)
    fa.to_csv(OUT / "rq3" / "faithfulness_detail_a.csv", index=False)
    pa.to_csv(OUT / "rq3" / "perturbation_detail_a.csv", index=False)
    sa.to_csv(OUT / "rq3" / "seed_detail_a.csv", index=False)
    fb.to_csv(OUT / "rq3" / "faithfulness_detail_b.csv", index=False)
    pb.to_csv(OUT / "rq3" / "perturbation_detail_b.csv", index=False)
    sb.to_csv(OUT / "rq3" / "seed_detail_b.csv", index=False)

    fsum_a, ssum_a = F.summarize(fa, pa, sa)
    fsum_b, ssum_b = F.summarize(fb, pb, sb)

    keys = ["dataset", "model", "method"]
    fcols = ["comprehensiveness_frac_mean", "sufficiency_frac_mean",
             "comprehensiveness_random_frac_mean", "sufficiency_random_frac_mean", "full_drop_mean"]
    pick = lambda f: f[f["k"] == "aopc"][keys + fcols]
    mlp_faith = pick(fsum_a).merge(pick(fsum_b), on=keys, suffixes=("_A", "_B"), how="outer")

    scols = ["seed_global_spearman_mean", "seed_global_top5_jaccard_mean", "seed_local_spearman_mean",
             "perturb_rank_spearman_mean", "perturb_top5_jaccard_mean"]
    mlp_stab = ssum_a[keys + scols].merge(ssum_b[keys + scols], on=keys, suffixes=("_A", "_B"), how="outer")

    orig_faith = pd.read_csv(ROOT / "results" / "phase_b" / "rq3" / "phase_ab_faithfulness.csv")
    orig_stab = pd.read_csv(ROOT / "results" / "phase_b" / "rq3" / "phase_ab_stability.csv")

    merged_faith = pd.concat([orig_faith[orig_faith["model"] != "mlp"], mlp_faith[orig_faith.columns]], ignore_index=True)
    merged_faith = merged_faith.sort_values(keys).reset_index(drop=True)
    merged_faith.round(4).to_csv(OUT / "rq3" / "phase_ab_faithfulness_matched.csv", index=False)

    merged_stab = pd.concat([orig_stab[orig_stab["model"] != "mlp"], mlp_stab[orig_stab.columns]], ignore_index=True)
    merged_stab = merged_stab.sort_values(keys).reset_index(drop=True)
    merged_stab.round(4).to_csv(OUT / "rq3" / "phase_ab_stability_matched.csv", index=False)

    print("MLP faith:\n", mlp_faith.round(4).to_string(index=False), flush=True)
    print("MLP stab:\n", mlp_stab.round(4).to_string(index=False), flush=True)
    return sa, sb


def stage5_rq3_encfixed(seed_a_df: pd.DataFrame, seed_b_df: pd.DataFrame) -> None:
    print("=== Stage 5: RQ3 encoder-fixed stability ===", flush=True)
    OUT_EF.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in DATASETS:
        for fold in FOLDS[dataset]:
            t0 = time.time()
            base_eid = _exp_id(dataset, "chat", fold, ENCODER_FIXED)
            params = yaml.safe_load((OUT_B / "runs" / base_eid / "config.yaml").read_text())["params"]
            models = {0: A_interp.LoadedModel(base_eid, results=OUT_B, checkpoints=CKPT_B)}
            for s in SEEDS[1:]:
                fpart = "" if fold is None else f"-f{fold}"
                eid = f"B-{ABBR[dataset]}-mlp_matched-chat-fv0{fpart}-e{ENCODER_FIXED}-s{s}"
                run_dir, ckpt_dir = OUT_EF / "runs" / eid, CKPT_EF / eid
                res = B_s2.run(dataset, "mlp", params, fold, s, inp="chat", train_input="crossfit", encoder_seed=ENCODER_FIXED)
                run_dir.mkdir(parents=True, exist_ok=True)
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                res["estimator"].save(ckpt_dir)
                (run_dir / "config.yaml").write_text(yaml.safe_dump({
                    "exp_id": eid, "dataset": dataset, "model": "mlp", "params": params,
                    "fold": fold, "seed": s, "encoder_seed": ENCODER_FIXED,
                    "input": "chat", "train_input": "crossfit",
                }, sort_keys=False))
                models[s] = A_interp.LoadedModel(eid, results=OUT_EF, checkpoints=CKPT_EF)

            te = B_s2.load_inputs(dataset, "test", fold, ENCODER_FIXED)
            b = F.reference_point(dataset, fold)
            sets = {}
            for s, lm in models.items():
                if lm.task == "multilabel":
                    row, target = np.nonzero(te.y)
                else:
                    row, target = np.arange(len(te.X)), lm.predict_proba(te.X).argmax(axis=1)
                sets[s] = F.EvalSet(te.X[row], target.astype(np.int64), row, b)

            E = {s: F.attribute(lm, "ig", sets[s].X, sets[s].target, sets[s].b) for s, lm in models.items()}
            for sa, sb in itertools.combinations(SEEDS, 2):
                rows.append({
                    "dataset": dataset, "fold": fold, "model": "mlp", "method": "ig",
                    "seed_a": sa, "seed_b": sb,
                    **F.seed_pair_stability(E[sa], sets[sa].target, E[sb], sets[sb].target,
                                            _rng(dataset, fold, "mlp", "ig", sa, sb)),
                })
            print(f"[ok] encfixed {dataset} fold={fold} ({time.time()-t0:.1f}s)", flush=True)

    detail = pd.DataFrame(rows)
    detail.to_csv(OUT_EF / "seed_detail.csv", **FMT)

    keys = ["dataset", "model", "method"]
    cols = ["global_spearman", "global_top5_jaccard", "local_spearman"]
    fixed = detail.groupby(keys, as_index=False)[cols].mean()
    main_b = seed_b_df.groupby(keys, as_index=False)[cols].mean()
    a_mean = seed_a_df.groupby(keys, as_index=False)[cols].mean()
    mlp_cmp = (
        a_mean.rename(columns={c: f"{c}_A" for c in cols})
        .merge(fixed.rename(columns={c: f"{c}_B_fixed" for c in cols}), on=keys, how="right")
        .merge(main_b.rename(columns={c: f"{c}_B_main" for c in cols}), on=keys, how="left")
    )

    orig_cmp = pd.read_csv(ROOT / "results" / "phase_b" / "rq3_encfixed" / "comparison.csv")
    merged = pd.concat([orig_cmp[orig_cmp["model"] != "mlp"], mlp_cmp[orig_cmp.columns]], ignore_index=True)
    merged = merged.sort_values(keys).reset_index(drop=True)
    merged.to_csv(OUT_EF / "comparison_matched.csv", **FMT)
    print("MLP encfixed cmp:\n", mlp_cmp.round(4).to_string(index=False), flush=True)


def stage6_analysis_and_plot() -> None:
    print("=== Stage 6: UNFAIR-ToS error/attribution summary and updated seed-overlay figure ===", flush=True)
    out_dir = OUT / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 6a. UNFAIR-ToS matched MLP Phase A TP/FP/FN and IG attribution stats
    tr = load_table("unfair_tos", "train", None)
    te = load_table("unfair_tos", "test", None)
    b = F.reference_point("unfair_tos", None)
    fnames = list(tr.feature_names)
    cnames = list(tr.class_names)
    kw_cols = [i for i, n in enumerate(fnames) if n.startswith("kw_")]

    per_seed_rows = []
    for seed in SEEDS:
        eid = _exp_id("unfair_tos", "psi", None, seed)
        m = json.loads((OUT_A / "runs" / eid / "metrics.json").read_text())
        thresholds = np.array([m["thresholds"][c] for c in cnames], dtype=np.float32)
        p_df = pd.read_parquet(CKPT_A / eid / "predictions_test.parquet")
        p_test = p_df[[f"p__{c}" for c in cnames]].to_numpy(dtype=np.float32)
        preds = (p_test >= thresholds[None, :]).astype(int)
        gold = te.y.astype(int)

        lm = A_interp.LoadedModel(eid, results=OUT_A, checkpoints=CKPT_A)

        # Gather all TP, FP, FN (row, label) pairs
        tp_r, tp_c = np.nonzero((gold == 1) & (preds == 1))
        fp_r, fp_c = np.nonzero((gold == 0) & (preds == 1))
        fn_r, fn_c = np.nonzero((gold == 1) & (preds == 0))

        for case, rows_idx, cols_idx in [("TP", tp_r, tp_c), ("FP", fp_r, fp_c), ("FN", fn_r, fn_c)]:
            if len(rows_idx) == 0:
                continue
            X_case = te.X[rows_idx]
            E = F.attribute(lm, "ig", X_case, cols_idx.astype(np.int64), b)
            p_case = p_test[rows_idx, cols_idx]
            own_top1, own_share, neg_share, other_kw_act = [], [], [], []
            for idx_in, (ri, ci) in enumerate(zip(rows_idx, cols_idx)):
                e = E[idx_in]
                own_feat = f"kw_{cnames[ci]}"
                own_i = fnames.index(own_feat) if own_feat in fnames else None
                abs_e = np.abs(e)
                tot_abs = abs_e.sum()
                top1_i = int(np.argmax(abs_e))
                own_top1.append(float(own_i is not None and top1_i == own_i))
                own_share.append(float(abs_e[own_i] / tot_abs) if (own_i is not None and tot_abs > 0) else 0.0)
                neg_share.append(float(np.abs(e[e < 0]).sum() / tot_abs) if tot_abs > 0 else 0.0)
                other_active = any((te.X[ri, ki] > -1.0) for ki in kw_cols if ki != own_i)
                other_kw_act.append(float(other_active))
            per_seed_rows.append({
                "model": "mlp_matched", "seed": seed, "case": case,
                "n": len(rows_idx), "p": float(p_case.mean()),
                "own_kw_top1": float(np.mean(own_top1)),
                "own_kw_share": float(np.mean(own_share)),
                "neg_share": float(np.mean(neg_share)),
                "other_kw_active": float(np.mean(other_kw_act)),
            })

    err_detail = pd.DataFrame(per_seed_rows)
    err_sum = err_detail.groupby(["model", "case"], as_index=False)[
        ["n", "p", "own_kw_top1", "own_kw_share", "neg_share", "other_kw_active"]
    ].mean()
    err_sum = err_sum.sort_values("case").reset_index(drop=True)
    err_sum.round(3).to_csv(out_dir / "ut_matched_mlp_errors.csv", index=False)
    err_detail.round(4).to_csv(out_dir / "ut_matched_mlp_errors_seeds.csv", index=False)
    print("UNFAIR-ToS matched MLP errors:\n", err_sum.round(3).to_string(index=False), flush=True)

    # 6b. Updated 2x4 fig_seed_overlay_models.png
    specs = [
        ("onestop", 0, "mean_sentence_length", "adv"),
        ("unfair_tos", None, "kw_arbitration", "arbitration"),
    ]
    models_plot = [("gam", "gam"), ("kan1", "kan1"), ("kandeep", "kandeep"), ("mlp_matched", "mlp (matched)")]
    colors = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2))
    for r_idx, (ds, fold, feat, cls) in enumerate(specs):
        curves = pd.read_parquet(ROOT / "results" / "analysis_why" / f"8_rq1_curves_{ds}.parquet")
        fold_val = -1 if fold is None else fold
        tr_ds = load_table(ds, "train", fold)
        fi = tr_ds.feature_names.index(feat)
        ci = tr_ds.class_names.index(cls)
        z_mlp = A_interp.grid_points(tr_ds.X, fi)
        rng_ref = np.random.default_rng(0)
        X_ref = tr_ds.X[rng_ref.choice(len(tr_ds.X), size=min(A_interp.N_REF, len(tr_ds.X)), replace=False)]

        for c_idx, (m_key, m_label) in enumerate(models_plot):
            ax = axes[r_idx, c_idx]
            if m_key != "mlp_matched":
                sub = curves[
                    (curves["phase"] == "A")
                    & (curves["model"] == m_key)
                    & (curves["fold"] == fold_val)
                    & (curves["feature"] == feat)
                    & (curves["cls"] == cls)
                ]
                for s in SEEDS:
                    row = sub[sub["seed"] == s].iloc[0]
                    ax.plot(row["z"], row["g"], "-o", ms=3, lw=1.4, color=colors[s], label=f"seed {s}")
            else:
                for s in SEEDS:
                    eid = _exp_id(ds, "psi", fold, s)
                    lm = A_interp.LoadedModel(eid, results=OUT_A, checkpoints=CKPT_A)
                    y_pd = A_interp.pd_curve(lm, X_ref, fi, z_mlp)[:, ci]
                    ax.plot(z_mlp, y_pd, "-o", ms=3, lw=1.4, color=colors[s], label=f"seed {s}")
            ax.set_title(f"{m_label}: {feat} -> {cls}", fontsize=10)
            ax.grid(alpha=0.25)
            if c_idx == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_seed_overlay_models.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out_dir / 'fig_seed_overlay_models.png'}", flush=True)


def main() -> None:
    t_start = time.time()
    runs_df, _ = stage1_train_and_summarize()
    stage2_rq2(runs_df)
    stage3_rq1()
    sa, sb = stage4_rq3()
    stage5_rq3_encfixed(sa, sb)
    stage6_analysis_and_plot()
    print(f"=== ALL DONE in {time.time() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
