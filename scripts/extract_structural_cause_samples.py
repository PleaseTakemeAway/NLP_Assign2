"""Reproduce the 11 verified GAM vs KAN qualitative samples for the 5 structural root causes.

Reads existing Phase A runs, checkpoints, and results/mlp_matched_main/ outputs (read-only),
refits the Phase A seed-0 GAM estimators identically from their saved config.yaml, and writes
a UTF-8 CSV comparing each sentence's GAM vs KAN evidence and judgments.

Usage:
    uv run python scripts/extract_structural_cause_samples.py
    uv run python scripts/extract_structural_cause_samples.py --out report_data/generated/structural_cause_samples.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common import data as C
from common.data import ROOT
from phase_a import experiment as AE
from phase_a import faithfulness as F
from phase_a import interpret as AI
from phase_a.features.normalize import QuantileNormalizer
from phase_a.features.table import load_table, normalizer_path


def gam_attr_single(est, task: str, X_row: np.ndarray, target_cls: int, b: np.ndarray) -> np.ndarray:
    """Exact native attribution for GAMModel on one row: term(x_i) - term(b_i)."""
    if task == "multilabel":
        m = est.est.models[target_cls]
        return m.eval_terms(X_row[None, :])[0] - m.eval_terms(b[None, :])[0]
    t_x = est.est.eval_terms(X_row[None, :])[0]
    t_b = est.est.eval_terms(b[None, :])[0]
    t_x = t_x - t_x.mean(axis=1, keepdims=True)
    t_b = t_b - t_b.mean(axis=1, keepdims=True)
    return t_x[:, target_cls] - t_b[:, target_cls]


def top_k_str(vec: np.ndarray, names: list[str], raw_row: pd.Series, k: int = 4) -> str:
    order = np.argsort(-np.abs(vec))[:k]
    parts = []
    for i in order:
        if abs(vec[i]) < 1e-4:
            continue
        parts.append(f"{names[i]}({raw_row[names[i]]:.2f})={vec[i]:+.2f}")
    return "; ".join(parts)


def opening_sentences(text: str, n: int = 3) -> str:
    norm_t = " ".join(text.split())
    out = []
    start = 0
    for _ in range(n):
        pos = norm_t.find(". ", start)
        if pos == -1:
            out.append(norm_t[start:])
            break
        out.append(norm_t[start : pos + 1])
        start = pos + 2
    return " ".join(out)


def extract_all() -> list[dict]:
    rows: list[dict] = []

    # 1. UNFAIR-ToS (Causes 1 and 4)
    cfg_ut_g = yaml.safe_load((ROOT / "results/phase_a/runs/A-ut-gam-fv0-s0/config.yaml").read_text())
    res_ut_g = AE.run("unfair_tos", "gam", cfg_ut_g["params"], None, 0)
    gam_ut = res_ut_g["estimator"]
    thr_ut_g = res_ut_g["thresholds"]
    te_ut = load_table("unfair_tos", "test", None)
    b_ut = F.reference_point("unfair_tos", None)
    norm_ut = QuantileNormalizer.load(normalizer_path("unfair_tos", None))
    raw_ut = norm_ut.inverse_transform(pd.DataFrame(te_ut.X, columns=te_ut.feature_names))
    ut_txt = pd.read_csv(ROOT / "results/analysis_why/ut_test_texts.csv").set_index("sample_id")["text"]
    ut_att = pd.read_parquet(ROOT / "results/analysis_why/6_ut_phaseA_attributions.parquet")
    ut_pr = pd.read_parquet(ROOT / "results/analysis_why/2_ut_phaseA_predictions.parquet")
    lm_ut_k1 = AI.LoadedModel("A-ut-kan1-fv0-s0")
    ut_idx = {sid: i for i, sid in enumerate(te_ut.sample_id)}

    p_mlp_ut = {
        s: pd.read_parquet(
            ROOT / f"checkpoints/mlp_matched_main/phase_a/A-ut-mlp_matched-fv0-s{s}/predictions_test.parquet"
        ).set_index("sample_id")
        for s in (0, 1, 2)
    }
    thr_mlp_ut = {
        s: json.loads((ROOT / f"results/mlp_matched_main/phase_a/runs/A-ut-mlp_matched-fv0-s{s}/metrics.json").read_text())["thresholds"]
        for s in (0, 1, 2)
    }
    thr_kd_ut = {
        s: json.loads((ROOT / f"results/phase_a/runs/A-ut-kan2-fv0-s{s}/metrics.json").read_text())["thresholds"]
        for s in (0, 1, 2)
    }
    kd_s = {s: ut_pr[(ut_pr.model == "kandeep") & (ut_pr.seed == s)].set_index("sample_id") for s in (0, 1, 2)}
    k1_s = {s: ut_pr[(ut_pr.model == "kan1") & (ut_pr.seed == s)].set_index("sample_id") for s in (0, 1, 2)}
    gam_s = {s: ut_pr[(ut_pr.model == "gam") & (ut_pr.seed == s)].set_index("sample_id") for s in (0, 1, 2)}

    def gold_labels_ut(sid: str) -> str:
        r = kd_s[0].loc[sid]
        gl = [c for c in te_ut.class_names if int(r[f"gold__{c}"]) == 1]
        return ";".join(gl) if gl else "none"

    for role, sid, lab in [
        ("primary", "test-00544", "content_removal"),
        ("secondary", "test-00863", "content_removal"),
    ]:
        idx = ut_idx[sid]
        ci = te_ut.class_names.index(lab)
        p_g = float(gam_ut.predict_proba(te_ut.X[idx : idx + 1])[0, ci])
        e_g = gam_attr_single(gam_ut, "multilabel", te_ut.X[idx], ci, b_ut)
        kd_ps = [float(kd_s[s].loc[sid, f"p__{lab}"]) for s in (0, 1, 2)]
        kd_preds = [int(kd_s[s].loc[sid, f"pred__{lab}"]) for s in (0, 1, 2)]
        k1_p = float(k1_s[0].loc[sid, f"p__{lab}"])
        k1_pred = int(k1_s[0].loc[sid, f"pred__{lab}"])
        mlp_p = float(p_mlp_ut[0].loc[sid, f"p__{lab}"])
        mlp_pred = int(mlp_p >= thr_mlp_ut[0][lab])
        sub_a = ut_att[(ut_att.model == "kandeep") & (ut_att.seed == 0) & (ut_att.sample_id == sid) & (ut_att.label == lab)].iloc[0]
        kd_vec = np.array([float(sub_a[f"e__{n}"]) for n in te_ut.feature_names])
        rows.append({
            "cause_id": "cause1_bottleneck_interference",
            "role": role,
            "dataset": "unfair_tos",
            "phase_setting": "Phase A (psi), seed 0",
            "sample_id": sid,
            "target_label": lab,
            "gold_labels": gold_labels_ut(sid),
            "gam_judgment": f"pred={int(p_g >= thr_ut_g[ci])}, p={p_g:.3f} (thr={thr_ut_g[ci]:.2f})",
            "gam_evidence": top_k_str(e_g, te_ut.feature_names, raw_ut.iloc[idx]),
            "kan_judgment": (
                f"KAN-deep s0 pred={kd_preds[0]} p={kd_ps[0]:.3f} (thr={thr_kd_ut[0][lab]:.2f}) | "
                f"s1 pred={kd_preds[1]} p={kd_ps[1]:.3f} | s2 pred={kd_preds[2]} p={kd_ps[2]:.3f} | "
                f"KAN-1 pred={k1_pred} p={k1_p:.3f} | MLP(matched) pred={mlp_pred} p={mlp_p:.3f}"
            ),
            "kan_evidence": "KAN-deep s0: " + top_k_str(kd_vec, te_ut.feature_names, raw_ut.iloc[idx]),
            "text": ut_txt.loc[sid],
        })

    # 2. OneStopEnglish fold 0 (Cause 2)
    cfg_ose_g = yaml.safe_load((ROOT / "results/phase_a/runs/A-ose-gam-fv0-f0-s0/config.yaml").read_text())
    res_ose_g = AE.run("onestop", "gam", cfg_ose_g["params"], 0, 0)
    gam_ose = res_ose_g["estimator"]
    te_ose = load_table("onestop", "test", 0)
    tr_ose = load_table("onestop", "train", 0)
    b_ose = F.reference_point("onestop", 0)
    norm_ose = QuantileNormalizer.load(normalizer_path("onestop", 0))
    raw_ose = norm_ose.inverse_transform(pd.DataFrame(te_ose.X, columns=te_ose.feature_names))
    med_msl = float(
        norm_ose.inverse_transform(
            pd.DataFrame(np.median(tr_ose.X, axis=0, keepdims=True), columns=tr_ose.feature_names)
        )["mean_sentence_length"].iloc[0]
    )
    txt_ose = C.load_texts("onestop").set_index("sample_id")["text"]
    lm_ose_k1 = AI.LoadedModel("A-ose-kan1-fv0-f0-s0")
    p_ose_g = gam_ose.predict_proba(te_ose.X)
    p_ose_k1 = lm_ose_k1.predict_proba(te_ose.X)
    fi_msl = tr_ose.feature_names.index("mean_sentence_length")
    ci_adv = te_ose.class_names.index("adv")
    ose_idx = {sid: i for i, sid in enumerate(te_ose.sample_id)}

    for role, sid, n_sent in [
        ("primary", "Superbugs__int", 3),
        ("secondary", "WNL Japan__ele", 4),
        ("secondary", "WNL Japan__int", 4),
    ]:
        i = ose_idx[sid]
        gold = te_ose.class_names[te_ose.y[i]]
        z = float(te_ose.X[i, fi_msl])
        rv = float(raw_ose.iloc[i]["mean_sentence_length"])
        eg = gam_attr_single(gam_ose, "multiclass", te_ose.X[i], ci_adv, b_ose)
        ek = F.attribute(lm_ose_k1, "native", te_ose.X[i : i + 1], np.array([ci_adv]), b_ose)[0]
        k1_term = float(lm_ose_k1.native_terms(fi_msl, te_ose.X[i : i + 1, fi_msl], len(tr_ose.feature_names))[0, ci_adv])
        k1_med = float(lm_ose_k1.native_terms(fi_msl, np.array([b_ose[fi_msl]], dtype=np.float32), len(tr_ose.feature_names))[0, ci_adv])
        g_diff = float(eg[fi_msl])
        rows.append({
            "cause_id": "cause2_bspline_nonmonotonic",
            "role": role,
            "dataset": "onestop",
            "phase_setting": "Phase A (psi), fold 0, seed 0",
            "sample_id": sid,
            "target_label": f"adv (mean_sentence_length={rv:.2f} vs median {med_msl:.2f}, z={z:+.2f})",
            "gold_labels": gold,
            "gam_judgment": f"pred={te_ose.class_names[p_ose_g[i].argmax()]}, p=[ele {p_ose_g[i,0]:.2f}, int {p_ose_g[i,1]:.2f}, adv {p_ose_g[i,2]:.2f}]",
            "gam_evidence": f"adv top: {top_k_str(eg, te_ose.feature_names, raw_ose.iloc[i])} | msl_attr={g_diff:+.3f}",
            "kan_judgment": f"KAN-1 pred={te_ose.class_names[p_ose_k1[i].argmax()]}, p=[ele {p_ose_k1[i,0]:.2f}, int {p_ose_k1[i,1]:.2f}, adv {p_ose_k1[i,2]:.2f}]",
            "kan_evidence": f"adv top: {top_k_str(ek, te_ose.feature_names, raw_ose.iloc[i])} | msl_term={k1_term:+.3f} vs median {k1_med:+.3f} (diff={k1_term-k1_med:+.3f})",
            "text": opening_sentences(txt_ose.loc[sid], n_sent),
        })

    # 3. HateXplain (Causes 3 and 5)
    cfg_hx_g = yaml.safe_load((ROOT / "results/phase_a/runs/A-hx-gam-fv0-s0/config.yaml").read_text())
    res_hx_g = AE.run("hatexplain", "gam", cfg_hx_g["params"], None, 0)
    gam_hx = res_hx_g["estimator"]
    te_hx = load_table("hatexplain", "test", None)
    b_hx = F.reference_point("hatexplain", None)
    norm_hx = QuantileNormalizer.load(normalizer_path("hatexplain", None))
    raw_hx = norm_hx.inverse_transform(pd.DataFrame(te_hx.X, columns=te_hx.feature_names))
    txt_hx = C.load_texts("hatexplain").set_index("sample_id")["text"]
    lm_hx_k1 = AI.LoadedModel("A-hx-kan1-fv0-s0")
    lm_hx_mlp = AI.LoadedModel(
        "A-hx-mlp_matched-fv0-s0",
        results=ROOT / "results/mlp_matched_main/phase_a",
        checkpoints=ROOT / "checkpoints/mlp_matched_main/phase_a",
    )
    p_hx_g = gam_hx.predict_proba(te_hx.X)
    p_hx_k1 = lm_hx_k1.predict_proba(te_hx.X)
    p_hx_mlp = lm_hx_mlp.predict_proba(te_hx.X)
    hx_idx = {sid: i for i, sid in enumerate(te_hx.sample_id)}

    for role, sid, eval_cls_name, pruned_note in [
        ("primary", "15972271_gab", "hatespeech", "first_plural_ratio=0.000(pruned), third_plural_ratio=0.000(pruned)"),
        ("secondary", "1237544154978111488_twitter", "normal", "identity_disability=0.000(pruned all 3 seeds)"),
    ]:
        i = hx_idx[sid]
        gold = te_hx.class_names[te_hx.y[i]]
        ci = te_hx.class_names.index(eval_cls_name)
        eg = gam_attr_single(gam_hx, "multiclass", te_hx.X[i], ci, b_hx)
        ek = F.attribute(lm_hx_k1, "native", te_hx.X[i : i + 1], np.array([ci]), b_hx)[0]
        rows.append({
            "cause_id": "cause3_pruning_longtail",
            "role": role,
            "dataset": "hatexplain",
            "phase_setting": "Phase A (psi), seed 0",
            "sample_id": sid,
            "target_label": eval_cls_name,
            "gold_labels": gold,
            "gam_judgment": f"pred={te_hx.class_names[p_hx_g[i].argmax()]}, p=[normal {p_hx_g[i,0]:.3f}, offensive {p_hx_g[i,1]:.3f}, hatespeech {p_hx_g[i,2]:.3f}]",
            "gam_evidence": top_k_str(eg, te_hx.feature_names, raw_hx.iloc[i]),
            "kan_judgment": (
                f"KAN-1 pred={te_hx.class_names[p_hx_k1[i].argmax()]}, p=[normal {p_hx_k1[i,0]:.3f}, offensive {p_hx_k1[i,1]:.3f}, hatespeech {p_hx_k1[i,2]:.3f}] | "
                f"MLP(matched) pred={te_hx.class_names[p_hx_mlp[i].argmax()]} p_hs={p_hx_mlp[i,2]:.3f}"
            ),
            "kan_evidence": f"{top_k_str(ek, te_hx.feature_names, raw_hx.iloc[i])} | {pruned_note}",
            "text": txt_hx.loc[sid],
        })

    # 4. UNFAIR-ToS seed instability (Cause 4)
    for role, sid, lab in [
        ("primary", "test-01064", "unilateral_termination"),
        ("secondary", "test-00785", "contract_by_using"),
    ]:
        idx = ut_idx[sid]
        ci = te_ut.class_names.index(lab)
        eg = gam_attr_single(gam_ut, "multilabel", te_ut.X[idx], ci, b_ut)
        gam_ps = [float(gam_s[s].loc[sid, f"p__{lab}"]) for s in (0, 1, 2)]
        gam_preds = [int(gam_s[s].loc[sid, f"pred__{lab}"]) for s in (0, 1, 2)]
        kd_ps = [float(kd_s[s].loc[sid, f"p__{lab}"]) for s in (0, 1, 2)]
        kd_preds = [int(kd_s[s].loc[sid, f"pred__{lab}"]) for s in (0, 1, 2)]
        k1_ps = [float(k1_s[s].loc[sid, f"p__{lab}"]) for s in (0, 1, 2)]
        mlp_ps = [float(p_mlp_ut[s].loc[sid, f"p__{lab}"]) for s in (0, 1, 2)]
        fp_seed = kd_preds.index(1)
        sub_a = ut_att[(ut_att.model == "kandeep") & (ut_att.seed == fp_seed) & (ut_att.sample_id == sid) & (ut_att.label == lab)].iloc[0]
        kd_vec = np.array([float(sub_a[f"e__{n}"]) for n in te_ut.feature_names])
        rows.append({
            "cause_id": "cause4_spline_instability",
            "role": role,
            "dataset": "unfair_tos",
            "phase_setting": "Phase A (psi), seeds 0-2",
            "sample_id": sid,
            "target_label": lab,
            "gold_labels": gold_labels_ut(sid),
            "gam_judgment": f"pred={gam_preds}, p={[round(x, 3) for x in gam_ps]} (thr s0={thr_ut_g[ci]:.2f})",
            "gam_evidence": "s0: " + top_k_str(eg, te_ut.feature_names, raw_ut.iloc[idx]),
            "kan_judgment": (
                f"KAN-deep pred={kd_preds}, p={[round(x, 3) for x in kd_ps]} (spread={max(kd_ps)-min(kd_ps):.3f}) | "
                f"KAN-1 p={[round(x, 3) for x in k1_ps]} | MLP(matched) p={[round(x, 3) for x in mlp_ps]}"
            ),
            "kan_evidence": f"KAN-deep s{fp_seed}: " + top_k_str(kd_vec, te_ut.feature_names, raw_ut.iloc[idx]),
            "text": ut_txt.loc[sid],
        })

    # 5. HateXplain eq3 vs native (Cause 5)
    es_hx = F.eval_set(lm_hx_k1)
    E_nat = F.attribute(lm_hx_k1, "native", es_hx.X, es_hx.target, es_hx.b)
    E_eq3 = F.attribute(lm_hx_k1, "eq3", es_hx.X, es_hx.target, es_hx.b)
    for role, sid in [("primary", "1231804803614830592_twitter"), ("secondary", "12095199_gab")]:
        i = hx_idx[sid]
        t_cls = int(es_hx.target[i])
        gold = te_hx.class_names[te_hx.y[i]]
        pred = te_hx.class_names[t_cls]
        eg = gam_attr_single(gam_hx, "multiclass", te_hx.X[i], t_cls, b_hx)
        i_eq = int(np.argmax(np.abs(E_eq3[i])))
        i_na = int(np.argmax(np.abs(E_nat[i])))
        f_eq, f_na = te_hx.feature_names[i_eq], te_hx.feature_names[i_na]
        p0 = float(p_hx_k1[i, t_cls])
        x1 = es_hx.X[i : i + 1].copy()
        x1[0, i_eq] = es_hx.b[i_eq]
        x2 = es_hx.X[i : i + 1].copy()
        x2[0, i_na] = es_hx.b[i_na]
        p_eq = float(lm_hx_k1.predict_proba(x1)[0, t_cls])
        p_na = float(lm_hx_k1.predict_proba(x2)[0, t_cls])
        rows.append({
            "cause_id": "cause5_eq3_no_baseline",
            "role": role,
            "dataset": "hatexplain",
            "phase_setting": "Phase A (psi), seed 0",
            "sample_id": sid,
            "target_label": pred,
            "gold_labels": gold,
            "gam_judgment": f"pred={te_hx.class_names[p_hx_g[i].argmax()]}, p=[normal {p_hx_g[i,0]:.3f}, offensive {p_hx_g[i,1]:.3f}, hatespeech {p_hx_g[i,2]:.3f}]",
            "gam_evidence": top_k_str(eg, te_hx.feature_names, raw_hx.iloc[i]),
            "kan_judgment": f"KAN-1 pred={pred}, p={p0:.3f}",
            "kan_evidence": (
                f"eq3 #1={f_eq}(raw={raw_hx.iloc[i][f_eq]:.2f}, eq3={E_eq3[i,i_eq]:.3f}, native={E_nat[i,i_eq]:+.3f}, drop={p0-p_eq:+.3f}) | "
                f"native #1={f_na}(raw={raw_hx.iloc[i][f_na]:.2f}, eq3={E_eq3[i,i_na]:.3f}, native={E_nat[i,i_na]:+.3f}, drop={p0-p_na:+.3f}: {p0:.3f}->{p_na:.3f})"
            ),
            "text": txt_hx.loc[sid],
        })

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "report_data/generated/structural_cause_samples.csv")
    args = ap.parse_args()
    rows = extract_all()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
