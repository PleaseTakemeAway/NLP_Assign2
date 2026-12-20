"""RQ3 control: seed stability with the Stage 1 encoder fixed (docs/PHASE_B.md §12.7, TODO 4).

In the main Phase B protocol seed s changes both the encoder and the classifier. Here the
encoder is fixed to seed 0 and only the classifier seed varies (0, 1, 2), with the tuned
hyperparameters of the main runs. Seed 0 is the existing Stage 2 run; seeds 1-2 are trained
on encoder-0 inputs. Attributions and seed-pair stability use the Phase A definitions on the
encoder-0 test ĉ. Linear is deterministic given its inputs and is omitted.

Comparison per (dataset, model, method):
  Phase A        classifier seed only, on ψ
  Phase B fixed  classifier seed only, on ĉ (this script)
  Phase B main   encoder + classifier seed (results/phase_b/rq3)

Outputs: results/phase_b/rq3_encfixed/{seed_detail.csv, comparison.csv}
         model checkpoints under checkpoints/phase_b/rq3_encfixed/ (git-ignored)
"""

from __future__ import annotations

import itertools
import time
import zlib

import numpy as np
import pandas as pd
import yaml

from common.data import ROOT
from phase_a.faithfulness import METHODS, EvalSet, attribute, reference_point, seed_pair_stability
from phase_a.interpret import LoadedModel
from phase_b import stage2

OUT = ROOT / "results" / "phase_b" / "rq3_encfixed"
CKPT = ROOT / "checkpoints" / "phase_b" / "rq3_encfixed"
MODELS = ("gam", "mlp", "kan1", "kandeep")
ENCODER, SEEDS = 0, (0, 1, 2)
KEYS = ["dataset", "model", "method"]


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def main_run(dataset: str, model: str, fold) -> str:
    fpart = "" if fold is None else f"-f{fold}"
    hits = sorted((stage2.RESULTS / "runs").glob(f"B-{stage2.ABBR[dataset]}-*-chat-fv0{fpart}-s{ENCODER}"))
    hits = [h for h in hits if yaml.safe_load((h / "config.yaml").read_text())["model"] == model]
    assert len(hits) == 1, (dataset, model, fold, hits)
    return hits[0].name


def train_fixed(dataset: str, model: str, fold, seed: int, params: dict) -> LoadedModel:
    eid = f"B-{stage2.ABBR[dataset]}-{model}-chat-fv0{'' if fold is None else f'-f{fold}'}-e{ENCODER}-s{seed}"
    run_dir, ckpt_dir = OUT / "runs" / eid, CKPT / eid
    if not (run_dir / "config.yaml").exists():
        res = stage2.run(dataset, model, params, fold, seed, encoder_seed=ENCODER)
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        res["estimator"].save(ckpt_dir)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(
            {"exp_id": eid, "dataset": dataset, "model": model, "params": params, "fold": fold, "seed": seed,
             "encoder_seed": ENCODER, "input": "chat", "train_input": "crossfit"}, sort_keys=False))
    return LoadedModel(eid, results=OUT, checkpoints=CKPT)


def eval_set(lm: LoadedModel) -> EvalSet:
    te = stage2.load_inputs(lm.dataset, "test", lm.fold, ENCODER)
    b = reference_point(lm.dataset, lm.fold)
    if lm.task == "multilabel":
        row, target = np.nonzero(te.y)
    else:
        row, target = np.arange(len(te.X)), lm.predict_proba(te.X).argmax(axis=1)
    return EvalSet(te.X[row], target.astype(np.int64), row, b)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in ("onestop", "hatexplain", "unfair_tos"):
        for fold in stage2.FOLDS[dataset]:
            for model in MODELS:
                t0 = time.time()
                base = main_run(dataset, model, fold)
                params = yaml.safe_load((stage2.RESULTS / "runs" / base / "config.yaml").read_text())["params"]
                models = {0: LoadedModel(base, results=stage2.RESULTS, checkpoints=stage2.CHECKPOINTS)}
                for s in SEEDS[1:]:
                    models[s] = train_fixed(dataset, model, fold, s, params)
                sets = {s: eval_set(lm) for s, lm in models.items()}
                for method in METHODS[model]:
                    E = {s: attribute(lm, method, sets[s].X, sets[s].target, sets[s].b) for s, lm in models.items()}
                    for sa, sb in itertools.combinations(SEEDS, 2):
                        rows.append({"dataset": dataset, "fold": fold, "model": model, "method": method,
                                     "seed_a": sa, "seed_b": sb,
                                     **seed_pair_stability(E[sa], sets[sa].target, E[sb], sets[sb].target,
                                                           _rng(dataset, fold, model, method, sa, sb))})
                print(f"[ok] {dataset} fold={fold} {model} ({time.time() - t0:.0f}s)", flush=True)
    detail = pd.DataFrame(rows)
    fmt = dict(index=False, lineterminator="\n", float_format="%.4f")
    detail.to_csv(OUT / "seed_detail.csv", **fmt)

    cols = ["global_spearman", "global_top5_jaccard", "local_spearman"]
    fixed = detail.groupby(KEYS, as_index=False)[cols].mean()
    main_b = pd.read_csv(ROOT / "results" / "phase_b" / "rq3" / "seed_detail.csv")
    main_b = main_b.groupby(KEYS, as_index=False)[cols].mean()
    a = pd.read_csv(ROOT / "results" / "phase_a" / "rq3" / "seed_detail.csv").query("seed_a <= 2 and seed_b <= 2")
    a = a.groupby(KEYS, as_index=False)[cols].mean()
    cmp = (a.rename(columns={c: f"{c}_A" for c in cols})
           .merge(fixed.rename(columns={c: f"{c}_B_fixed" for c in cols}), on=KEYS, how="right")
           .merge(main_b.rename(columns={c: f"{c}_B_main" for c in cols}), on=KEYS, how="left"))
    cmp.to_csv(OUT / "comparison.csv", **fmt)
    with pd.option_context("display.width", 220):
        print(cmp[KEYS + [f"global_spearman_{x}" for x in ("A", "B_fixed", "B_main")]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
