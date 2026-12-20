"""Phase B Stage 1 runner: fine-tune encoder + concept heads on Phase A features (no labels).

Layout (mirrors docs/PHASE_A.md §10):
  results/phase_b/stage1/runs/<exp_id>/{config.yaml, metrics.json, meta.json, concept_metrics.csv}  (git)
  checkpoints/phase_b/stage1/<exp_id>/concepts.parquet   ĉ and c for every split (+ HateCheck)   (git-ignored)
  checkpoints/phase_b/stage1/<exp_id>/h.npz              frozen-encoder text representations h  (git-ignored)
  checkpoints/phase_b/stage1/<exp_id>/heads.pt           concept-head weights                    (git-ignored)

Stage 2 and the no-concept Reference only need ĉ and h from the frozen encoder, so the
~500 MB encoder weights are not saved by default (pass save_encoder=True to keep them).
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import math
import platform
import random
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from common.data import ROOT
from phase_a.features.table import VERSION
from phase_b.concepts import ConceptData, concept_metrics, head_partition, load_concepts, summarize
from phase_b.encoder import ConceptModel, chunk_ids, collate

CONFIG = ROOT / "configs" / "phase_b" / "stage1.yaml"
RESULTS = ROOT / "results" / "phase_b" / "stage1"
CHECKPOINTS = ROOT / "checkpoints" / "phase_b" / "stage1"
ABBR = {"onestop": "ose", "hatexplain": "hx", "unfair_tos": "ut"}
FOLDS = {"onestop": list(range(5)), "hatexplain": [None], "unfair_tos": [None]}


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def exp_id(dataset: str, fold: int | None, seed: int) -> str:
    fold_part = f"-f{fold}" if fold is not None else ""
    return f"B-{ABBR[dataset]}-stage1-f{VERSION}{fold_part}-s{seed}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Tokenized:
    """Pre-tokenized, pre-chunked texts of one split."""

    def __init__(self, data: ConceptData, tokenizer, chunk_tokens: int):
        ids = tokenizer(data.texts, add_special_tokens=False)["input_ids"]
        self.chunks = [chunk_ids(t, chunk_tokens, tokenizer.bos_token_id, tokenizer.eos_token_id) for t in ids]
        self.C = torch.from_numpy(np.array(data.C, dtype=np.float32))
        self.data = data

    def __len__(self) -> int:
        return len(self.chunks)

    def batches(self, batch_size: int, pad: int, shuffle: bool, rng: np.random.Generator | None = None):
        order = rng.permutation(len(self)) if shuffle else np.arange(len(self))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            yield collate([self.chunks[j] for j in idx], pad), self.C[idx]


def _to(batch: dict, device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def predict(model: ConceptModel, data: Tokenized, batch_size: int, pad: int, device, dtype) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw ĉ, h) for every text in order."""
    model.eval()
    cs, hs = [], []
    for batch, _ in data.batches(batch_size, pad, shuffle=False):
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            c, h = model(_to(batch, device))
        cs.append(c.float().cpu())
        hs.append(h.float().cpu())
    return torch.cat(cs).numpy(), torch.cat(hs).numpy()


def _val_mse(model, data: Tokenized, batch_size: int, pad: int, device, dtype,
             clip: tuple[float, float] | None = None) -> float:
    """Validation concept MSE, on the clipped ĉ that is actually saved and used downstream."""
    c, _ = predict(model, data, batch_size, pad, device, dtype)
    if clip is not None:
        c = np.clip(c, *clip)
    return float(((c - data.C.numpy()) ** 2).mean())


def train(model: ConceptModel, tr: Tokenized, va: Tokenized, ds_cfg: dict, optim_cfg: dict, pad: int,
          seed: int, device, log=print, clip: tuple[float, float] | None = None,
          ) -> tuple[ConceptModel, list[dict], int]:
    """AdamW + linear warmup/decay; keep the epoch with the lowest validation concept MSE.

    Returns (model with the kept weights, history, epoch of the kept weights). The kept epoch is
    the first one that improved on the previous best by more than 1e-5, which can differ from the
    argmin of history["val_mse"] when later epochs tie within that tolerance.
    """
    dtype = torch.bfloat16 if optim_cfg.get("precision") == "bf16" and device.type == "cuda" else None
    bs, max_epochs, patience = ds_cfg["batch_size"], ds_cfg["max_epochs"], ds_cfg["patience"]
    params = [
        {"params": model.encoder.parameters(), "lr": optim_cfg["lr_encoder"]},
        {"params": model.heads.parameters(), "lr": optim_cfg["lr_heads"]},
    ]
    opt = torch.optim.AdamW(params, weight_decay=optim_cfg["weight_decay"])
    steps_per_epoch = math.ceil(len(tr) / bs)
    total = steps_per_epoch * max_epochs
    warmup = max(1, int(optim_cfg["warmup_ratio"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed)

    best, best_state, best_epoch, bad, history = math.inf, None, 0, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for batch, target in tr.batches(bs, pad, shuffle=True, rng=rng):
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                c, _ = model(_to(batch, device))
            loss = loss_fn(c.float(), target.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), optim_cfg["grad_clip"])
            opt.step()
            sched.step()
            run_loss += loss.item() * len(target)
            n += len(target)
        val = _val_mse(model, va, bs * 2, pad, device, dtype, clip)
        if not math.isfinite(val):
            raise FloatingPointError(f"non-finite validation concept MSE at epoch {epoch} (training diverged)")
        history.append({"epoch": epoch, "train_mse": run_loss / n, "val_mse": val,
                        "seconds": round(time.time() - t0, 1)})
        log(f"    epoch {epoch:2d} train_mse={run_loss / n:.4f} val_mse={val:.4f} ({time.time() - t0:.0f}s)")
        if val < best - 1e-5:
            best, best_epoch, bad = val, epoch, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:
        raise RuntimeError("no epoch produced a finite validation MSE; nothing to restore")
    model.load_state_dict(best_state)
    return model, history, best_epoch


def _provenance(cfg: dict) -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    # Hash of the code that produced the run, so runs stay traceable even from an uncommitted tree.
    files = sorted(p for d in ("src/common", "src/phase_a", "src/phase_b", "configs") for p in (ROOT / d).rglob("*")
                   if p.is_file() and p.suffix in (".py", ".yaml") and "__pycache__" not in p.parts)
    digest = hashlib.sha256()
    for p in files:
        digest.update(str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes())
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", "src", "scripts", "configs")),
        "code_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "packages": {p: md.version(p) for p in ("torch", "transformers", "numpy")},
        "encoder": f"{cfg['encoder']['name']}@{cfg['encoder']['revision']}",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def run_and_save(dataset: str, fold: int | None, seed: int, save_encoder: bool = False, log=print) -> dict:
    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # silences the expected "lm_head UNEXPECTED" load report

    cfg = load_config()
    enc_cfg, ds_cfg = cfg["encoder"], cfg["datasets"][dataset]
    eid = exp_id(dataset, fold, seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    tok = AutoTokenizer.from_pretrained(enc_cfg["name"], revision=enc_cfg["revision"])
    encoder = AutoModel.from_pretrained(enc_cfg["name"], revision=enc_cfg["revision"], add_pooling_layer=False)
    partition = head_partition(dataset, cfg["concept_groups"])
    model = ConceptModel(encoder, partition).to(device)

    splits = {s: load_concepts(dataset, s, fold) for s in ("train", "val", "test")}
    if dataset == "hatexplain":  # behavioural test set: concepts use the HateXplain-train normalizer
        splits["hatecheck"] = load_concepts("hatecheck", "test")
    tokd = {s: Tokenized(d, tok, enc_cfg["chunk_tokens"]) for s, d in splits.items()}
    names = splits["train"].concept_names

    t0 = time.time()
    model, history, best_epoch = train(model, tokd["train"], tokd["val"], ds_cfg, cfg["optim"],
                                       tok.pad_token_id, seed, device, log, clip=tuple(cfg["output_clip"]))
    fit_seconds = time.time() - t0

    dtype = torch.bfloat16 if cfg["optim"].get("precision") == "bf16" and device.type == "cuda" else None
    lo, hi = cfg["output_clip"]
    frames, h_parts, per_concept, metrics = [], {}, [], {}
    for s, d in tokd.items():
        c_raw, h = predict(model, d, ds_cfg["batch_size"] * 2, tok.pad_token_id, device, dtype)
        c_hat = np.clip(c_raw, lo, hi)
        pc = concept_metrics(d.data.C, c_hat, names).assign(split=s)
        per_concept.append(pc)
        metrics[s] = {**summarize(pc), "mse": float(((c_hat - d.data.C) ** 2).mean()),
                      "frac_clipped": float((c_raw != c_hat).mean())}
        frame = pd.DataFrame({"sample_id": d.data.sample_id, "split": s})
        frame[[f"c__{n}" for n in names]] = d.data.C
        frame[[f"chat__{n}" for n in names]] = c_hat
        frames.append(frame)
        h_parts[s] = (d.data.sample_id, h.astype(np.float32))
    metrics["train_test_r2_gap"] = metrics["train"]["r2_mean"] - metrics["test"]["r2_mean"]
    metrics["history"] = history
    metrics["best_epoch"] = best_epoch  # epoch of the restored weights
    metrics["fit_seconds"] = round(fit_seconds, 1)

    run_dir, ckpt_dir = RESULTS / "runs" / eid, CHECKPOINTS / eid
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config = {"exp_id": eid, "dataset": dataset, "fold": fold, "seed": seed,
              "split": f"split_f{fold}" if fold is not None else "split",
              "feature_spec": f"configs/phase_a/features/{dataset}_{VERSION}.yaml",
              "stage1_config": str(CONFIG.relative_to(ROOT)),
              "heads": {k: [names[i] for i in idx] for k, idx in partition.items()},
              "encoder": enc_cfg, "optim": cfg["optim"], "train": ds_cfg, "output_clip": cfg["output_clip"]}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "meta.json").write_text(json.dumps({"exp_id": eid, **_provenance(cfg),
                                                   "artifact_uri": str(ckpt_dir.relative_to(ROOT))}, indent=2) + "\n")
    pd.concat(per_concept).to_csv(run_dir / "concept_metrics.csv", index=False, lineterminator="\n",
                                  float_format="%.4f")

    pd.concat(frames, ignore_index=True).to_parquet(ckpt_dir / "concepts.parquet", index=False)
    np.savez(ckpt_dir / "h.npz", **{f"{s}__ids": ids for s, (ids, _) in h_parts.items()},
             **{f"{s}__h": h for s, (_, h) in h_parts.items()})
    torch.save(model.heads.state_dict(), ckpt_dir / "heads.pt")
    if save_encoder:
        model.encoder.save_pretrained(ckpt_dir / "encoder")
    return {"exp_id": eid, **{s: metrics[s] for s in tokd}, "best_epoch": metrics["best_epoch"],
            "fit_seconds": metrics["fit_seconds"]}


def collect_runs() -> pd.DataFrame:
    """One row per Stage 1 run (results/phase_b/stage1/summary/stage1_runs.csv)."""
    rows = []
    for run_dir in sorted((RESULTS / "runs").glob("B-*")):
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        m = json.loads((run_dir / "metrics.json").read_text())
        meta = json.loads((run_dir / "meta.json").read_text())
        row = {"exp_id": cfg["exp_id"], "dataset": cfg["dataset"], "fold": cfg["fold"], "seed": cfg["seed"],
               "best_epoch": m["best_epoch"], "fit_seconds": m["fit_seconds"],
               "train_test_r2_gap": m["train_test_r2_gap"],
               "git_commit": meta["git_commit"][:7], "git_dirty": meta["git_dirty"]}
        for s in ("train", "train_crossfit", "val", "test", "hatecheck"):
            for k, v in m.get(s, {}).items():
                row[f"{s}_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def concept_table() -> pd.DataFrame:
    """Per-concept test metrics averaged over runs (seeds, and folds for OneStopEnglish)."""
    parts = []
    for run_dir in sorted((RESULTS / "runs").glob("B-*")):
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        pc = pd.read_csv(run_dir / "concept_metrics.csv").assign(dataset=cfg["dataset"])
        parts.append(pc)
    df = pd.concat(parts)
    return (df.groupby(["dataset", "split", "concept"], sort=False)
              .agg(r2_mean=("r2", "mean"), r2_std=("r2", "std"), spearman_mean=("spearman", "mean"),
                   mae_mean=("mae", "mean"), frac_at_min=("frac_at_min", "mean"), n_runs=("r2", "size"))
              .reset_index())
