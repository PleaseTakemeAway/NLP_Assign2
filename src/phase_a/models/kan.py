"""KAN classifier for Phase A (pykan 0.2.8), on the same interface as the baselines.

Training (proposal §4.1, Liu et al. 2025):
  1. train at G=5 with cross-entropy + lamb * (L1 + entropy) sparsity regularization
  2. optional grid extension G=5 -> 10 (refine) and further training
  3. prune weak nodes/edges (pykan default thresholds)
  4. fine-tune without regularization
  5. keep the pruned model only if its validation loss is at most `max_val_loss_increase`
     (relative) worse than before pruning; otherwise revert to the unpruned model.
     Reason: pykan scores an edge by mean |phi(x)| over samples, so edges of sparse but
     decisive features (e.g. rare UNFAIR-ToS keywords) look "weak" and get pruned
     (measured: 232 -> 22 edges, val micro-F1 0.594 -> 0.509).
Each stage uses full-batch Adam with early stopping on validation loss (checked every
`eval_every` steps; the best state is restored), mirroring the MLP baseline.

Compatibility constraints (docs/ENVIRONMENT.md §5.1a): update_grid=False and CPU only.

Optional optimisation overrides (scripts/run_kandeep_optim.py; absent in the main protocol):
  params["lr"]          learning rate instead of fixed["lr"]
  params["batch_size"]  mini-batch Adam instead of full batch. Validation loss is then checked
                        once per epoch, with the caps and patience of fixed["minibatch"]
                        (the MLP baseline's schedule: batch 128, patience 30 epochs).
"""

from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from kan import KAN
from torch import nn

REG_METRIC = "edge_forward_spline_n"  # pykan default


def _multilabel_nll(logits, y):
    """Per-sample negative log-likelihood for independent labels: BCE summed over labels.

    nn.BCEWithLogitsLoss() averages over labels too, which shrinks the data term by 1/C
    (UNFAIR-ToS: ~0.04 vs ~0.9 for 3-class CE) and lets lamb * reg dominate (measured:
    lamb=1e-3 reg was ~30% of the BCE mean, val micro-F1 0.47 vs 0.59). Summing over
    labels puts it on the same per-sample scale as multiclass cross-entropy, so one lamb
    grid means a comparable regularization strength on every dataset.
    """
    return nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none").sum(dim=1).mean()


class KANModel:
    def __init__(self, task: str, n_features: int, n_classes: int, params: dict, seed: int, fixed: dict):
        self.task, self.params, self.fixed, self.seed = task, params, fixed, seed
        if fixed["device"] != "cpu":
            raise ValueError("KAN must run on CPU: pykan refine() returns NaN with CUDA least squares")
        hidden = params["hidden"]
        self.width = [n_features, n_classes] if hidden is None else [n_features, hidden, n_classes]
        self.grids = [int(g) for g in str(params["grid"]).split("->")]
        self.lr = params.get("lr", fixed["lr"])
        self.batch_size = params.get("batch_size")  # None = full batch (main protocol)
        self.loss_fn = _multilabel_nll if task == "multilabel" else nn.CrossEntropyLoss()
        self._tmp = Path(tempfile.mkdtemp(prefix="pykan_"))  # pykan logs on refine()/prune()
        torch.manual_seed(seed)
        self.model = KAN(width=self.width, grid=self.grids[0], k=fixed["k"], seed=seed, device="cpu",
                         ckpt_path=str(self._tmp), auto_save=False)
        self.pre_prune: KAN | None = None
        self.log: dict = {"stages": []}

    # --- training --------------------------------------------------------------------
    def _target(self, y):
        return torch.tensor(y, dtype=torch.float32 if self.task == "multilabel" else torch.long)

    def _train_stage(self, name: str, X, y, X_val, y_val, kind: str, lamb: float) -> None:
        """One training stage (`kind`: train | extension | finetune) with early stopping."""
        m = self.model
        m.save_act = lamb > 0  # activations are only needed for the sparsity regularizer
        m.symbolic_enabled = False  # symbolic branch is unused in Phase A
        opt = torch.optim.Adam(m.get_params(), lr=self.lr)
        if self.batch_size is None:
            per_eval, patience = self.fixed["eval_every"], self.fixed["patience_evals"]
            max_steps = self.fixed["max_steps"][kind]
            batches = lambda: [slice(None)]  # noqa: E731
        else:
            mb = self.fixed["minibatch"]
            per_eval = -(-len(X) // self.batch_size)  # one epoch
            patience, max_steps = mb["patience_epochs"], mb["max_epochs"][kind] * per_eval
            gen = torch.Generator().manual_seed(self.seed)
            batches = lambda: torch.randperm(len(X), generator=gen).split(self.batch_size)  # noqa: E731
        best, best_state, waits, step, stop = float("inf"), None, 0, 0, False
        while step < max_steps and not stop:
            for idx in batches():
                step += 1
                loss = self.loss_fn(m(X[idx]), y[idx])
                if lamb > 0:
                    loss = loss + lamb * m.get_reg(REG_METRIC, self.fixed["lamb_l1"], self.fixed["lamb_entropy"], 0.0, 0.0)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step % per_eval == 0 or step == max_steps:
                    with torch.no_grad():
                        val = self.loss_fn(m(X_val), y_val).item()
                    if not np.isfinite(val):
                        raise FloatingPointError(f"KAN stage '{name}' produced non-finite validation loss")
                    if val < best - 1e-6:
                        best, best_state, waits = val, copy.deepcopy(m.state_dict()), 0
                    else:
                        waits += 1
                        if waits >= patience:
                            stop = True
                            break
                if step == max_steps:
                    break
        m.load_state_dict(best_state)
        self.log["stages"].append({"stage": name, "steps": step, "best_val_loss": round(best, 5)})

    def _cache(self, X) -> None:
        # refine()/prune() read activations from the last forward pass on training data
        self.model.save_act = True
        with torch.no_grad():
            self.model(X)

    def fit(self, X, y, X_val, y_val):
        X, X_val = torch.tensor(X), torch.tensor(X_val)
        y, y_val = self._target(y), self._target(y_val)
        lamb = self.params["lamb"]

        self._train_stage(f"train_G{self.grids[0]}", X, y, X_val, y_val, "train", lamb)
        for g in self.grids[1:]:
            self._cache(X)
            self.model = self.model.refine(g)
            self.model.auto_save = False
            self._train_stage(f"extend_G{g}", X, y, X_val, y_val, "extension", lamb)

        self.pre_prune = copy.deepcopy(self.model)
        loss_before = self.log["stages"][-1]["best_val_loss"]
        edges_before = self.active_edges()
        prune_cfg = {k: v for k, v in self.fixed["prune"].items() if k in ("node_th", "edge_th")}
        self._cache(X)
        try:
            self.model = self.model.prune(**prune_cfg)
            pruned_ok = True
        except RuntimeError:  # pykan cannot rebuild a network whose hidden layer was pruned away
            pruned_ok = False
        if pruned_ok:
            self.model.auto_save = False
            edges_pruned = self.active_edges()
            width_pruned = [w[0] if isinstance(w, list) else w for w in self.model.width]
            self._train_stage("finetune", X, y, X_val, y_val, "finetune", 0.0)
            loss_after = self.log["stages"][-1]["best_val_loss"]
            accepted = loss_after <= loss_before * (1 + self.fixed["prune"]["max_val_loss_increase"])
        else:
            edges_pruned, width_pruned, loss_after, accepted = 0, None, None, False
        if not accepted:
            self.model = self.pre_prune
        self.log.update({"active_edges_before_prune": edges_before, "active_edges_pruned_candidate": edges_pruned,
                         "width_pruned_candidate": width_pruned, "pruning_accepted": bool(accepted),
                         "val_loss_before_prune": loss_before, "val_loss_after_prune_finetune": loss_after,
                         "active_edges_final": self.active_edges()})
        shutil.rmtree(self._tmp, ignore_errors=True)
        return self

    # --- inference / bookkeeping -----------------------------------------------------
    def _proba(self, model: KAN, X) -> np.ndarray:
        model.save_act = False
        with torch.no_grad():
            logits = model(torch.tensor(X))
        out = torch.sigmoid(logits) if self.task == "multilabel" else torch.softmax(logits, dim=1)
        return out.numpy()

    def predict_proba(self, X) -> np.ndarray:
        return self._proba(self.model, X)

    def predict_proba_pre_prune(self, X) -> np.ndarray:
        return self._proba(self.pre_prune, X)

    def active_edges(self) -> int:
        return int(sum(layer.mask.sum().item() for layer in self.model.act_fun))

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def save(self, out_dir: Path) -> None:
        self.model.saveckpt(str(out_dir / "kan"))
        (out_dir / "kan_train_log.txt").write_text(repr(self.log) + "\n")
