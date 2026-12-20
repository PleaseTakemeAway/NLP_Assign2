"""Linear, GAM (EBM), and MLP baselines with one shared interface.

    model = build_model(name, task, n_features, n_classes, params, seed)
    model.fit(X_train, y_train, X_val, y_val)
    proba = model.predict_proba(X)      # (n, C): softmax rows (multiclass) or per-label sigmoid (multilabel)
    model.n_params, model.save(dir)

Multilabel (UNFAIR-ToS): Linear and GAM train one binary model per label
(neither supports multilabel natively); the MLP has C sigmoid outputs.
"""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
import torch
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.linear_model import LogisticRegression
from torch import nn


class _PerLabel:
    """Fits one binary sklearn-style classifier per label for multilabel tasks."""

    def __init__(self, make):
        self.make = make
        self.models: list = []

    def fit(self, X, Y):
        self.models = [self.make().fit(X, Y[:, j]) for j in range(Y.shape[1])]
        return self

    def predict_proba(self, X):
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])


class SklearnModel:
    def __init__(self, task: str, make):
        self.task = task
        self.est = _PerLabel(make) if task == "multilabel" else make()

    def fit(self, X, y, X_val=None, y_val=None):
        self.est.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.est.predict_proba(X)

    def _estimators(self):
        return self.est.models if self.task == "multilabel" else [self.est]

    def save(self, out_dir: Path) -> None:
        # Multilabel: save the list of fitted per-label models (the factory lambda is not picklable).
        joblib.dump(self._estimators() if self.task == "multilabel" else self.est, out_dir / "model.joblib")


class LinearModel(SklearnModel):
    def __init__(self, task, params, seed):
        super().__init__(task, lambda: LogisticRegression(
            C=params["C"], class_weight=params["class_weight"], max_iter=5000, random_state=seed))

    @property
    def n_params(self) -> int:
        return int(sum(m.coef_.size + m.intercept_.size for m in self._estimators()))


class GAMModel(SklearnModel):
    """Explainable Boosting Machine restricted to main effects (purely additive GAM)."""

    def __init__(self, task, params, seed):
        super().__init__(task, lambda: ExplainableBoostingClassifier(
            interactions=0,  # library default is "3x" pairwise terms; the baseline must stay additive
            learning_rate=params["learning_rate"], min_samples_leaf=params["min_samples_leaf"],
            max_bins=params["max_bins"], random_state=seed, n_jobs=-2))

    @property
    def n_params(self) -> int:
        # Learned values: per-bin scores of every shape function + intercepts.
        return int(sum(sum(s.size for s in m.term_scores_) + np.size(m.intercept_) for m in self._estimators()))


class MLPModel:
    """Fully connected ReLU network trained with Adam and early stopping on validation loss."""

    MAX_EPOCHS = 500
    PATIENCE = 30
    BATCH_SIZE = 128

    def __init__(self, task, n_features, n_classes, params, seed):
        self.task, self.seed = task, seed
        self.params = params
        torch.manual_seed(seed)
        width, layers = params["width"], params["layers"]
        dims = [n_features] + [width] * layers
        blocks = []
        for a, b in zip(dims[:-1], dims[1:]):
            blocks += [nn.Linear(a, b), nn.ReLU()]
        self.net = nn.Sequential(*blocks, nn.Linear(dims[-1], n_classes))
        self.loss_fn = nn.BCEWithLogitsLoss() if task == "multilabel" else nn.CrossEntropyLoss()
        self.epochs_trained = 0

    def _target(self, y):
        return torch.tensor(y, dtype=torch.float32 if self.task == "multilabel" else torch.long)

    def fit(self, X, y, X_val, y_val):
        X, y = torch.tensor(X), self._target(y)  # copy: arrays read from parquet are read-only
        X_val, y_val = torch.tensor(X_val), self._target(y_val)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.params["lr"], weight_decay=self.params["weight_decay"])
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, wait = float("inf"), None, 0
        for epoch in range(self.MAX_EPOCHS):
            self.net.train()
            for idx in torch.randperm(len(X), generator=gen).split(self.BATCH_SIZE):
                opt.zero_grad()
                self.loss_fn(self.net(X[idx]), y[idx]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                val_loss = self.loss_fn(self.net(X_val), y_val).item()
            if val_loss < best - 1e-6:
                best, best_state, wait = val_loss, copy.deepcopy(self.net.state_dict()), 0
            else:
                wait += 1
                if wait >= self.PATIENCE:
                    break
        self.net.load_state_dict(best_state)
        self.epochs_trained = epoch + 1
        return self

    def predict_proba(self, X) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            logits = self.net(torch.tensor(X))
        out = torch.sigmoid(logits) if self.task == "multilabel" else torch.softmax(logits, dim=1)
        return out.numpy()

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def save(self, out_dir: Path) -> None:
        torch.save({"state_dict": self.net.state_dict(), "params": self.params}, out_dir / "model.pt")


def build_model(name: str, task: str, n_features: int, n_classes: int, params: dict, seed: int,
                kan_fixed: dict | None = None):
    if name == "linear":
        return LinearModel(task, params, seed)
    if name == "gam":
        return GAMModel(task, params, seed)
    if name == "mlp":
        return MLPModel(task, n_features, n_classes, params, seed)
    if name in ("kan1", "kandeep"):
        from phase_a.models.kan import KANModel

        return KANModel(task, n_features, n_classes, params, seed, kan_fixed)
    raise ValueError(f"unknown model: {name}")
