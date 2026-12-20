"""Stage 1 training loop bookkeeping (no encoder download: a tiny stand-in model)."""

import math

import numpy as np
import pytest
import torch
from torch import nn

from phase_b import stage1


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.heads = nn.Linear(2, 2), nn.Linear(2, 2)

    def forward(self, batch):
        h = self.encoder(batch["x"])
        return self.heads(h), h


class TinyData:
    def __init__(self, n=8):
        g = torch.Generator().manual_seed(0)
        self.x, self.C = torch.randn(n, 2, generator=g), torch.rand(n, 2, generator=g) * 2 - 1

    def __len__(self):
        return len(self.x)

    def batches(self, batch_size, pad, shuffle, rng=None):
        for i in range(0, len(self), batch_size):
            yield {"x": self.x[i:i + batch_size]}, self.C[i:i + batch_size]


CFG = {"batch_size": 4, "max_epochs": 6, "patience": 2}
OPT = {"lr_encoder": 1e-3, "lr_heads": 1e-3, "weight_decay": 0.0, "warmup_ratio": 0.1, "grad_clip": 1.0}


def _scripted(monkeypatch, values):
    it = iter(values)
    snapshots = []

    def fake(model, *a, **k):
        snapshots.append(model.heads.weight.detach().clone())
        return next(it)
    monkeypatch.setattr(stage1, "_val_mse", fake)
    return snapshots


def test_best_epoch_is_the_epoch_whose_weights_are_restored(monkeypatch):
    # epoch 3 ties epoch 2 within the 1e-5 tolerance: weights stay at epoch 2, so must best_epoch
    snaps = _scripted(monkeypatch, [0.5, 0.4, 0.4 - 5e-6, 0.45])
    model, history, best_epoch = stage1.train(TinyModel(), TinyData(), TinyData(), CFG, OPT, 0, 0,
                                              torch.device("cpu"), log=lambda s: None)
    assert best_epoch == 2
    assert min(history, key=lambda r: r["val_mse"])["epoch"] == 3  # the old, wrong bookkeeping
    assert torch.equal(model.heads.weight, snaps[1])


def test_non_finite_validation_raises(monkeypatch):
    _scripted(monkeypatch, [math.nan] * 6)
    with pytest.raises(FloatingPointError):
        stage1.train(TinyModel(), TinyData(), TinyData(), CFG, OPT, 0, 0, torch.device("cpu"), log=lambda s: None)


def test_val_mse_uses_clipped_concepts():
    m = TinyModel()
    with torch.no_grad():
        m.heads.weight.fill_(0.0)
        m.heads.bias.fill_(5.0)  # raw ĉ = 5, far outside [-1, 1]
    d = TinyData()
    raw = stage1._val_mse(m, d, 4, 0, torch.device("cpu"), None)
    clipped = stage1._val_mse(m, d, 4, 0, torch.device("cpu"), None, clip=(-1.0, 1.0))
    assert clipped == pytest.approx(float(((1.0 - d.C.numpy()) ** 2).mean()), rel=1e-6)
    assert raw > clipped
