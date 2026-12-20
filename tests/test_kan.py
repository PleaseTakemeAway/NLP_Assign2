import numpy as np
import pytest
import yaml

from common.data import ROOT
from phase_a.metrics import evaluate, tune_thresholds
from phase_a.models.baselines import build_model

FIXED = {**yaml.safe_load((ROOT / "configs/phase_a/models/kan.yaml").read_text())["fixed"],
         "max_steps": {"train": 300, "extension": 100, "finetune": 100}}


def _data(task, n=400, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, d)).astype(np.float32)
    X[: n // 2, 3] = -1.0  # zero-inflated column, like the lexicon features after quantile normalization
    if task == "multiclass":
        y = np.digitize(X[:, 0] * X[:, 1] + 0.5 * X[:, 2], [-0.25, 0.25]).astype(np.int64)
    else:
        y = np.column_stack([X[:, 0] > 0.2, X[:, 1] * X[:, 2] > 0, X[:, 2] < -0.3]).astype(np.float32)
    return X, y


@pytest.mark.parametrize("task", ["multiclass", "multilabel"])
@pytest.mark.parametrize("params", [
    {"hidden": None, "lamb": 0.001, "grid": "5->10"},
    {"hidden": 4, "lamb": 0.001, "grid": "5->10"},
])
def test_kan_full_pipeline_learns_and_saves(task, params, tmp_path):
    X, y = _data(task)
    m = build_model("kandeep" if params["hidden"] else "kan1", task, 4, 3, params, seed=0, kan_fixed=FIXED)
    m.fit(X[:250], y[:250], X[250:320], y[250:320])
    assert [s["stage"] for s in m.log["stages"]] == ["train_G5", "extend_G10", "finetune"]
    proba = m.predict_proba(X[320:])
    assert np.isfinite(proba).all() and proba.shape == (80, 3)
    if task == "multiclass":
        score = evaluate(task, y[320:], proba, list("abc"))["macro_f1"]
    else:
        th = tune_thresholds(y[250:320], m.predict_proba(X[250:320]))
        score = evaluate(task, y[320:], proba, list("abc"), th)["micro_f1"]
    assert score > 0.6, f"KAN did not learn ({score:.2f})"
    assert np.isfinite(m.predict_proba_pre_prune(X[320:])).all()
    m.save(tmp_path)
    assert (tmp_path / "kan_state").exists()


def test_kan_is_seed_deterministic():
    X, y = _data("multiclass")
    p = [build_model("kan1", "multiclass", 4, 3, {"hidden": None, "lamb": 0.001, "grid": "5"}, seed=3, kan_fixed=FIXED)
         .fit(X[:250], y[:250], X[250:320], y[250:320]).predict_proba(X[320:]) for _ in range(2)]
    np.testing.assert_allclose(p[0], p[1], rtol=1e-5)


def test_kan_refuses_cuda():
    with pytest.raises(ValueError):
        build_model("kan1", "multiclass", 4, 3, {"hidden": None, "lamb": 0.0, "grid": "5"}, 0, {**FIXED, "device": "cuda"})


def test_stronger_sparsity_prunes_more_edges():
    # lamb=0.01 underfits this toy problem (that trade-off is left to validation tuning),
    # but it must leave fewer active edges after pruning than lamb=0.001.
    X, y = _data("multiclass")
    edges = {}
    for lamb in (0.001, 0.01):
        m = build_model("kandeep", "multiclass", 4, 3, {"hidden": 4, "lamb": lamb, "grid": "5"}, 0, kan_fixed=FIXED)
        m.fit(X[:250], y[:250], X[250:320], y[250:320])
        assert np.isfinite(m.predict_proba(X[320:])).all()
        edges[lamb] = m.log["active_edges_pruned_candidate"]
    assert edges[0.01] < edges[0.001]


def test_pruning_reverted_when_it_hurts_validation():
    X, y = _data("multiclass")
    strict = {**FIXED, "prune": {**FIXED["prune"], "max_val_loss_increase": -1.0}}  # never accept
    m = build_model("kan1", "multiclass", 4, 3, {"hidden": None, "lamb": 0.01, "grid": "5"}, 0, kan_fixed=strict)
    m.fit(X[:250], y[:250], X[250:320], y[250:320])
    assert m.log["pruning_accepted"] is False
    np.testing.assert_allclose(m.predict_proba(X[320:]), m.predict_proba_pre_prune(X[320:]))
