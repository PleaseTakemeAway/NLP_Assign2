import numpy as np
import pytest

from phase_a.metrics import evaluate, tune_thresholds
from phase_a.models.baselines import build_model

PARAMS = {
    "linear": {"C": 1.0, "class_weight": None},
    "gam": {"learning_rate": 0.05, "min_samples_leaf": 2, "max_bins": 64},
    "mlp": {"layers": 1, "width": 16, "lr": 0.003, "weight_decay": 1e-4},
}


def _data(task, n=300, d=4, c=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, d)).astype(np.float32)
    if task == "multiclass":
        y = np.digitize(X[:, 0] + 0.5 * X[:, 1], [-0.5, 0.5]).astype(np.int64)
    else:
        y = np.column_stack([(X[:, j] > 0.3) for j in range(c)]).astype(np.float32)
    return X, y


@pytest.mark.parametrize("name", list(PARAMS))
@pytest.mark.parametrize("task", ["multiclass", "multilabel"])
def test_models_fit_predict_and_learn(name, task):
    X, y = _data(task)
    model = build_model(name, task, X.shape[1], 3, PARAMS[name], seed=0).fit(X[:200], y[:200], X[200:250], y[200:250])
    proba = model.predict_proba(X[250:])
    assert proba.shape == (50, 3) and np.all((proba >= 0) & (proba <= 1))
    if task == "multiclass":
        np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-5)
        score = evaluate(task, y[250:], proba, ["a", "b", "c"])["accuracy"]
    else:
        th = tune_thresholds(y[200:250], model.predict_proba(X[200:250]))
        score = evaluate(task, y[250:], proba, ["a", "b", "c"], th)["micro_f1"]
    assert score > 0.7, f"{name}/{task} did not learn an easy problem ({score:.2f})"
    assert model.n_params > 0


def test_mlp_is_seed_deterministic():
    X, y = _data("multiclass")
    p = [build_model("mlp", "multiclass", 4, 3, PARAMS["mlp"], seed=1).fit(X[:200], y[:200], X[200:], y[200:])
         .predict_proba(X[200:]) for _ in range(2)]
    np.testing.assert_allclose(p[0], p[1])


def test_tune_thresholds_prefers_half_on_ties():
    y = np.array([[1], [0]])
    assert tune_thresholds(y, np.array([[0.9], [0.1]]))[0] == 0.5


def test_evaluate_binary_multiclass_path():
    m = evaluate("multiclass", np.array([0, 1, 1, 0]), np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]]), ["n", "h"])
    # positive scores 0.8, 0.6 vs negative 0.1, 0.7: 3 of 4 pairs ranked correctly
    assert m["accuracy"] == 0.75 and m["auroc_macro"] == 0.75


@pytest.mark.parametrize("name", list(PARAMS))
@pytest.mark.parametrize("task", ["multiclass", "multilabel"])
def test_models_save(name, task, tmp_path):
    X, y = _data(task, n=120)
    build_model(name, task, X.shape[1], 3, PARAMS[name], seed=0).fit(X[:80], y[:80], X[80:], y[80:]).save(tmp_path)
    assert any(tmp_path.iterdir())
