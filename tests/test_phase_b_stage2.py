"""Stage 2 input loading: ĉ / h are aligned with the Phase A tables (needs Stage 1 outputs)."""

import numpy as np
import pandas as pd
import pytest

from phase_a.features.table import load_table
from phase_b import stage1
from phase_b.stage2 import exp_id, load_inputs

CASES = [("onestop", 0), ("hatexplain", None), ("unfair_tos", None)]


def _need(dataset, fold):
    ckpt = stage1.CHECKPOINTS / stage1.exp_id(dataset, fold, 0)
    if not (ckpt / "concepts_crossfit.parquet").exists():
        pytest.skip("Stage 1 cross-fitting outputs not present")
    return ckpt


@pytest.mark.parametrize("dataset,fold", CASES)
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_chat_inputs_align_with_phase_a_tables(dataset, fold, split):
    ckpt = _need(dataset, fold)
    a = load_table(dataset, split, fold)
    b = load_inputs(dataset, split, fold, 0)
    assert (a.sample_id == b.sample_id).all() and a.feature_names == b.feature_names
    assert np.array_equal(a.y, b.y) and b.X.shape == a.X.shape
    assert b.X.min() >= -1 and b.X.max() <= 1
    # spot-check one row against the raw Stage 1 file
    src = (pd.read_parquet(ckpt / "concepts_crossfit.parquet") if split == "train"
           else pd.read_parquet(ckpt / "concepts.parquet").query("split == @split"))
    row = src.set_index("sample_id").loc[b.sample_id[5], [f"chat__{n}" for n in b.feature_names]]
    assert np.allclose(row.to_numpy(dtype=np.float32), b.X[5])


def test_train_input_main_differs_from_crossfit():
    _need("onestop", 0)
    cf, main = load_inputs("onestop", "train", 0, 0), load_inputs("onestop", "train", 0, 0, train_input="main")
    assert (cf.sample_id == main.sample_id).all() and not np.allclose(cf.X, main.X)


def test_h_and_hatecheck_inputs():
    _need("hatexplain", None)
    h = load_inputs("hatexplain", "train", None, 0, inp="h")
    assert h.X.shape == (len(h.sample_id), 768)
    assert h.X.min() >= -1 and h.X.max() <= 1  # normalized like every other input (fixed KAN grid)
    # train h comes from the main encoder, never from the cross-fitted inner encoders
    assert np.array_equal(h.X, load_inputs("hatexplain", "train", None, 0, inp="h", train_input="main").X)
    hc = load_inputs("hatexplain", "hatecheck", None, 0)
    assert (hc.sample_id == load_table("hatecheck", "test").sample_id).all()


def test_exp_id():
    assert exp_id("onestop", "kandeep", {"hidden": 4}, "chat", "crossfit", 2, 1) == "B-ose-kan2-chat-fv0-f2-s1"
    assert exp_id("hatexplain", "mlp", {"layers": 2}, "chat", "main", None, 0) == "B-hx-mlp2-chat_insample-fv0-s0"
    # train_input only affects ĉ; h / hpca runs share one id
    assert exp_id("hatexplain", "gam", {}, "h", "main", None, 0) == exp_id("hatexplain", "gam", {}, "h", "crossfit", None, 0)


def test_hpca_inputs_match_concept_dimension():
    _need("onestop", 0)
    tr, te = load_inputs("onestop", "train", 0, 0, inp="hpca"), load_inputs("onestop", "test", 0, 0, inp="hpca")
    d = len(load_table("onestop", "train", 0).feature_names)
    assert tr.X.shape[1] == te.X.shape[1] == d and tr.feature_names[0] == "pc1"
    assert tr.X.min() >= -1 and tr.X.max() <= 1 and te.X.min() >= -1 and te.X.max() <= 1
    assert (te.sample_id == load_table("onestop", "test", 0).sample_id).all()
