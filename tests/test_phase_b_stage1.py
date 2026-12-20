import numpy as np
import pytest
import torch
from transformers import RobertaConfig, RobertaModel

from phase_b.concepts import concept_metrics, head_partition, spec_groups
from phase_b.encoder import ConceptModel, chunk_ids, collate, pool
from phase_b.stage1 import load_config


def _tiny_encoder():
    cfg = RobertaConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=40, pad_token_id=1)
    torch.manual_seed(0)
    return RobertaModel(cfg, add_pooling_layer=False).eval()


def test_chunking_covers_every_token_once():
    ids = list(range(10, 33))  # 23 tokens
    chunks = chunk_ids(ids, chunk_tokens=10, bos=0, eos=2)
    assert [len(c) for c in chunks] == [12, 12, 5]
    assert all(c[0] == 0 and c[-1] == 2 for c in chunks)
    assert [t for c in chunks for t in c[1:-1]] == ids
    assert chunk_ids([], 10, 0, 2) == [[0, 2]]


def test_pool_is_token_weighted_mean_over_chunks():
    hidden = torch.randn(3, 4, 5)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]])
    doc_index = torch.tensor([0, 0, 1])  # doc 0 = chunks 0,1 ; doc 1 = chunk 2
    h = pool(hidden, mask, doc_index, n_docs=2)
    doc0 = torch.cat([hidden[0, :4], hidden[1, :2]]).mean(0)
    doc1 = hidden[2, :3].mean(0)
    torch.testing.assert_close(h, torch.stack([doc0, doc1]))


def test_concept_model_reassembles_spec_order():
    partition = {"a": [0, 3], "b": [1, 2, 4]}
    model = ConceptModel(_tiny_encoder(), partition)
    h = torch.randn(2, 16)
    c = model.concepts(h)
    torch.testing.assert_close(c[:, [0, 3]], model.heads["a"](h))
    torch.testing.assert_close(c[:, [1, 2, 4]], model.heads["b"](h))


def test_padding_and_chunking_do_not_change_h():
    model = _tiny_encoder()
    cm = ConceptModel(model, {"a": [0]})
    one = collate([[[0, 5, 6, 7, 2]]], pad=1)
    padded = collate([[[0, 5, 6, 7, 2]], [[0, 5, 6, 7, 8, 9, 10, 2]]], pad=1)
    with torch.no_grad():
        torch.testing.assert_close(cm.embed(one)[0], cm.embed(padded)[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dataset,n_heads", [("onestop", 2), ("hatexplain", 3), ("unfair_tos", 3)])
def test_head_partition_covers_all_concepts(dataset, n_heads):
    parts = head_partition(dataset, load_config()["concept_groups"])
    assert len(parts) == n_heads
    assert sorted(i for idx in parts.values() for i in idx) == list(range(len(spec_groups(dataset))))


def test_concept_metrics():
    rng = np.random.default_rng(0)
    C = rng.uniform(-1, 1, (200, 3))
    C[:, 2] = -1.0  # constant concept
    pc = concept_metrics(C, C.copy(), ["x", "y", "z"])
    assert pc.loc[0, "r2"] == pytest.approx(1.0) and pc.loc[0, "spearman"] == pytest.approx(1.0)
    assert np.isnan(pc.loc[2, "r2"])
    mean_pred = np.tile(C.mean(0), (200, 1))
    assert concept_metrics(C, mean_pred, ["x", "y", "z"]).loc[0, "r2"] == pytest.approx(0.0, abs=1e-9)
