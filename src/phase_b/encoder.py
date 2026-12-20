"""Concept model: pretrained encoder + one linear concept head per feature group.

Texts longer than one encoder window (OneStopEnglish articles, up to ~1,900 tokens) are
split into consecutive chunks. The text representation h is the mean over every non-pad
token of every chunk, so a one-chunk text gets ordinary attention-masked mean pooling and
a long text is not truncated (document-level concepts such as text_length need all of it).
"""

from __future__ import annotations

import torch
from torch import nn


def chunk_ids(token_ids: list[int], chunk_tokens: int, bos: int, eos: int) -> list[list[int]]:
    """Split one text's token ids (no special tokens) into <s> ... </s> windows."""
    if not token_ids:
        return [[bos, eos]]
    return [[bos, *token_ids[i:i + chunk_tokens], eos] for i in range(0, len(token_ids), chunk_tokens)]


def collate(chunked: list[list[list[int]]], pad: int) -> dict[str, torch.Tensor]:
    """Batch of texts (each a list of chunks) -> flat padded chunks + chunk-to-text index."""
    flat = [c for chunks in chunked for c in chunks]
    doc_index = torch.tensor([i for i, chunks in enumerate(chunked) for _ in chunks])
    width = max(len(c) for c in flat)
    ids = torch.full((len(flat), width), pad, dtype=torch.long)
    mask = torch.zeros((len(flat), width), dtype=torch.long)
    for r, c in enumerate(flat):
        ids[r, :len(c)] = torch.tensor(c)
        mask[r, :len(c)] = 1
    return {"input_ids": ids, "attention_mask": mask, "doc_index": doc_index, "n_docs": len(chunked)}


def pool(hidden: torch.Tensor, mask: torch.Tensor, doc_index: torch.Tensor, n_docs: int) -> torch.Tensor:
    """Token-weighted mean over all chunks of each text: (chunks, L, m) -> (n_docs, m)."""
    m = mask.unsqueeze(-1).to(hidden.dtype)
    chunk_sum = (hidden * m).sum(1)                       # (chunks, m)
    chunk_cnt = m.sum(1)                                  # (chunks, 1)
    doc_sum = hidden.new_zeros(n_docs, hidden.shape[-1]).index_add_(0, doc_index, chunk_sum)
    doc_cnt = hidden.new_zeros(n_docs, 1).index_add_(0, doc_index, chunk_cnt)
    return doc_sum / doc_cnt


class ConceptModel(nn.Module):
    """h = pool(Enc(t)); ĉ[idx_k] = W_k h + b_k for each head k, reassembled in spec order."""

    def __init__(self, encoder: nn.Module, partition: dict[str, list[int]]):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.head_names = list(partition)
        self.heads = nn.ModuleDict({k: nn.Linear(hidden, len(idx)) for k, idx in partition.items()})
        self.d = sum(len(idx) for idx in partition.values())
        for k, idx in partition.items():
            self.register_buffer(f"idx_{k}", torch.tensor(idx, dtype=torch.long), persistent=False)

    def embed(self, batch: dict) -> torch.Tensor:
        out = self.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        # Pool in float32: under bf16 autocast, summing ~2,000 token vectors loses precision.
        return pool(out.last_hidden_state.float(), batch["attention_mask"], batch["doc_index"], batch["n_docs"])

    def concepts(self, h: torch.Tensor) -> torch.Tensor:
        c = h.new_zeros(h.shape[0], self.d)
        for k in self.head_names:
            c[:, getattr(self, f"idx_{k}")] = self.heads[k](h).to(c.dtype)
        return c

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(batch)
        return self.concepts(h), h
