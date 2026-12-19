"""Target-indication clinical progression model (Figure 4).

Predicts whether a target-indication pair progresses from phase I to launch,
from the aligned target representation, a semantic representation of the
indication and, optionally, a textual representation of the available
genetic-support evidence.

The dataset has 13,022 target-indication pairs covering 1,436 genes and 670
MeSH indications. Two model variants are provided:

``TargetIndicationModel``
    target representation + indication embedding → progression probability.

``TargetIndicationGeneticModel``
    the same inputs plus a text embedding of the genetic-support annotation,
    which lets the model use the evidence rather than a single binary flag.
"""

from __future__ import annotations

import hashlib

import torch
import torch.nn as nn


class IndicationEncoder(nn.Module):
    """Semantic indication representation.

    Accepts either precomputed indication embeddings (e.g. from a biomedical
    text encoder over the MeSH term and its synonyms) or raw text, in which case
    a hashed character n-gram embedding is used as a deterministic stand-in.
    """

    def __init__(self, embed_dim: int = 128, input_dim: int | None = None, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.text_mode = input_dim is None
        if not self.text_mode:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, embed_dim)
            )
        else:
            self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.text_mode:
            return x
        return self.net(x)


def text_embedding(texts: list[str], dim: int = 256) -> torch.Tensor:
    """Deterministic hashed n-gram embedding of short texts.

    Used for the indication label and the genetic-support annotation when a
    pretrained biomedical text encoder is not supplied. It is a fixed feature
    map, not a trained language model.
    """
    out = torch.zeros(len(texts), dim)
    for i, text in enumerate(texts):
        tokens = str(text).lower().split()
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")
            out[i, h % dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = out[i].norm()
        if n > 0:
            out[i] /= n
    return out


class TargetIndicationModel(nn.Module):
    """Target representation + indication semantics → progression probability."""

    def __init__(
        self,
        target_dim: int = 128,
        indication_dim: int = 128,
        hidden: int = 256,
        dropout: float = 0.2,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.extra_dim = extra_dim
        in_dim = target_dim + indication_dim + extra_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        target: torch.Tensor,
        indication: torch.Tensor,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [target, indication]
        if self.extra_dim:
            if extra is None:
                extra = torch.zeros(len(target), self.extra_dim, device=target.device, dtype=target.dtype)
            parts.append(extra)
        return self.net(torch.cat(parts, dim=-1)).squeeze(-1)


class TargetIndicationGeneticModel(TargetIndicationModel):
    """Variant whose third input is the genetic-support text representation."""

    def __init__(
        self,
        target_dim: int = 128,
        indication_dim: int = 128,
        genetic_text_dim: int = 256,
        hidden: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__(target_dim, indication_dim, hidden, dropout, extra_dim=genetic_text_dim)
