"""Contrastive alignment of molecular structure and drug-perturbed transcriptomes.

Implements the shared 128-dimensional representation described in
"Contrastive learning of drug representations" (Methods) and Figures 1a/2.

Design notes
------------
* ``StructureEncoder`` consumes a fixed-length molecular fingerprint plus a small
  set of continuous descriptors. Raw SMILES import (via RDKit) lives in
  :mod:`c2p.data.structure` so the training code depends only on tensors.
* ``TranscriptomeEncoder`` consumes a z-scored gene-expression vector (LINCS
  L1000 landmark genes in the paper) and compresses it to an embedding.
* ``ContrastiveDrugEncoder`` holds both, projects them into one space and wraps
  the symmetric InfoNCE/Multi-view-coding objective with the paper's
  convention that *each drug has several transcriptomic profiles*, i.e. many
  positives per drug (SupCon-style multi-positive mask).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import l2_normalize


def mlp_block(in_dim: int, out_dim: int, hidden: int | None = None, dropout: float = 0.1) -> nn.Sequential:
    hidden = hidden or max(out_dim * 2, 64)
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


class StructureEncoder(nn.Module):
    """Encode a molecular representation into a shared embedding."""

    def __init__(self, input_dim: int, embed_dim: int = 128, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = mlp_block(input_dim, embed_dim, hidden=hidden, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TranscriptomeEncoder(nn.Module):
    """Encode a drug-perturbed transcriptional profile.

    The paper's input is a high-dimensional L1000 vector (978 landmarks); a
    linear bottleneck followed by a two-layer head keeps the parameter count
    tractable at 52k profiles.
    """

    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 128,
        latent: int = 512,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent, latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class AlignmentOutput:
    z_struct: torch.Tensor
    z_tx: torch.Tensor
    loss: torch.Tensor | None = None


def info_nce_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    drug_ids_a: torch.Tensor,
    drug_ids_b: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric multi-positive InfoNCE over two modality views.

    ``drug_ids_a[i]`` and ``drug_ids_b[j]`` identify the drug behind each view;
    all pairs sharing a drug id are positives. This reproduces the paper's
    setup where one drug contributes one structure view and several RNA-seq
    views, while other drugs are negatives.
    """
    z_a = l2_normalize(z_a)
    z_b = l2_normalize(z_b)
    logits = z_a @ z_b.T / temperature
    pos = drug_ids_a[:, None].eq(drug_ids_b[None, :]).float()
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    # mean over positives, per row, then over rows
    pos_count = pos.sum(dim=1).clamp_min(1.0)
    loss_ab = -(pos * log_prob).sum(dim=1).div(pos_count).mean()

    logits_t = logits.T
    pos_t = pos.T
    log_prob_t = logits_t - torch.logsumexp(logits_t, dim=1, keepdim=True)
    pos_count_t = pos_t.sum(dim=1).clamp_min(1.0)
    loss_ba = -(pos_t * log_prob_t).sum(dim=1).div(pos_count_t).mean()
    return 0.5 * (loss_ab + loss_ba)


class ContrastiveDrugEncoder(nn.Module):
    """Joint encoder for structure and transcriptome views of drugs."""

    def __init__(
        self,
        structure_dim: int,
        transcriptome_dim: int,
        embed_dim: int = 128,
        structure_hidden: int = 512,
        tx_latent: int = 512,
        dropout: float = 0.1,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.structure_encoder = StructureEncoder(
            structure_dim, embed_dim, hidden=structure_hidden, dropout=dropout
        )
        self.transcriptome_encoder = TranscriptomeEncoder(
            transcriptome_dim, embed_dim, latent=tx_latent, dropout=dropout
        )
        self.temperature = temperature
        self.embed_dim = embed_dim

    def encode_structure(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        z = self.structure_encoder(x)
        return l2_normalize(z) if normalize else z

    def encode_transcriptome(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        z = self.transcriptome_encoder(x)
        return l2_normalize(z) if normalize else z

    def forward(
        self,
        structure: torch.Tensor,
        transcriptome: torch.Tensor,
        drug_ids_struct: torch.Tensor,
        drug_ids_tx: torch.Tensor,
    ) -> AlignmentOutput:
        z_s = self.encode_structure(structure)
        z_t = self.encode_transcriptome(transcriptome)
        loss = info_nce_loss(
            z_s, z_t, drug_ids_struct, drug_ids_tx, temperature=self.temperature
        )
        return AlignmentOutput(z_struct=z_s, z_tx=z_t, loss=loss)

    @torch.no_grad()
    def embed_drug(
        self,
        structure: torch.Tensor | None,
        transcriptomes: torch.Tensor | None,
    ) -> torch.Tensor:
        """Aggregated drug token: mean of available aligned embeddings.

        Matches Methods: "each drug token was obtained by encoding its molecular
        structure and available cellular perturbation profiles with the aligned
        encoders and aggregating the resulting embeddings."
        """
        parts = []
        if structure is not None:
            parts.append(self.encode_structure(_as_batch(structure)))
        if transcriptomes is not None and transcriptomes.numel() > 0:
            z = self.encode_transcriptome(_as_batch(transcriptomes))
            parts.append(z.mean(dim=0, keepdim=True))
        if not parts:
            raise ValueError("At least one of structure / transcriptomes is required")
        token = torch.cat(parts, dim=0).mean(dim=0, keepdim=True)
        return l2_normalize(token)


def _as_batch(x: torch.Tensor) -> torch.Tensor:
    return x if x.dim() > 1 else x.unsqueeze(0)


@torch.no_grad()
def encode_all(
    model: ContrastiveDrugEncoder,
    structure: torch.Tensor,
    transcriptomes: list[torch.Tensor] | None,
    batch_size: int = 1024,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Encode every drug's structure view and mean transcriptomic view."""
    model.eval()
    model.to(device)
    s_chunks = []
    for i in range(0, len(structure), batch_size):
        s_chunks.append(model.encode_structure(structure[i : i + batch_size].to(device)).cpu())
    z_s = torch.cat(s_chunks)

    if transcriptomes is None:
        return z_s, None
    t_chunks = []
    for i, tx in enumerate(transcriptomes):
        if tx is None or tx.numel() == 0:
            t_chunks.append(torch.zeros(model.embed_dim))
            continue
        z = model.encode_transcriptome(tx.to(device))
        t_chunks.append(l2_normalize(z.mean(dim=0)))
    return z_s, torch.stack(t_chunks)
