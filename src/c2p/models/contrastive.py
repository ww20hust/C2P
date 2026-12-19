"""Contrastive alignment of compound and target perturbation views.

Implements the shared 128-dimensional space described in "Contrastive learning of
drug and target representations" (Methods) and Figures 1a/2.

Four views are encoded:

=====================  ==========================  ==================
view                   input                       encoder
=====================  ==========================  ==================
compound structure     2,048-bit ECFP4             ``StructureEncoder``
protein sequence       ESM-2 embedding (+ graph)   ``ProteinEncoder``
compound-perturbed     978 landmark genes (+ cell)  ``TranscriptomeEncoder``
gene-perturbed         978 landmark genes (+ cell)  ``TranscriptomeEncoder``
=====================  ==========================  ==================

Three contrastive objectives link them: known compound-target pairs, a
compound's structure to its own perturbation profile, and a gene's protein
sequence to its own gene-perturbed profile. No direct objective links the two
perturbation-profile views. The dataset has 8,523 compounds, 6,373 genes and
35,780 known compound-target pairs, with 28,829 compound-perturbed and 24,092
gene-perturbed profiles across five cell lines (A375, A549, HT29, MCF7, PC3).

A compound and a gene live in *separate* entity tables: a compound-perturbed
profile belongs to a compound, a gene-perturbed profile to a gene. A batch
therefore carries two kinds of positive: same-entity replicates (several
profiles per compound or gene) and, for the compound-target objective, known
interacting pairs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    """Encode a 2,048-bit ECFP4 fingerprint into the shared space."""

    def __init__(self, input_dim: int = 2048, embed_dim: int = 128, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = mlp_block(input_dim, embed_dim, hidden=hidden, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProteinEncoder(nn.Module):
    """Encode a protein-sequence representation (pretrained ESM-2 embedding).

    In the study, ESM-2 embeddings pass through a sequence-similarity graph
    neural network before projection. The graph step needs a protein-protein
    similarity graph, which is data-dependent, so it is factored behind an
    optional ``graph`` module: pass a callable ``graph(esm, index)`` to include
    it; without one this is the ESM-2 embedding followed by the shared MLP.
    """

    def __init__(
        self,
        input_dim: int = 1280,
        embed_dim: int = 128,
        hidden: int = 512,
        dropout: float = 0.1,
        graph: nn.Module | None = None,
    ):
        super().__init__()
        self.graph = graph
        self.net = mlp_block(input_dim, embed_dim, hidden=hidden, dropout=dropout)

    def forward(self, x: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
        if self.graph is not None:
            x = self.graph(x, index)
        return self.net(x)


class TranscriptomeEncoder(nn.Module):
    """Encode a perturbation profile: 978 landmark genes plus a cell-line indicator."""

    def __init__(
        self,
        input_dim: int = 978,
        embed_dim: int = 128,
        latent: int = 512,
        dropout: float = 0.2,
        n_cell_lines: int = 0,
        cell_dim: int = 16,
    ):
        super().__init__()
        self.cell_embedding = nn.Embedding(n_cell_lines, cell_dim) if n_cell_lines else None
        in_dim = input_dim + (cell_dim if self.cell_embedding is not None else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent, latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent, embed_dim),
        )

    def forward(self, x: torch.Tensor, cell_line: torch.Tensor | None = None) -> torch.Tensor:
        if self.cell_embedding is not None and cell_line is not None:
            x = torch.cat([x, self.cell_embedding(cell_line)], dim=-1)
        return self.net(x)


@dataclass
class FourViewOutput:
    z_structure: torch.Tensor
    z_protein: torch.Tensor
    z_compound_profile: torch.Tensor
    z_gene_profile: torch.Tensor
    loss: torch.Tensor | None = None
    loss_terms: dict[str, torch.Tensor] = field(default_factory=dict)


def info_nce_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    ids_a: torch.Tensor,
    ids_b: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric multi-positive InfoNCE between two views.

    ``ids_a[i]`` and ``ids_b[j]`` give the entity behind each row; every pair
    sharing an id is a positive. Several profiles of the same compound (or
    gene) are therefore all positives of one another, while other entities are
    negatives. Returns the mean of the two directions.
    """
    z_a = l2_normalize(z_a)
    z_b = l2_normalize(z_b)
    logits = z_a @ z_b.T / temperature
    pos = ids_a[:, None].eq(ids_b[None, :]).float()
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_count = pos.sum(dim=1).clamp_min(1.0)
    loss_ab = -(pos * log_prob).sum(dim=1).div(pos_count).mean()

    logits_t = logits.T
    pos_t = pos.T
    log_prob_t = logits_t - torch.logsumexp(logits_t, dim=1, keepdim=True)
    pos_count_t = pos_t.sum(dim=1).clamp_min(1.0)
    loss_ba = -(pos_t * log_prob_t).sum(dim=1).div(pos_count_t).mean()
    return 0.5 * (loss_ab + loss_ba)


class FourViewAlignmentModel(nn.Module):
    """Encoders for the four views and the three contrastive objectives."""

    def __init__(
        self,
        structure_dim: int = 2048,
        protein_dim: int = 1280,
        profile_dim: int = 978,
        n_compounds: int = 0,
        n_genes: int = 0,
        n_cell_lines: int = 0,
        embed_dim: int = 128,
        structure_hidden: int = 512,
        protein_hidden: int = 512,
        profile_latent: int = 512,
        dropout: float = 0.1,
        temperature: float = 0.07,
        weights: dict[str, float] | None = None,
        protein_graph: nn.Module | None = None,
    ):
        super().__init__()
        self.structure_encoder = StructureEncoder(structure_dim, embed_dim, structure_hidden, dropout)
        self.protein_encoder = ProteinEncoder(protein_dim, embed_dim, protein_hidden, dropout, protein_graph)
        # Distinct parameter sets for the two profile views: the compound- and
        # gene-perturbed encoders are trained separately.
        self.compound_profile_encoder = TranscriptomeEncoder(
            profile_dim, embed_dim, profile_latent, dropout, n_cell_lines
        )
        self.gene_profile_encoder = TranscriptomeEncoder(
            profile_dim, embed_dim, profile_latent, dropout, n_cell_lines
        )
        self.embed_dim = embed_dim
        self.temperature = temperature
        self.weights = {"compound_target": 1.0, "structure_profile": 1.0, "sequence_profile": 1.0}
        if weights:
            self.weights.update(weights)

    # -- per-view encodings ------------------------------------------------ #
    def encode_structure(self, x: torch.Tensor) -> torch.Tensor:
        return l2_normalize(self.structure_encoder(x))

    def encode_protein(self, x: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
        return l2_normalize(self.protein_encoder(x, index))

    def encode_compound_profile(self, x: torch.Tensor, cell_line: torch.Tensor | None = None) -> torch.Tensor:
        return l2_normalize(self.compound_profile_encoder(x, cell_line))

    def encode_gene_profile(self, x: torch.Tensor, cell_line: torch.Tensor | None = None) -> torch.Tensor:
        return l2_normalize(self.gene_profile_encoder(x, cell_line))

    # -- objectives -------------------------------------------------------- #
    def compound_target_loss(
        self,
        z_structure: torch.Tensor,
        z_protein: torch.Tensor,
        compound_ids: torch.Tensor,
        gene_ids: torch.Tensor,
        edges: torch.Tensor,
    ) -> torch.Tensor:
        """Contrastive objective over known compound-target pairs.

        ``edges`` is (n_edges, 2): row indices into the structure and protein
        batches. Known pairs are positives; the remaining structure-protein
        combinations in the batch are negatives. This is an ``info_nce``-style
        softmax over the protein side with the matched protein(s) as positives.
        """
        logits = z_structure @ z_protein.T / self.temperature
        pos = torch.zeros_like(logits, dtype=torch.bool)
        pos[edges[:, 0], edges[:, 1]] = True
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        per_compound = -(pos.float() * log_prob).sum(dim=1).div(pos.float().sum(dim=1).clamp_min(1.0))
        has_pos = pos.any(dim=1)
        return per_compound[has_pos].mean() if has_pos.any() else logits.sum() * 0.0

    def forward(
        self,
        structure: torch.Tensor,
        compound_profile: torch.Tensor,
        protein: torch.Tensor,
        gene_profile: torch.Tensor,
        compound_ids: torch.Tensor,
        gene_ids: torch.Tensor,
        compound_profile_compound: torch.Tensor,
        gene_profile_gene: torch.Tensor,
        edges: torch.Tensor,
        compound_profile_cell: torch.Tensor | None = None,
        gene_profile_cell: torch.Tensor | None = None,
        protein_index: torch.Tensor | None = None,
    ) -> FourViewOutput:
        """Compute the three objectives.

        ``compound_ids`` / ``gene_ids`` are the entities in the structure and
        protein batches; ``compound_profile_compound`` / ``gene_profile_gene``
        the compound or gene behind each perturbation profile; ``edges`` index
        known compound-target pairs into the two entity batches.
        """
        z_s = self.encode_structure(structure)
        z_p = self.encode_protein(protein, protein_index)
        z_cp = self.encode_compound_profile(compound_profile, compound_profile_cell)
        z_gp = self.encode_gene_profile(gene_profile, gene_profile_cell)

        l_ct = self.compound_target_loss(z_s, z_p, compound_ids, gene_ids, edges)
        l_sp = info_nce_loss(z_s, z_cp, compound_ids, compound_profile_compound, self.temperature)
        l_qp = info_nce_loss(z_p, z_gp, gene_ids, gene_profile_gene, self.temperature)
        total = (
            self.weights["compound_target"] * l_ct
            + self.weights["structure_profile"] * l_sp
            + self.weights["sequence_profile"] * l_qp
        )
        return FourViewOutput(
            z_structure=z_s, z_protein=z_p, z_compound_profile=z_cp, z_gene_profile=z_gp,
            loss=total,
            loss_terms={"compound_target": l_ct.detach(), "structure_profile": l_sp.detach(),
                        "sequence_profile": l_qp.detach()},
        )

    # -- aggregated tokens ------------------------------------------------- #
    @torch.no_grad()
    def embed_compound(self, structure: torch.Tensor, profiles: torch.Tensor | None = None) -> torch.Tensor:
        """Compound token: mean of the aligned structure and profile embeddings."""
        parts = [self.encode_structure(_as_batch(structure))]
        if profiles is not None and profiles.numel() > 0:
            parts.append(self.encode_compound_profile(_as_batch(profiles)).mean(dim=0, keepdim=True))
        return l2_normalize(torch.cat(parts, dim=0).mean(dim=0, keepdim=True))

    @torch.no_grad()
    def embed_target(self, sequence: torch.Tensor, profiles: torch.Tensor | None = None) -> torch.Tensor:
        """Target token: mean of the aligned protein-sequence and gene-profile embeddings."""
        parts = [self.encode_protein(_as_batch(sequence))]
        if profiles is not None and profiles.numel() > 0:
            parts.append(self.encode_gene_profile(_as_batch(profiles)).mean(dim=0, keepdim=True))
        return l2_normalize(torch.cat(parts, dim=0).mean(dim=0, keepdim=True))


def _as_batch(x: torch.Tensor) -> torch.Tensor:
    return x if x.dim() > 1 else x.unsqueeze(0)


@torch.no_grad()
def encode_all(
    model: nn.Module,
    inputs: torch.Tensor,
    encode_fn,
    profiles: list[torch.Tensor] | None = None,
    profile_encode_fn=None,
    batch_size: int = 1024,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Encode every entity's molecular view and mean perturbation-profile view.

    ``encode_fn`` is e.g. ``model.encode_structure`` or ``model.encode_protein``;
    ``profile_encode_fn`` the matching profile encoder
    (``model.encode_compound_profile`` or ``model.encode_gene_profile``).
    Returns per-entity L2-normalised embeddings; profile means are zero vectors
    for entities without profiles.
    """
    model.eval()
    model.to(device)
    chunks = []
    for i in range(0, len(inputs), batch_size):
        chunks.append(encode_fn(inputs[i : i + batch_size].to(device)).cpu())
    z_mol = torch.cat(chunks)

    if profiles is None:
        return z_mol, None
    if profile_encode_fn is None:
        raise ValueError("profile_encode_fn is required when profiles are given")
    t_chunks = []
    for tx in profiles:
        if tx is None or tx.numel() == 0:
            t_chunks.append(torch.zeros(model.embed_dim))
            continue
        t_chunks.append(l2_normalize(profile_encode_fn(tx.to(device)).mean(dim=0)))
    return z_mol, torch.stack(t_chunks)


@torch.no_grad()
def aggregate_token(molecular: torch.Tensor, profile: torch.Tensor | None) -> torch.Tensor:
    """Entity token = mean of the aligned molecular view and the mean profile view.

    ``molecular`` is (n, d); ``profile`` is (n, d) or None (entities without
    perturbation profiles fall back to the molecular view alone).
    """
    if profile is None:
        return l2_normalize(molecular)
    return l2_normalize(0.5 * (molecular + profile))
