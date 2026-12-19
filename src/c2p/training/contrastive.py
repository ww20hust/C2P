"""Training loop for the four-view contrastive alignment (Figures 1a, 2).

Batches are entity-grouped: a batch samples compounds (each contributing its
structure row and up to a few of its perturbation profiles) and genes (each
contributing its protein-sequence embedding and up to a few gene-perturbed
profiles), together with the known compound-target edges among them. The three
objectives in :class:`~c2p.models.contrastive.FourViewAlignmentModel` are then
computed on that batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from ..models.contrastive import FourViewAlignmentModel
from ..utils import ensure_dir, get_device, save_json, set_seed


@dataclass
class AlignmentConfig:
    epochs: int = 30
    batch_compounds: int = 128
    batch_genes: int = 128
    max_profiles_per_entity: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    temperature: float = 0.07
    embed_dim: int = 128
    structure_hidden: int = 512
    protein_hidden: int = 512
    profile_latent: int = 512
    dropout: float = 0.1
    w_compound_target: float = 1.0
    w_structure_profile: float = 1.0
    w_sequence_profile: float = 1.0
    device: str | None = None
    seed: int = 0
    log_every: int = 20


@dataclass
class PerturbationTable:
    """Everything the four-view aligner needs, in row-indexed numpy arrays.

    ``compound_profiles[i]`` is the (n_profiles_i, G) stack of compound-perturbed
    profiles for compound ``i`` (empty array if none); ``gene_profiles[g]`` is
    the same for gene-perturbed profiles of gene ``g``. ``edges`` is (n_edges, 2)
    of known (compound index, gene index) pairs.
    """

    compound_structure: np.ndarray
    compound_profiles: list[np.ndarray]
    protein: np.ndarray
    gene_profiles: list[np.ndarray]
    edges: np.ndarray
    n_cell_lines: int = 0
    compound_profile_cell: list[np.ndarray] | None = None
    gene_profile_cell: list[np.ndarray] | None = None


def _sample_profiles(profiles, cell, max_n, generator):
    if profiles is None or len(profiles) == 0:
        return None, None
    pick = torch.randint(0, len(profiles), (min(max_n, len(profiles)),), generator=generator)
    out = profiles[pick]
    cells = None if cell is None else cell[pick]
    return out, cells


def align_perturbation_representation(
    table: PerturbationTable,
    cfg: AlignmentConfig | None = None,
    out_dir: str | Path | None = None,
    progress: Callable[[dict], None] | None = None,
) -> tuple[FourViewAlignmentModel, dict]:
    """Jointly train the four encoders under the three contrastive objectives."""
    cfg = cfg or AlignmentConfig()
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    structure = torch.as_tensor(table.compound_structure, dtype=torch.float32)
    protein = torch.as_tensor(table.protein, dtype=torch.float32)
    compound_profiles = [torch.as_tensor(p, dtype=torch.float32) for p in table.compound_profiles]
    gene_profiles = [torch.as_tensor(p, dtype=torch.float32) for p in table.gene_profiles]
    cp_cell = None if table.compound_profile_cell is None else [
        torch.as_tensor(c, dtype=torch.long) for c in table.compound_profile_cell
    ]
    gp_cell = None if table.gene_profile_cell is None else [
        torch.as_tensor(c, dtype=torch.long) for c in table.gene_profile_cell
    ]
    edges = np.asarray(table.edges, dtype=np.int64).reshape(-1, 2)
    edge_set = set(map(tuple, edges.tolist()))
    edges_by_compound: dict[int, list[int]] = {}
    for c, g in edges.tolist():
        edges_by_compound.setdefault(c, []).append(g)

    n_c, n_g = len(structure), len(protein)
    profile_dim = next((int(p.shape[-1]) for p in compound_profiles if p.numel() > 0), None) or next(
        (int(p.shape[-1]) for p in gene_profiles if p.numel() > 0), 978
    )
    model = FourViewAlignmentModel(
        structure_dim=structure.shape[1],
        protein_dim=protein.shape[1],
        profile_dim=profile_dim,
        n_cell_lines=table.n_cell_lines,
        embed_dim=cfg.embed_dim,
        structure_hidden=cfg.structure_hidden,
        protein_hidden=cfg.protein_hidden,
        profile_latent=cfg.profile_latent,
        dropout=cfg.dropout,
        temperature=cfg.temperature,
        weights={
            "compound_target": cfg.w_compound_target,
            "structure_profile": cfg.w_structure_profile,
            "sequence_profile": cfg.w_sequence_profile,
        },
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    gen = torch.Generator().manual_seed(cfg.seed)

    history = []
    for epoch in range(cfg.epochs):
        model.train()
        n_steps = max(1, max(n_c, n_g) // max(cfg.batch_compounds, cfg.batch_genes))
        epoch_losses = []
        for step in range(n_steps):
            c_ids = torch.randperm(n_c, generator=gen)[: cfg.batch_compounds].tolist()
            g_ids = torch.randperm(n_g, generator=gen)[: cfg.batch_genes].tolist()
            g_pos = {g: j for j, g in enumerate(g_ids)}

            s_rows, cp_rows, cp_owner, cp_cell_rows = [], [], [], []
            for i, c in enumerate(c_ids):
                s_rows.append(c)
                prof, cell = _sample_profiles(compound_profiles[c], None if cp_cell is None else cp_cell[c],
                                              cfg.max_profiles_per_entity, gen)
                if prof is not None:
                    cp_rows.append(prof)
                    cp_owner.extend([i] * len(prof))
                    if cell is not None:
                        cp_cell_rows.append(cell)

            p_rows, gp_rows, gp_owner, gp_cell_rows = [], [], [], []
            for j, g in enumerate(g_ids):
                p_rows.append(g)
                prof, cell = _sample_profiles(gene_profiles[g], None if gp_cell is None else gp_cell[g],
                                              cfg.max_profiles_per_entity, gen)
                if prof is not None:
                    gp_rows.append(prof)
                    gp_owner.extend([j] * len(prof))
                    if cell is not None:
                        gp_cell_rows.append(cell)

            # edges whose two endpoints are both in this batch
            batch_edges = torch.tensor(
                [[i, g_pos[g]] for i, c in enumerate(c_ids) for g in edges_by_compound.get(c, []) if g in g_pos],
                dtype=torch.long,
            ).reshape(-1, 2)
            if len(batch_edges) == 0 or not cp_rows or not gp_rows:
                continue

            out = model(
                structure[torch.tensor(s_rows)].to(device),
                torch.cat(cp_rows).to(device),
                protein[torch.tensor(p_rows)].to(device),
                torch.cat(gp_rows).to(device),
                compound_ids=torch.arange(len(s_rows)),
                gene_ids=torch.arange(len(p_rows)),
                compound_profile_compound=torch.tensor(cp_owner),
                gene_profile_gene=torch.tensor(gp_owner),
                edges=batch_edges,
                compound_profile_cell=torch.cat(cp_cell_rows) if cp_cell_rows else None,
                gene_profile_cell=torch.cat(gp_cell_rows) if gp_cell_rows else None,
            )
            opt.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_losses.append(float(out.loss.detach()))
            if progress and step % cfg.log_every == 0:
                progress({"epoch": epoch, "step": step, "loss": epoch_losses[-1]})
        sched.step()
        rec = {
            "epoch": epoch,
            "loss": float(np.mean(epoch_losses)) if epoch_losses else float("nan"),
        }
        if epoch_losses:
            last = out.loss_terms
            rec.update({f"loss_{k}": float(v) for k, v in last.items()})
        history.append(rec)
        if progress:
            progress({**rec, "phase": "epoch_end"})

    info = {
        "config": cfg.__dict__,
        "n_compounds": int(n_c),
        "n_genes": int(n_g),
        "n_edges": int(len(edges)),
        "n_cell_lines": int(table.n_cell_lines),
        "history": history,
        "final_loss": history[-1]["loss"] if history else None,
    }
    if out_dir is not None:
        out = ensure_dir(out_dir)
        torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__}, out / "aligner.pt")
        save_json(info, out / "alignment_metrics.json")
    return model, info
