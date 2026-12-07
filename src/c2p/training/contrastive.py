"""Contrastive alignment training loop (Figures 1a, 2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..models.contrastive import ContrastiveDrugEncoder
from ..utils import ensure_dir, get_device, save_json, set_seed


@dataclass
class AlignmentConfig:
    epochs: int = 20
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    temperature: float = 0.07
    embed_dim: int = 128
    structure_hidden: int = 512
    tx_latent: int = 512
    dropout: float = 0.1
    device: str | None = None
    seed: int = 0
    log_every: int = 20


class PairedViewDataset(Dataset):
    """One sample = one (drug, transcriptomic profile) or (drug, structure) view.

    To keep a drug's several profiles in the same batch, sampling is grouped by
    drug: a batch is drawn from a shuffled drug list, and for each drug we take
    its structure row plus a random subset of its profiles.
    """

    def __init__(
        self,
        structure: np.ndarray,
        transcriptomes: list[np.ndarray],
        drug_index: np.ndarray,
        max_profiles_per_drug: int = 4,
    ):
        self.structure = torch.as_tensor(structure, dtype=torch.float32)
        self.transcriptomes = [torch.as_tensor(t, dtype=torch.float32) for t in transcriptomes]
        self.drug_index = torch.as_tensor(drug_index, dtype=torch.long)
        self.max_profiles_per_drug = max_profiles_per_drug

    def __len__(self) -> int:
        return len(self.drug_index)

    def __getitem__(self, i: int):
        raise NotImplementedError("Use make_batches(); batching is drug-grouped")

    def make_batches(
        self, batch_drugs: int, generator: torch.Generator
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        n = len(self.drug_index)
        perm = torch.randperm(n, generator=generator)
        batches = []
        for start in range(0, n, batch_drugs):
            idx = perm[start : start + batch_drugs]
            s_rows, t_rows, s_ids, t_ids = [], [], [], []
            for k in idx.tolist():
                s_rows.append(self.structure[k])
                s_ids.append(k)
                prof = self.transcriptomes[k]
                if prof.numel() == 0:
                    continue
                pick = torch.randint(
                    0, len(prof), (min(self.max_profiles_per_drug, len(prof)),), generator=generator
                )
                for p in pick.tolist():
                    t_rows.append(prof[p])
                    t_ids.append(k)
            if not t_rows:
                continue
            batches.append(
                (
                    torch.stack(s_rows),
                    torch.stack(t_rows),
                    torch.tensor(s_ids),
                    torch.tensor(t_ids),
                )
            )
        return batches


def align_drug_representation(
    structure: np.ndarray,
    transcriptomes: list[np.ndarray],
    drug_index: np.ndarray | None = None,
    cfg: AlignmentConfig | None = None,
    out_dir: str | Path | None = None,
    progress: Callable[[dict], None] | None = None,
) -> tuple[ContrastiveDrugEncoder, dict]:
    """Train the shared structure/transcriptome representation.

    Parameters
    ----------
    structure : (N, D_s) molecular features, one row per drug.
    transcriptomes : list of length N; entry i is (n_profiles_i, D_t) or an
        empty array when drug i has no perturbation profile.
    drug_index : optional ordering index (defaults to range(N)). Only drugs with
        at least one profile participate, as in the paper (12,093 aligned drugs
        out of the screened pool).
    """
    cfg = cfg or AlignmentConfig()
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    n = len(structure)
    drug_index = np.arange(n) if drug_index is None else np.asarray(drug_index)
    # alignment pool = drugs with both views
    keep = np.array(
        [i for i in range(n) if transcriptomes[i] is not None and len(transcriptomes[i]) > 0]
    )
    s = structure[keep]
    t = [transcriptomes[i] for i in keep]
    ids = drug_index[keep]

    ds = PairedViewDataset(s, t, ids)
    model = ContrastiveDrugEncoder(
        structure_dim=s.shape[1],
        transcriptome_dim=np.asarray(t[0]).shape[1],
        embed_dim=cfg.embed_dim,
        structure_hidden=cfg.structure_hidden,
        tx_latent=cfg.tx_latent,
        dropout=cfg.dropout,
        temperature=cfg.temperature,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    gen = torch.Generator().manual_seed(cfg.seed)

    history = []
    for epoch in range(cfg.epochs):
        model.train()
        batches = ds.make_batches(cfg.batch_size, gen)
        epoch_losses = []
        for step, (sb, tb, sid, tid) in enumerate(batches):
            opt.zero_grad()
            out = model(sb.to(device), tb.to(device), sid.to(device), tid.to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_losses.append(float(out.loss.detach()))
            if progress and step % cfg.log_every == 0:
                progress({"epoch": epoch, "step": step, "loss": epoch_losses[-1]})
        sched.step()
        rec = {"epoch": epoch, "loss": float(np.mean(epoch_losses)) if epoch_losses else float("nan")}
        history.append(rec)
        if progress:
            progress({**rec, "phase": "epoch_end"})

    info = {
        "config": cfg.__dict__,
        "n_drugs_aligned": int(len(keep)),
        "n_drugs_total": int(n),
        "history": history,
        "final_loss": history[-1]["loss"] if history else None,
    }
    if out_dir is not None:
        out = ensure_dir(out_dir)
        torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__}, out / "drug_encoder.pt")
        save_json(info, out / "alignment_metrics.json")
    return model, info
