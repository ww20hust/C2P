"""Training for the PTC perturbation-response models.

The cell state and drug vectors are frozen inputs; only the perturbation head is
trained. Saving is driven by the validation mean per-row Pearson correlation,
which is the quantity the analysis reports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..models.organoid import (
    OrganoidPerturbationModel,
    PerturbationDims,
    SlidingWindowPerturbationModel,
    per_row_pearson,
    perturbation_loss,
)
from ..utils import get_device


@dataclass
class OrganoidTrainConfig:
    epochs: int = 100
    patience: int = 10
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 0.0
    w_mse: float = 1.0
    w_cos: float = 1.0
    device: str | None = None
    seed: int = 0
    architecture: str = "sliding_window"   # "sliding_window" | "concat"


def build_model(
    cfg: OrganoidTrainConfig,
    dims: PerturbationDims | None = None,
) -> torch.nn.Module:
    if cfg.architecture == "sliding_window":
        return SlidingWindowPerturbationModel(dims)
    if cfg.architecture == "concat":
        dims = dims or PerturbationDims()
        return OrganoidPerturbationModel(
            state_dim=dims.cell_dim, drug_dim=dims.drug_dim,
            n_genes=dims.n_genes, dropout=dims.dropout,
        )
    raise ValueError(f"Unknown architecture {cfg.architecture!r}")


def _forward(model, cell, drug):
    return model(cell, drug)


def fit(
    model: torch.nn.Module,
    cell: torch.Tensor,
    drug: torch.Tensor,
    target: torch.Tensor,
    control: torch.Tensor,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    cfg: OrganoidTrainConfig | None = None,
) -> dict:
    """Train the perturbation head and restore the best-validation weights.

    ``cell``, ``drug``, ``target`` and ``control`` are aligned row-wise;
    ``target`` is absolute log2 expression and ``control`` the patient's
    untreated profile, so the cosine term of the loss is computed on Δ.
    """
    cfg = cfg or OrganoidTrainConfig()
    device = get_device(cfg.device)
    torch.manual_seed(cfg.seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    y = torch.as_tensor(target, dtype=torch.float32)
    c = torch.as_tensor(control, dtype=torch.float32)

    best_state, best_score, wait = None, -np.inf, 0
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(train_idx)
        losses = []
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            idx_t = torch.as_tensor(idx)
            opt.zero_grad()
            pred = _forward(model, cell[idx_t].to(device), drug[idx_t].to(device))
            loss = perturbation_loss(
                pred, y[idx_t].to(device), c[idx_t].to(device), cfg.w_mse, cfg.w_cos
            )
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))

        model.eval()
        with torch.no_grad():
            vi = torch.as_tensor(valid_idx)
            vpred = _forward(model, cell[vi].to(device), drug[vi].to(device))
            score = float(
                per_row_pearson(vpred - c[vi].to(device), y[vi].to(device) - c[vi].to(device)).mean()
            )
        history.append({"epoch": epoch, "train": float(np.mean(losses)), "valid_pearson": score})
        if score > best_score + 1e-5:
            best_score, wait = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"model": model, "history": history, "best_valid_pearson": best_score}


@torch.no_grad()
def predict_delta(
    model: torch.nn.Module,
    cell: torch.Tensor,
    drug: torch.Tensor,
    control: torch.Tensor,
    cfg: OrganoidTrainConfig | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Predicted expression change (prediction − control) for every row."""
    cfg = cfg or OrganoidTrainConfig()
    device = get_device(cfg.device)
    model.eval()
    model.to(device)
    out = []
    for start in range(0, len(cell), batch_size):
        idx = torch.arange(start, min(start + batch_size, len(cell)))
        pred = _forward(model, cell[idx].to(device), drug[idx].to(device))
        out.append((pred - control[idx].to(device)).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, 0))
