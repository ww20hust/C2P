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
    #: restore the best-validation weights (True) or keep the weights at the
    #: stopping epoch (False)
    restore_best: bool = True


#: Arm name -> (drug-vector source on the bundle, initialisation seed)
PTC_ARMS = {
    "structure": ("Ed512", 1),          # structure-only drug vector, seed 1
    "aligned": ("Ed128", 1),            # 128-d aligned token, seed 1
    "structure_seed2": ("Ed512", 2026), # same structure arm, second seed (noise floor)
}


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
    progress=None,
    reseed: bool = True,
) -> dict:
    """Train the perturbation head.

    ``cell``, ``drug``, ``target`` and ``control`` are aligned row-wise;
    ``target`` is absolute log2 expression and ``control`` the patient's
    untreated profile, so the cosine term of the loss is computed on Δ.

    Batches are drawn by a shuffled ``torch.utils.data.DataLoader`` on the
    global RNG (so the RNG stream is seed → initialisation → epoch shuffles,
    including the per-epoch sampler draw).  With ``reseed=False`` the caller is
    responsible for the seed and for having built the model first.
    """
    cfg = cfg or OrganoidTrainConfig()
    device = get_device(cfg.device)
    if reseed:
        torch.manual_seed(cfg.seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    train_idx = np.asarray(train_idx)
    y = torch.as_tensor(target, dtype=torch.float32)
    c = torch.as_tensor(control, dtype=torch.float32)

    best_state, best_score, wait = None, -np.inf, 0
    history = []
    from torch.utils.data import DataLoader, TensorDataset

    loader = DataLoader(
        TensorDataset(torch.as_tensor(train_idx, dtype=torch.long)),
        batch_size=cfg.batch_size, shuffle=True,
    )
    # Validation goes through its own DataLoader iterator as well: creating an
    # iterator draws a base seed from the global RNG, which is part of the
    # reference protocol's random stream (seed -> init -> train shuffle -> val).
    valid_loader = DataLoader(
        TensorDataset(torch.as_tensor(valid_idx, dtype=torch.long)),
        batch_size=64, shuffle=False,
    )
    for epoch in range(cfg.epochs):
        model.train()
        losses = []
        for (idx_t,) in loader:
            opt.zero_grad()
            pred = _forward(model, cell[idx_t].to(device), drug[idx_t].to(device))
            loss = perturbation_loss(
                pred, y[idx_t].to(device), c[idx_t].to(device), cfg.w_mse, cfg.w_cos
            )
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))

        model.eval()
        scores = []
        with torch.no_grad():
            for (vi,) in valid_loader:
                vpred = _forward(model, cell[vi].to(device), drug[vi].to(device))
                scores.append(
                    per_row_pearson(vpred - c[vi].to(device), y[vi].to(device) - c[vi].to(device))
                )
        score = float(torch.cat(scores).mean())
        history.append({"epoch": epoch, "train": float(np.mean(losses)), "valid_pearson": score})
        if progress:
            progress({"epoch": epoch, "train": history[-1]["train"], "valid_pearson": score})
        if score > best_score:
            best_score, wait = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    if cfg.restore_best and best_state is not None:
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


def ptc_arm_dims(bundle, arm: str) -> PerturbationDims:
    """Model dimensions for a PTC arm (cell state, drug vector, genes)."""
    source, _ = PTC_ARMS[arm]
    return PerturbationDims(
        cell_dim=bundle.Ec_unq.shape[1], drug_dim=getattr(bundle, source).shape[1],
        n_genes=bundle.Y.shape[1], dropout=0.0, attn_dropout=0.0,
    )


def ptc_initial_state(bundle, arm: str) -> dict[str, torch.Tensor]:
    """Seeded initial weights of a PTC arm (the starting point of fine-tuning)."""
    from ..utils import set_seed

    _, seed = PTC_ARMS[arm]
    dims = ptc_arm_dims(bundle, arm)
    set_seed(seed)
    model = SlidingWindowPerturbationModel(dims)
    return {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}


def train_ptc_arm(
    bundle,
    arm: str,
    split: dict,
    cfg: OrganoidTrainConfig | None = None,
    progress=None,
    return_state: bool = False,
):
    """Train one PTC arm on one split and predict all 313 rows.

    ``arm`` is one of :data:`PTC_ARMS`: ``structure`` (structure-only drug
    vector, seed 1), ``aligned`` (128-d aligned token, seed 1) or
    ``structure_seed2`` (structure arm re-initialised with seed 2026, used only
    for the empirical seed-noise floor).  The cell state (1280-d control
    UCE-LoRA embedding) and the drug vectors are frozen inputs; the
    perturbation head is trained from scratch with Adam, lr 1e-4, batch 16, and
    early stopping on validation mean per-row Pearson correlation of
    ``pred − control`` against ``Y − control``.

    Returns ``(pred_all, info)`` where ``pred_all`` is (313, 978) absolute
    predicted expression for every row, needed because the patient-centred
    readout subtracts the model's own mean over each patient's training rows.
    """
    if arm not in PTC_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(PTC_ARMS)}")
    cfg = cfg or OrganoidTrainConfig()
    source, seed = PTC_ARMS[arm]
    drug_table = getattr(bundle, source)                     # (n_drugs, d_drug)
    drug_dim = drug_table.shape[1]
    # Seed before construction so the head's initialisation is reproducible
    # (seed -> initialisation -> per-epoch shuffle -> validation draw).
    from ..utils import set_seed

    set_seed(seed)
    model = build_model(cfg, ptc_arm_dims(bundle, arm))

    cell_t = torch.as_tensor(bundle.Ec_unq[bundle.patient], dtype=torch.float32)
    drug_t = torch.as_tensor(drug_table[bundle.drug], dtype=torch.float32)
    target_t = torch.as_tensor(bundle.Y, dtype=torch.float32)
    control_t = torch.as_tensor(bundle.control, dtype=torch.float32)

    # As in the reference protocol, prediction uses the weights at the stopping
    # epoch (the validation score decides when to stop; no best-epoch restore).
    fit_cfg = OrganoidTrainConfig(**{**cfg.__dict__, "seed": seed, "restore_best": False})
    out = fit(
        model, cell_t, drug_t, target_t, control_t,
        np.asarray(split["train"]), np.asarray(split["valid"]), fit_cfg,
        progress=progress, reseed=False,
    )
    pred_all = predict_expression(out["model"], cell_t, drug_t, fit_cfg)
    info = {
        "arm": arm, "seed": seed, "drug_dim": drug_dim,
        "best_valid_pearson": out["best_valid_pearson"],
        "epochs_run": len(out["history"]),
        "n_train": int(len(split["train"])), "n_valid": int(len(split["valid"])),
        "n_test": int(len(split["test"])),
    }
    if return_state:
        state = {k: v.detach().float().cpu().clone() for k, v in out["model"].state_dict().items()}
        return pred_all, info, state
    return pred_all, info


def predict_ptc_with_state(bundle, arm: str, state: dict[str, torch.Tensor], cfg: OrganoidTrainConfig | None = None) -> np.ndarray:
    """Predict all 313 rows with a PTC arm rebuilt from a trained state dict."""
    cfg = cfg or OrganoidTrainConfig()
    model = SlidingWindowPerturbationModel(ptc_arm_dims(bundle, arm))
    model.load_state_dict(state)
    source, _ = PTC_ARMS[arm]
    cell_t = torch.as_tensor(bundle.Ec_unq[bundle.patient], dtype=torch.float32)
    drug_t = torch.as_tensor(getattr(bundle, source)[bundle.drug], dtype=torch.float32)
    return predict_expression(model, cell_t, drug_t, cfg)


@torch.no_grad()
def predict_expression(
    model: torch.nn.Module,
    cell: torch.Tensor,
    drug: torch.Tensor,
    cfg: OrganoidTrainConfig | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Predicted absolute expression (log2 scale) for every row."""
    cfg = cfg or OrganoidTrainConfig()
    device = get_device(cfg.device)
    model.eval()
    model.to(device)
    out = []
    for start in range(0, len(cell), batch_size):
        idx = torch.arange(start, min(start + batch_size, len(cell)))
        out.append(_forward(model, cell[idx].to(device), drug[idx].to(device)).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, 0), dtype=np.float32)
