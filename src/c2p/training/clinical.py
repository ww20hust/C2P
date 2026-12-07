"""Training loop for the patient-only vs drug-informed comparison.

Both models are trained on the *same* training patients, with the same loss,
optimiser, epochs and early-stopping rule, and are always evaluated on the same
held-out patients. This is a deliberate constraint: the paper's claim is that
drug *information* adds predictive value, so any asymmetry between arms other
than the drug input would confound the comparison.

Two task kinds are supported here:

``binary``
    BCE loss; predictions are probabilities.
``regression``
    MSE loss; predictions are on the target scale.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from ..data.schema import PatientBatch
from ..models.clinical import DrugInformedPatientModel, PatientOnlyModel, ModelPair
from ..utils import get_device


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6
    task: str = "binary"  # "binary" | "regression"
    device: str | None = None
    seed: int = 0


def _loss(pred: torch.Tensor, target: torch.Tensor, task: str, pos_weight: float | None) -> torch.Tensor:
    if task == "binary":
        pw = None if pos_weight is None else torch.tensor(pos_weight, device=pred.device)
        return F.binary_cross_entropy_with_logits(pred, target, pos_weight=pw)
    return F.mse_loss(pred, target)


def train_one(
    model: torch.nn.Module,
    batch: PatientBatch,
    train_idx: np.ndarray,
    targets: np.ndarray,
    valid_idx: np.ndarray,
    cfg: TrainConfig,
    use_drug: bool,
) -> tuple[torch.nn.Module, list[dict]]:
    device = get_device(cfg.device)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    y = torch.as_tensor(targets, dtype=torch.float32)
    pos_weight = None
    if cfg.task == "binary":
        train_y = targets[train_idx]
        if 0 < train_y.sum() < len(train_y):
            pos_weight = float((len(train_y) - train_y.sum()) / max(train_y.sum(), 1))

    best_state, best_val, wait = None, float("inf"), 0
    history = []
    rng = np.random.default_rng(cfg.seed)
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(train_idx)
        losses = []
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            sub = batch.subset(idx)
            opt.zero_grad()
            if use_drug:
                pred = model(sub.values.to(device), sub.meas_mask.to(device), sub.days.to(device),
                             sub.drug_tokens.to(device), sub.visit_mask.to(device))
            else:
                pred = model(sub.values.to(device), sub.meas_mask.to(device), sub.days.to(device),
                             sub.visit_mask.to(device))
            loss = _loss(pred, y[idx].to(device), cfg.task, pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))

        model.eval()
        with torch.no_grad():
            vs = batch.subset(valid_idx)
            if use_drug:
                vpred = model(vs.values.to(device), vs.meas_mask.to(device), vs.days.to(device),
                              vs.drug_tokens.to(device), vs.visit_mask.to(device))
            else:
                vpred = model(vs.values.to(device), vs.meas_mask.to(device), vs.days.to(device),
                              vs.visit_mask.to(device))
            val = float(_loss(vpred, y[valid_idx].to(device), cfg.task, pos_weight))
        history.append({"epoch": epoch, "train": float(np.mean(losses)), "valid": val})
        if val < best_val - 1e-5:
            best_val, wait, best_state = val, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(
    model: torch.nn.Module, batch: PatientBatch, cfg: TrainConfig, use_drug: bool, batch_size: int = 512
) -> np.ndarray:
    device = get_device(cfg.device)
    model.eval()
    model.to(device)
    out = []
    for start in range(0, len(batch.values), batch_size):
        idx = np.arange(start, min(start + batch_size, len(batch.values)))
        sub = batch.subset(idx)
        if use_drug:
            pred = model(sub.values.to(device), sub.meas_mask.to(device), sub.days.to(device),
                         sub.drug_tokens.to(device), sub.visit_mask.to(device))
        else:
            pred = model(sub.values.to(device), sub.meas_mask.to(device), sub.days.to(device),
                         sub.visit_mask.to(device))
        out.append(torch.sigmoid(pred).cpu().numpy() if cfg.task == "binary" else pred.cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_model_pair(
    pair: ModelPair,
    batch: PatientBatch,
    train_idx: np.ndarray,
    targets: np.ndarray,
    valid_idx: np.ndarray,
    cfg: TrainConfig,
) -> dict:
    """Train both arms identically; return the fitted pair and their histories."""
    po, hist_po = train_one(pair.patient_only, batch, train_idx, targets, valid_idx, cfg, use_drug=False)
    di, hist_di = train_one(pair.drug_informed, batch, train_idx, targets, valid_idx, cfg, use_drug=True)
    return {"patient_only": po, "drug_informed": di, "history": {"patient_only": hist_po, "drug_informed": hist_di}}
