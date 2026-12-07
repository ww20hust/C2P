"""Population-level adverse drug reaction model (Figure 4).

A multi-output MLP predicts MedDRA high-level terms from a drug representation.
The paper trains it with ten-fold cross-validation and evaluates out-of-fold
AUROC per HLT, comparing three inputs:

* ``integrated`` — concatenation of aligned structure and perturbed-cell
  transcriptome embeddings;
* ``structure`` — molecular structure only;
* ``transcriptome`` — perturbed-cell transcriptome only.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiOutputMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_outputs: int,
        hidden: int = 256,
        n_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def predict_proba(model: MultiOutputMLP, x: torch.Tensor, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x), batch_size):
        outs.append(torch.sigmoid(model(x[i : i + batch_size])).cpu())
    return torch.cat(outs).numpy()


def masked_bce_loss(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, pos_weight: torch.Tensor | None = None
) -> torch.Tensor:
    """BCE over observed labels only.

    SIDER/MedDRA labels are sparse; ``mask`` marks which (drug, HLT) entries have
    a known label. ``pos_weight`` implements the usual imbalance correction.
    """
    loss = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight
    )
    loss = loss * mask.float()
    denom = mask.float().sum().clamp_min(1.0)
    return loss.sum() / denom


def evaluable_terms(
    labels: np.ndarray, coverage: np.ndarray | None = None, min_positives: int = 10
) -> np.ndarray:
    """Indices of HLTs with >= ``min_positives`` positive drugs (Methods).

    ``coverage`` optionally restricts to drugs the representation covers.
    """
    if coverage is not None:
        labels = labels[coverage]
    counts = np.nansum(labels, axis=0)
    return np.where(counts >= min_positives)[0]
