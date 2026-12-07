"""Organoid perturbation-response model (Figure 5).

Predicts the drug-induced transcriptional change in a patient-derived tumour
organoid from (i) the pre-perturbation organoid state and (ii) a drug input that
is either a structure-only embedding or the aligned structure+perturbation drug
token. Both arms share the state encoder, head architecture, initialisation
scheme and training protocol, exactly as in the paper: only the drug input
differs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrganoidPerturbationModel(nn.Module):
    def __init__(
        self,
        state_dim: int,
        drug_dim: int,
        n_genes: int = 978,
        hidden: int = 512,
        dropout: float = 0.2,
        n_drug_slots: int = 1,
    ):
        super().__init__()
        self.n_drug_slots = n_drug_slots
        self.drug_proj = nn.Sequential(
            nn.Linear(drug_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(state_dim + hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_genes),
        )

    def forward(self, state: torch.Tensor, drug: torch.Tensor) -> torch.Tensor:
        """Return predicted patient-centred log-expression changes."""
        d = self.drug_proj(drug).mean(dim=1) if drug.dim() == 3 else self.drug_proj(drug)
        return self.head(torch.cat([state, d], dim=-1))


def patient_centred_change(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """Delta expression relative to the organoid's own pre-treatment profile."""
    return after - before


def correlation_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """1 - mean per-gene Pearson correlation; the evaluation-aligned objective."""
    pc = pred - pred.mean(dim=0, keepdim=True)
    tc = target - target.mean(dim=0, keepdim=True)
    num = (pc * tc).sum(dim=0)
    den = pc.norm(dim=0) * tc.norm(dim=0) + eps
    return 1.0 - (num / den).mean()
