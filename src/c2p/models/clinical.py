"""The virtual-patient models: patient-only vs drug-informed.

Both models share the identical patient encoder and training budget; they
differ only in whether the drug token(s) of the administered regimen are an
input (Figure 6/7/9 and Methods "Individualized clinical drug response
prediction"). The patient-only model is therefore the drug-agnostic
comparator the paper reports every Δ against.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import l2_normalize


@dataclass
class OutcomeHead:
    """Task head: continuous regression, binary, or time-to-event risk."""

    kind: str  # "binary" | "regression" | "survival"
    out_dim: int = 1


class _Fusion(nn.Module):
    def __init__(self, state_dim: int, drug_dim: int, hidden: int, dropout: float, n_drugs: int):
        super().__init__()
        self.drug_dim = drug_dim
        in_dim = state_dim + n_drugs * drug_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.hidden = hidden

    def forward(self, state: torch.Tensor, drug: torch.Tensor | None) -> torch.Tensor:
        if drug is None:
            return self.net(state)
        return self.net(torch.cat([state, drug], dim=-1))


class PatientOnlyModel(nn.Module):
    """Predicts outcomes from the patient state alone (no treatment input)."""

    def __init__(
        self,
        patient_encoder: nn.Module,
        hidden: int = 128,
        out_dim: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patient_encoder = patient_encoder
        self.head = nn.Sequential(
            nn.Linear(patient_encoder.out_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, values, meas_mask, days, visit_mask=None) -> torch.Tensor:
        state = self.patient_encoder(values, meas_mask, days, visit_mask)
        return self.head(state).squeeze(-1)


class DrugInformedPatientModel(nn.Module):
    """Predicts outcomes from the patient state *and* the drug token(s).

    ``drug`` has shape (B, n_drugs, drug_dim) — one slot per drug in a regimen,
    zero-filled where the regimen has fewer drugs. Zero slots are excluded from
    the token aggregation so a monotherapy and a combination of the same drug
    do not get trivially confounded inputs.
    """

    def __init__(
        self,
        patient_encoder: nn.Module,
        drug_dim: int = 128,
        n_drugs: int = 1,
        hidden: int = 128,
        out_dim: int = 1,
        dropout: float = 0.1,
        drug_hidden: int = 128,
    ):
        super().__init__()
        self.patient_encoder = patient_encoder
        self.drug_proj = nn.Sequential(
            nn.Linear(drug_dim, drug_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # The fusion sees each regimen slot separately, so n_drugs expands the input width.
        self.fusion = _Fusion(patient_encoder.out_dim, drug_hidden, hidden, dropout, n_drugs=n_drugs)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        self.n_drugs = n_drugs

    def forward(self, values, meas_mask, days, drug, visit_mask=None) -> torch.Tensor:
        state = self.patient_encoder(values, meas_mask, days, visit_mask)
        d = self.drug_proj(drug)  # (B, n_drugs, drug_hidden)
        d = d.flatten(1)
        h = self.fusion(state, d)
        return self.head(h).squeeze(-1)


def aggregate_drug_token(
    tokens: torch.Tensor, presence: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean-aggregate drug tokens in a regimen (Methods: token aggregation).

    ``tokens``: (..., n_drugs, dim). ``presence``: (..., n_drugs) bool mask.
    """
    if presence is None:
        presence = torch.ones(tokens.shape[:-1], dtype=torch.bool, device=tokens.device)
    w = presence.unsqueeze(-1).float()
    summed = (tokens * w).sum(dim=-2)
    count = w.sum(dim=-2).clamp_min(1.0)
    return l2_normalize(summed / count)


class SurvivalHead(nn.Module):
    """Discrete-time hazard head for PFS/OS at 6- and 12-month landmarks."""

    def __init__(self, in_dim: int, n_bins: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_bins),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


@dataclass
class ModelPair:
    patient_only: PatientOnlyModel
    drug_informed: DrugInformedPatientModel

    def parameters(self):
        yield from self.patient_only.parameters()
        yield from self.drug_informed.parameters()


def build_model_pair(
    encoder_factory,
    drug_dim: int = 128,
    n_drugs: int = 1,
    out_dim: int = 1,
    hidden: int = 128,
    dropout: float = 0.1,
) -> ModelPair:
    """Create matched models with independent copies of the patient encoder.

    ``encoder_factory`` must return a *fresh* encoder instance each call so the
    two models never share weights.
    """
    return ModelPair(
        patient_only=PatientOnlyModel(
            encoder_factory(), hidden=hidden, out_dim=out_dim, dropout=dropout
        ),
        drug_informed=DrugInformedPatientModel(
            encoder_factory(),
            drug_dim=drug_dim,
            n_drugs=n_drugs,
            hidden=hidden,
            out_dim=out_dim,
            dropout=dropout,
        ),
    )
