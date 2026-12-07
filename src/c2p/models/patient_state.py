"""Longitudinal patient state encoders.

The paper builds a patient state from longitudinal clinical measurements
available up to a prediction time, then predicts outcomes at landmarks, during
follow-up and at first prescription. The metabolic/cardiovascular model uses
"causal attention to encode temporal clinical information" (Methods).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEncoding(nn.Module):
    """Scalar-time features: Fourier features of days since baseline."""

    def __init__(self, dim: int = 16, max_days: float = 3650.0):
        super().__init__()
        self.dim = dim
        self.max_days = max_days
        half = dim // 2
        self.register_buffer(
            "freqs", torch.exp(-math.log(10000.0) * torch.arange(half).float() / max(half, 1)) * 2 * math.pi
        )

    def forward(self, days: torch.Tensor) -> torch.Tensor:
        u = (days / self.max_days).unsqueeze(-1) * self.freqs  # (..., half)
        return torch.cat([torch.sin(u), torch.cos(u)], dim=-1)[..., : self.dim]


class MeasurementEncoder(nn.Module):
    """Encode a visit: (values, mask, delta-time) -> a visit embedding."""

    def __init__(self, n_features: int, hidden: int = 128, time_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.time_enc = TimeEncoding(time_dim)
        self.value_net = nn.Sequential(
            nn.Linear(n_features * 2, hidden),  # values + observed mask
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden + time_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, values: torch.Tensor, mask: torch.Tensor, days: torch.Tensor) -> torch.Tensor:
        x = self.value_net(torch.cat([values * mask, mask], dim=-1))
        t = self.time_enc(days)
        return self.fuse(torch.cat([x, t], dim=-1))


class CausalAttentionPatientEncoder(nn.Module):
    """Masked self-attention over visits, causally ordered in time.

    Inputs use ``B`` = batch, ``T`` = visits, ``F`` = measurements. Padding is
    marked both in ``mask`` (observed measurements) and ``visit_mask`` (which
    visits exist); attention never looks at future or padded visits.
    """

    def __init__(
        self,
        n_features: int,
        hidden: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        time_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.measurement = MeasurementEncoder(n_features, hidden, time_dim, dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_dim = hidden

    def forward(
        self,
        values: torch.Tensor,
        meas_mask: torch.Tensor,
        days: torch.Tensor,
        visit_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = values.shape
        if visit_mask is None:
            visit_mask = torch.ones(B, T, dtype=torch.bool, device=values.device)
        h = self.measurement(values, meas_mask, days)
        h = h * visit_mask.unsqueeze(-1).float()
        # Transformer expects True = ignore. A 2-D (T, T) bool mask is broadcast
        # over batch and heads by PyTorch, which is exactly the causal mask we want.
        key_padding = ~visit_mask
        causal = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=values.device), diagonal=1
        )
        return self.encoder(h, mask=causal, src_key_padding_mask=key_padding)


class PatientStateEncoder(nn.Module):
    """Set/GRU patient encoder used for immunotherapy landmarks.

    A GRU is used rather than attention when the model must consume irregular
    landmark histories cheaply; the final hidden state is the patient state.
    """

    def __init__(self, n_features: int, hidden: int = 128, time_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.measurement = MeasurementEncoder(n_features, hidden, time_dim, dropout)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out_dim = hidden

    def forward(
        self,
        values: torch.Tensor,
        meas_mask: torch.Tensor,
        days: torch.Tensor,
        visit_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = values.shape
        if visit_mask is None:
            visit_mask = torch.ones(B, T, dtype=torch.bool, device=values.device)
        h = self.measurement(values, meas_mask, days)
        lengths = visit_mask.sum(dim=1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths, batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        return hidden[-1]


class StaticPatientEncoder(nn.Module):
    """Baseline encoder for a single visit of measurements (first prescription)."""

    def __init__(self, n_features: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.out_dim = hidden

    def forward(
        self,
        values: torch.Tensor,
        meas_mask: torch.Tensor,
        days: torch.Tensor | None = None,
        visit_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # values may be (B, T, F): take the last observed visit
        if values.dim() == 3:
            if visit_mask is None:
                values = values[:, -1]
                meas_mask = meas_mask[:, -1]
            else:
                idx = visit_mask.float().cumsum(dim=1).argmax(dim=1)
                values = values[torch.arange(len(values)), idx]
                meas_mask = meas_mask[torch.arange(len(meas_mask)), idx]
        return self.net(torch.cat([values * meas_mask, meas_mask], dim=-1))
