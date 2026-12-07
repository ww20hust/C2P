"""Tensorisation of longitudinal clinical frames.

The clinical models consume padded visit sequences. This module turns the
long-format frames produced or expected by :mod:`c2p.data.simulation` into
tensors keyed by patient, and builds a drug-token input where held-out drugs
have a token constructed from molecular/cellular measurements only (never from
clinical outcomes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass
class PatientBatch:
    values: torch.Tensor  # (B, T, F)
    meas_mask: torch.Tensor  # (B, T, F)
    days: torch.Tensor  # (B, T)
    visit_mask: torch.Tensor  # (B, T)
    patient_ids: np.ndarray
    drug_index: torch.Tensor  # (B,) integer drug id
    drug_tokens: torch.Tensor  # (B, drug_dim)

    def subset(self, idx: np.ndarray) -> "PatientBatch":
        idx_t = torch.as_tensor(idx)
        return PatientBatch(
            values=self.values[idx_t],
            meas_mask=self.meas_mask[idx_t],
            days=self.days[idx_t],
            visit_mask=self.visit_mask[idx_t],
            patient_ids=self.patient_ids[idx],
            drug_index=self.drug_index[idx_t],
            drug_tokens=self.drug_tokens[idx_t],
        )


def feature_columns(visits: pd.DataFrame) -> list[str]:
    return [c for c in visits.columns if c not in {"patient_id", "day", "drug", "start_day"} and not c.endswith("_mask")]


def build_patient_batch(
    visits: pd.DataFrame,
    patient_ids: np.ndarray,
    drug_of_patient: pd.Series,
    drug_tokens: np.ndarray,
    drug_vocab: dict[str, int],
    max_visits: int = 16,
) -> PatientBatch:
    """Pad each patient's visit history into fixed-shape tensors.

    If a patient has more than ``max_visits`` visits, the most recent ones are
    kept (predictions only ever use history up to the prediction time, so the
    tail is the relevant window when the caller has already truncated).
    """
    feats = feature_columns(visits)
    by_patient = {pid: g.sort_values("day") for pid, g in visits.groupby("patient_id")}
    B, T, F = len(patient_ids), max_visits, len(feats)
    values = torch.zeros(B, T, F)
    meas_mask = torch.zeros(B, T, F)
    days = torch.zeros(B, T)
    visit_mask = torch.zeros(B, T, dtype=torch.bool)
    drug_idx = torch.zeros(B, dtype=torch.long)
    tokens = torch.zeros(B, drug_tokens.shape[1] if drug_tokens.ndim > 1 else len(drug_tokens))

    for b, pid in enumerate(patient_ids):
        g = by_patient.get(pid)
        if g is None:
            continue
        g = g.tail(T)
        t = len(g)
        values[b, :t] = torch.as_tensor(np.ascontiguousarray(g[feats].to_numpy(dtype=np.float32)))
        mask_cols = [f"{f}_mask" for f in feats]
        if all(c in g.columns for c in mask_cols):
            meas_mask[b, :t] = torch.as_tensor(np.ascontiguousarray(g[mask_cols].to_numpy(dtype=np.float32)))
        else:
            meas_mask[b, :t] = torch.isfinite(values[b, :t]).float()
        days[b, :t] = torch.as_tensor(np.ascontiguousarray(g["day"].to_numpy(dtype=np.float32)))
        visit_mask[b, :t] = True
        drug = drug_of_patient.get(pid)
        if drug in drug_vocab:
            drug_idx[b] = drug_vocab[drug]
            tokens[b] = torch.as_tensor(drug_tokens[drug_vocab[drug]], dtype=torch.float32)

    return PatientBatch(values, meas_mask, days, visit_mask, np.asarray(patient_ids), drug_idx, tokens)


def drug_token_table(drug_embeddings: np.ndarray, drug_names: list[str]) -> tuple[np.ndarray, dict[str, int]]:
    vocab = {name: i for i, name in enumerate(drug_names)}
    return np.asarray(drug_embeddings, dtype=np.float32), vocab
