"""Drug- and regimen-level holdout construction.

This is the methodological backbone of the paper. Every evaluation reserves
*all recipients* of a test drug (or of a named treatment combination) for
testing and excludes them as patients from clinical model training; both the
patient-only and drug-informed models are then trained on the remaining
patients and compared on the identical held-out patients and endpoints
(Methods, "Individualized clinical drug response prediction").

Two holdout units are supported:

``drug``
    One drug name is held out. All patients with any record of it are test-only.

``regimen``
    A set of drugs defines the regimen. All patients receiving the combination
    (each constituent present) are test-only; the holdout unit is the regimen,
    not each constituent individually, so a patient on drug A alone can still
    appear in training when the held-out regimen is {A, B}.

The module is deliberately data-structure agnostic: it takes a long-format
frame with columns ``patient_id``, ``drug`` (and optionally ``time``) and
returns index masks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass
class HoldoutSplit:
    name: str
    kind: str  # "drug" | "regimen"
    members: tuple[str, ...]
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_patient_ids: np.ndarray

    @property
    def n_train(self) -> int:
        return int(len(self.train_idx))

    @property
    def n_test(self) -> int:
        return int(len(self.test_idx))

    def summary(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "members": list(self.members),
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_test_patients": int(len(self.test_patient_ids)),
        }


def drug_holdout(
    prescriptions: pd.DataFrame,
    drug: str,
    patient_col: str = "patient_id",
    drug_col: str = "drug",
) -> HoldoutSplit:
    """Reserve every recipient of ``drug`` for testing."""
    prescribed = prescriptions.loc[prescriptions[drug_col] == drug, patient_col]
    test_patients = np.asarray(sorted(set(prescribed)))
    mask = prescriptions[patient_col].isin(test_patients).to_numpy()
    return HoldoutSplit(
        name=f"drug:{drug}",
        kind="drug",
        members=(drug,),
        train_idx=np.where(~mask)[0],
        test_idx=np.where(mask)[0],
        test_patient_ids=test_patients,
    )


def regimen_holdout(
    prescriptions: pd.DataFrame,
    regimen: Sequence[str],
    patient_col: str = "patient_id",
    drug_col: str = "drug",
) -> HoldoutSplit:
    """Reserve patients receiving *all* drugs of ``regimen`` for testing."""
    regimen = tuple(regimen)
    if len(regimen) < 2:
        raise ValueError("A regimen holdout needs at least two drugs; use drug_holdout")
    present = prescriptions.groupby(patient_col)[drug_col].agg(set)
    is_on_regimen = present.apply(lambda s: set(regimen).issubset(s))
    test_patients = np.asarray(sorted(is_on_regimen[is_on_regimen].index))
    mask = prescriptions[patient_col].isin(test_patients).to_numpy()
    return HoldoutSplit(
        name="regimen:" + "+".join(regimen),
        kind="regimen",
        members=regimen,
        train_idx=np.where(~mask)[0],
        test_idx=np.where(mask)[0],
        test_patient_ids=test_patients,
    )


def leave_one_drug_out(
    prescriptions: pd.DataFrame,
    drugs: Iterable[str] | None = None,
    patient_col: str = "patient_id",
    drug_col: str = "drug",
) -> list[HoldoutSplit]:
    """One ``drug_holdout`` per drug (ten metabolic/cardiovascular drugs;
    ten anticancer drugs in Table 1)."""
    drugs = list(drugs) if drugs is not None else sorted(prescriptions[drug_col].unique())
    return [drug_holdout(prescriptions, d, patient_col, drug_col) for d in drugs]


def assert_no_leakage(
    split: HoldoutSplit,
    prescriptions: pd.DataFrame,
    patient_col: str = "patient_id",
    drug_col: str = "drug",
) -> None:
    """Fail loudly if any held-out recipient appears in the training indices.

    This guard is intentionally strict because the paper's central claim —
    generalisation to drugs absent from clinical model training — is void if a
    single test-drug recipient leaks into training.
    """
    train_patients = set(prescriptions.iloc[split.train_idx][patient_col])
    leaked = train_patients & set(split.test_patient_ids)
    if leaked:
        raise AssertionError(
            f"{split.name}: {len(leaked)} held-out recipients leaked into training"
        )


@dataclass
class FoldSpec:
    """Cross-validation folds for the ADR model (ten-fold, Figure 4)."""

    n_splits: int = 10
    seed: int = 0

    def split(self, n_items: int) -> list[tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(n_items)
        folds = np.array_split(idx, self.n_splits)
        out = []
        for i in range(self.n_splits):
            test = folds[i]
            train = np.concatenate([folds[j] for j in range(self.n_splits) if j != i])
            out.append((np.sort(train), np.sort(test)))
        return out
