"""Holdout construction must never leak held-out recipients into training."""

import numpy as np
import pandas as pd
import pytest

from c2p.data.holdouts import (
    FoldSpec,
    assert_no_leakage,
    drug_holdout,
    leave_one_drug_out,
    regimen_holdout,
)


@pytest.fixture
def prescriptions():
    return pd.DataFrame(
        {
            "patient_id": [1, 1, 2, 2, 3, 4, 4, 5],
            "drug": ["A", "B", "A", "C", "B", "B", "C", "D"],
            "start_day": [0, 30, 0, 60, 0, 0, 90, 0],
        }
    )


def test_drug_holdout_excludes_all_recipients(prescriptions):
    split = drug_holdout(prescriptions, "A")
    train_patients = set(prescriptions.iloc[split.train_idx].patient_id)
    assert not (train_patients & {1, 2})
    assert set(split.test_patient_ids) == {1, 2}
    assert_no_leakage(split, prescriptions)


def test_regimen_holdout_is_all_members(prescriptions):
    split = regimen_holdout(prescriptions, ["B", "C"])
    # patient 4 has both B and C; patient 1 has B,A not C
    assert set(split.test_patient_ids) == {4}
    assert_no_leakage(split, prescriptions)


def test_regimen_requires_two_drugs(prescriptions):
    with pytest.raises(ValueError):
        regimen_holdout(prescriptions, ["A"])


def test_leakage_guard_fires(prescriptions):
    split = drug_holdout(prescriptions, "A")
    # corrupt the split so a test patient is also in training
    bad = type(split)(
        name=split.name,
        kind=split.kind,
        members=split.members,
        train_idx=np.arange(len(prescriptions)),
        test_idx=split.test_idx,
        test_patient_ids=split.test_patient_ids,
    )
    with pytest.raises(AssertionError):
        assert_no_leakage(bad, prescriptions)


def test_leave_one_drug_out_covers_every_drug(prescriptions):
    splits = leave_one_drug_out(prescriptions)
    assert {s.members[0] for s in splits} == {"A", "B", "C", "D"}
    for s in splits:
        assert_no_leakage(s, prescriptions)


def test_fold_spec_partitions_disjointly():
    folds = FoldSpec(n_splits=5, seed=0).split(50)
    seen = np.concatenate([test for _, test in folds])
    assert sorted(seen) == list(range(50))
    for train, test in folds:
        assert not (set(train) & set(test))
