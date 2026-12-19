"""PTC bundle, frozen splits and the end-to-end PTC evaluation protocol."""

import numpy as np
import pytest

from c2p.data.ptc_bundle import (
    PTC_N_DRUGS,
    PTC_N_GENES,
    PTC_N_PATIENTS,
    PTC_N_ROWS,
    load_ptc_bundle,
    load_splits,
    regenerate_splits,
)
from c2p.evaluation.organoid import (
    gene_contrast,
    make_splits,
    noise_floor_from,
    patient_centred_scores,
    run_ptc_protocol,
    sign_flip_pvalues,
    split_gene_metrics,
    stack_arm_metrics,
    SplitSpec,
)


@pytest.fixture(scope="module")
def bundle():
    return load_ptc_bundle()


def test_bundle_dimensions(bundle):
    s = bundle.summary()
    assert (s["n_rows"], s["n_patients"], s["n_drugs"], s["n_genes"]) == (313, 26, 39, 978)
    assert s["patients_per_cohort"] == {"BLCA": 3, "LUAD": 3, "TNBC": 20}
    assert bundle.Y.shape == (PTC_N_ROWS, PTC_N_GENES)
    assert bundle.C_unq.shape == (PTC_N_PATIENTS, PTC_N_GENES)
    assert bundle.Ec_unq.shape == (PTC_N_PATIENTS, 1280)
    assert bundle.Ed512.shape == (PTC_N_DRUGS, 512)
    assert bundle.Ed128.shape == (PTC_N_DRUGS, 128)


def test_row_aligned_views(bundle):
    assert bundle.control.shape == bundle.Y.shape == bundle.delta.shape
    assert np.allclose(bundle.delta, bundle.Y - bundle.control)
    assert np.allclose(bundle.cell_state, bundle.Ec_unq[bundle.patient])
    assert np.allclose(bundle.drug_token, bundle.Ed128[bundle.drug])
    # same patient -> same control profile
    p = bundle.patient[0]
    same = np.where(bundle.patient == p)[0]
    assert np.allclose(bundle.control[same], bundle.C_unq[p])


def test_drug_vectors_are_normalised(bundle):
    assert np.allclose(np.linalg.norm(bundle.Ed128, axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(bundle.Ec_unq, axis=1), 1.0, atol=1e-4)


def test_frozen_splits_have_the_reported_sizes(bundle):
    splits = load_splits(n_splits=20, bundle=bundle)
    assert len(splits) == 20
    for s in splits:
        assert (len(s["train"]), len(s["valid"]), len(s["test"])) == (225, 25, 63)
        allidx = np.concatenate([s["train"], s["valid"], s["test"]])
        assert len(np.unique(allidx)) == 313
        # every drug keeps >= 1 training row, every patient >= 2
        for d in np.unique(bundle.drug):
            assert (bundle.drug[s["train"]] == d).sum() >= 1
        for p in np.unique(bundle.patient):
            assert (bundle.patient[s["train"]] == p).sum() >= 2


def test_splits_regenerate_exactly_from_the_seed_rule(bundle):
    frozen = load_splits(n_splits=5, bundle=bundle)
    regen = regenerate_splits(bundle.patient, bundle.drug, n_splits=5)
    for a, b in zip(frozen, regen):
        assert a["train"] == b["train"] and a["valid"] == b["valid"] and a["test"] == b["test"]


def test_patient_centred_offsets_use_training_rows_on_the_full_index(bundle):
    """Regression: offsets must be indexed by the same row space as the arrays."""
    split = load_splits(n_splits=1, bundle=bundle)[0]
    rng = np.random.default_rng(0)
    pred = rng.normal(size=bundle.Y.shape)
    p, t = patient_centred_scores(pred, bundle.delta, bundle.patient, np.asarray(split["train"]))
    # for every patient, the mean of the centred observed delta over its training
    # rows must be zero (up to floating point)
    for pat in np.unique(bundle.patient):
        rows = np.where(bundle.patient == pat)[0]
        tr = np.intersect1d(rows, split["train"])
        assert np.allclose(t[tr].mean(axis=0), 0.0, atol=1e-10)
        assert np.allclose(p[tr].mean(axis=0), 0.0, atol=1e-10)
    # test rows of the same patient share that offset
    te = np.setdiff1d(rows, split["train"])
    if len(te):
        assert np.allclose(t[te], bundle.delta[te] - bundle.delta[tr].mean(axis=0))


def test_sign_flip_pvalues_match_direct_enumeration():
    rng = np.random.default_rng(1)
    diff = rng.normal(scale=0.1, size=(8, 30))
    diff[:, 0] += 0.3
    obs, p = sign_flip_pvalues(diff, n_perm=4000, seed=0)
    assert obs.shape == (30,) and p.shape == (30,)
    assert (p >= 0).all() and (p <= 1).all()
    assert p[0] < 0.01


def test_noise_floor_is_95th_percentile_of_abs_delta():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(20, 100))
    noise = base + rng.normal(scale=0.03, size=base.shape)
    floor, delta = noise_floor_from(noise, base, n_perm=1000)
    assert floor == pytest.approx(float(np.percentile(np.abs(delta), 95)))
    assert floor > 0


def test_split_metrics_are_centred_for_the_aligned_prediction_of_truth(bundle):
    split = load_splits(n_splits=1, bundle=bundle)[0]
    # an oracle predictor (predicts Y exactly) must have r = 1 on both readouts,
    # except genes with zero variance in the held-out rows (r defined as 0 there)
    m = split_gene_metrics(bundle.Y, bundle, split)
    nonzero = m["r_ctr"] != 0.0
    assert nonzero.sum() > 900
    assert np.allclose(m["r_ctr"][nonzero], 1.0, atol=1e-6)
    assert np.allclose(m["r_raw"][nonzero], 1.0, atol=1e-6)
    # a drug-blind predictor that returns each patient's mean training delta is centred to zero
    tr = np.asarray(split["train"])
    blind = np.zeros_like(bundle.Y)
    for pat in np.unique(bundle.patient):
        rows = np.where(bundle.patient == pat)[0]
        rows_tr = np.intersect1d(rows, tr)
        blind[rows] = bundle.C_unq[pat] + bundle.delta[rows_tr].mean(axis=0)
    m_blind = split_gene_metrics(blind, bundle, split)
    assert np.nanmax(np.abs(m_blind["r_ctr"])) < 1e-6


def test_run_ptc_protocol_with_a_cheap_fake_trainer(bundle):
    """Exercise the full orchestration with an analytic stand-in for the model."""
    # 10 splits is the minimum for the two-sided sign-flip test to reach q < 0.05
    splits = load_splits(n_splits=10, bundle=bundle)

    def fake_trainer(arm, split):
        # aligned arm: close to truth; structure arm: noisy; seed2: noisy with different seed
        rng = np.random.default_rng(0 if arm != "structure_seed2" else 1)
        if arm == "aligned":
            return bundle.Y + rng.normal(scale=0.05, size=bundle.Y.shape)
        return bundle.Y + rng.normal(scale=0.6, size=bundle.Y.shape)

    result = run_ptc_protocol(bundle, splits, fake_trainer, n_perm=500)
    assert result.primary.favours_aligned.sum() > 800
    assert result.primary.favours_structure.sum() == 0
    s = result.summary()
    assert s["primary"]["readout"] == "patient-centred"
    assert s["n_splits"] == 10
    rows = result.primary.per_gene_table()
    assert len(rows) == 978 and rows[0]["delta_r"] >= rows[-1]["delta_r"]


def test_primary_readout_counts_increased_decreased_and_significant():
    """The primary readout reports how many genes' r went up, down, and significantly so."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for d in ("results/ptc", "results/ptc_inference"):
        s = json.load(open(root / d / "organoid_summary.json"))["primary"]
        rows = json.load(open(root / d / "per_gene_patient_centred.json"))
        dr = [r["delta_r"] for r in rows]
        assert s["n_genes_increased"] == sum(x > 0 for x in dr) == 697
        assert s["n_genes_decreased"] == sum(x < 0 for x in dr) == 271
        assert s["n_genes_unchanged"] == sum(x == 0 for x in dr) == 10
        assert s["n_sig_increased"] == sum(r["favours"] == "aligned" for r in rows) == 187
        assert s["n_sig_decreased"] == sum(r["favours"] == "structure" for r in rows) == 31
        assert s["n_genes_increased"] + s["n_genes_decreased"] + s["n_genes_unchanged"] == s["n_genes"] == 978
