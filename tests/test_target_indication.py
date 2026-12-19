"""Target-indication clinical progression: metrics, grouped folds, model."""

import numpy as np
import pytest
import torch

from c2p.evaluation.target_indication import (
    ProgressionConfig,
    evaluate_target_indication,
    genetic_support_baseline,
    grouped_folds,
    relative_success,
    setting_groups,
    stratified_success,
    top20_within_supported_vs_all_unsupported,
)
from c2p.models.target_indication import TargetIndicationGeneticModel, TargetIndicationModel, text_embedding


def test_relative_success_perfect_ranking():
    score = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.05])
    y2 = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 0])
    # top 3 by score are all positives (rate 1.0); the remaining 7 hold one positive
    rs = relative_success(y2, score, k=3)
    rest_rate = np.array([0, 0, 0, 0, 1, 0, 0]).mean()
    assert rs == pytest.approx(1.0 / rest_rate)


def test_relative_success_random_is_near_one():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=4000)
    score = rng.normal(size=4000)
    assert relative_success(y, score, k=500) == pytest.approx(1.0, abs=0.15)


def test_stratified_success_top20_within_supported():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    score = np.array([0.9, 0.8, 0.1, 0.9, 0.8, 0.1, 0.2, 0.3, 0.4, 0.5])
    supported = np.array([True, True, True, False, False, False, False, False, False, False])
    out = stratified_success(y, score, supported, top_fraction=0.2)
    assert out["supported"]["n"] == 3
    assert out["supported"]["overall"] == pytest.approx(1.0)
    assert out["unsupported"]["overall"] == pytest.approx(0.0)


def test_top20_supported_vs_all_unsupported():
    y = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=float)
    score = np.array([0.9, 0.8, 0.1, 0.7, 0.6, 0.95, 0.2, 0.3, 0.4, 0.5])
    supported = np.array([True, True, True, True, True, False, False, False, False, False])
    # supported = indices 0-4; top 20% (k=1) is index 0 (score 0.9, y=1), rate 1.0;
    # all unsupported (indices 5-9) have rate 0.2 -> RS = 1.0 / 0.2 = 5.0
    assert top20_within_supported_vs_all_unsupported(y, score, supported, 0.2) == pytest.approx(5.0)


def test_genetic_support_baseline_is_binary_predictor():
    rng = np.random.default_rng(1)
    supported = rng.random(5000) < 0.4
    y = (rng.random(5000) < np.where(supported, 0.28, 0.11)).astype(float)
    out = genetic_support_baseline(y, supported)
    assert 0.5 < out["auroc"] < 0.75
    assert out["rs_supported_vs_unsupported"] == pytest.approx(
        y[supported].mean() / y[~supported].mean()
    )


def test_grouped_folds_never_split_a_group():
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    folds = grouped_folds(groups, n_folds=5, seed=0)
    seen = []
    for test in folds:
        g = set(groups[test])
        assert len(g) == 1  # one whole group per fold: no group is split
        seen.extend(test.tolist())
    assert sorted(seen) == list(range(10))
    for a in range(len(folds)):
        assert set(groups[folds[a]]).isdisjoint(set(groups[folds[(a + 1) % len(folds)]]))


def test_setting_groups_reserve_entities():
    targets = np.array([0, 0, 1, 1, 2, 2])
    indications = np.array([10, 11, 10, 11, 10, 12])
    assert len(set(setting_groups(targets, indications, "unseen_target"))) == 3
    assert len(set(setting_groups(targets, indications, "unseen_indication"))) == 3
    assert len(set(setting_groups(targets, indications, "unseen_pair"))) == 6


def test_target_indication_model_shapes_and_extra_input():
    m = TargetIndicationModel(target_dim=8, indication_dim=6, hidden=16)
    t, i = torch.randn(5, 8), torch.randn(5, 6)
    assert m(t, i).shape == (5,)
    g = TargetIndicationGeneticModel(target_dim=8, indication_dim=6, genetic_text_dim=10, hidden=16)
    assert g(t, i, torch.randn(5, 10)).shape == (5,)


def test_text_embedding_is_deterministic_and_normalised():
    a = text_embedding(["genetic support: GWAS, rare variants"])
    b = text_embedding(["genetic support: GWAS, rare variants"])
    assert torch.allclose(a, b)
    assert float(a.norm()) == pytest.approx(1.0, abs=1e-5)
    c = text_embedding(["no genetic evidence"])
    assert not torch.allclose(a, c)


def test_evaluate_target_indication_runs_end_to_end():
    rng = np.random.default_rng(0)
    n_targets, n_ind, n_pairs = 12, 6, 400
    t_id = rng.integers(0, n_targets, n_pairs)
    i_id = rng.integers(0, n_ind, n_pairs)
    target_repr = rng.normal(size=(n_targets, 4))
    ind_repr = rng.normal(size=(n_ind, 4))
    y = (rng.random(n_pairs) < 0.3).astype(float)
    supported = rng.random(n_pairs) < 0.4
    cfg = ProgressionConfig(n_folds=2, n_seeds=1, epochs=3, hidden=16, batch_size=64, seed=0)
    res = evaluate_target_indication(target_repr, ind_repr, y, t_id, i_id, supported, cfg=cfg)
    assert [r.setting for r in res] == ["unseen_target", "unseen_indication", "unseen_pair"]
    for r in res:
        assert 0.0 <= r.auroc_mean <= 1.0
        assert len(r.fold_auroc) == 2
    res_g = evaluate_target_indication(
        target_repr, ind_repr, y, t_id, i_id, supported,
        genetic_text_repr=rng.normal(size=(n_pairs, 6)), cfg=cfg,
    )
    assert len(res_g) == 3
