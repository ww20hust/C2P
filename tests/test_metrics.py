"""Metric definitions, checked against textbook cases."""

import numpy as np
import pytest
from scipy import stats

from c2p.metrics import (
    average_precision,
    benjamini_hochberg,
    binomial_sign_test,
    cross_modal_retrieval,
    friedman_ranks,
    isotropic_rms_baseline,
    matched_cosine,
    neighbourhood_purity,
    pearson_per_column,
    r2_score,
    roc_auc,
)


def test_auc_matches_mannwhitney():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    s = rng.normal(size=200) + y
    # AUC = U / (n_pos * n_neg)
    pos, neg = s[y == 1], s[y == 0]
    u = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert roc_auc(y, s) == pytest.approx(u)


def test_auc_perfect_and_chance():
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_average_precision_perfect_ranking():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.1, 0.0])
    assert average_precision(y, s) == pytest.approx(1.0)


def test_matched_cosine_identity():
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert np.allclose(matched_cosine(x, x), [1.0, 1.0])


def test_isotropic_baseline_is_inverse_sqrt_dim():
    assert isotropic_rms_baseline(128) == pytest.approx(1 / np.sqrt(128))


def test_retrieval_ranks_matched_pairs_first():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(50, 8))
    g = q + rng.normal(scale=0.01, size=q.shape)
    res = cross_modal_retrieval(q, g, ks=(1, 5))
    assert res.recall_at[1] == 1.0


def test_neighbourhood_purity_upper_bound():
    # two perfectly separated clouds -> purity 1
    a = np.eye(2)[0] + np.random.default_rng(2).normal(scale=0.01, size=(10, 2))
    b = np.eye(2)[1] + np.random.default_rng(3).normal(scale=0.01, size=(10, 2))
    emb = np.vstack([a, b])
    labels = np.array(["a"] * 10 + ["b"] * 10)
    purity, _ = neighbourhood_purity(emb, labels, k=5)
    assert purity == pytest.approx(1.0)


def test_friedman_ranks_detects_better_method():
    rng = np.random.default_rng(4)
    good = rng.normal(0.8, 0.05, size=200)
    mid = rng.normal(0.7, 0.05, size=200)
    bad = rng.normal(0.6, 0.05, size=200)
    avg, q, p = friedman_ranks(np.column_stack([good, mid, bad]))
    assert avg[0] < avg[1] < avg[2]
    assert p < 1e-6


def test_bh_monotonic_and_bounded():
    p = np.array([0.001, 0.02, 0.04, 0.9])
    q = benjamini_hochberg(p)
    assert np.all(q >= p - 1e-12)
    assert np.all(q <= 1.0)
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)


def test_sign_test_balanced():
    assert binomial_sign_test(5, 10) > 0.5


def test_r2_and_pearson():
    y = np.array([1.0, 2.0, 3.0])
    assert r2_score(y, y) == pytest.approx(1.0)
    corr = pearson_per_column(y[:, None], y[:, None])
    assert corr[0] == pytest.approx(1.0)
