"""Retrieval, similarity and classification metrics used across the paper.

Every function here is a plain NumPy/SciPy implementation so the analyses run
without a scikit-learn dependency for the statistical comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
# Similarity structure (Figure 2)
# --------------------------------------------------------------------------- #
def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = a if b is None else np.asarray(b, dtype=np.float64)
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return a @ b.T


def matched_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between paired embeddings."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.clip(den, 1e-12, None)


def rms(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(values**2)))


def isotropic_rms_baseline(dim: int) -> float:
    """RMS cosine similarity of independent uniform random unit vectors."""
    return 1.0 / np.sqrt(dim)


@dataclass
class RetrievalResult:
    recall_at: dict[int, float]
    ranks: np.ndarray

    def curve(self) -> tuple[list[int], list[float]]:
        ks = sorted(self.recall_at)
        return ks, [self.recall_at[k] for k in ks]


def cross_modal_retrieval(
    query: np.ndarray,
    gallery: np.ndarray,
    ks: Sequence[int] = (1, 5, 10, 20, 50, 100),
    exclude_self: bool = True,
) -> RetrievalResult:
    """Rank gallery items for each query and report recall@k.

    ``query[i]`` and ``gallery[i]`` are the matched pair for item ``i``
    (structure -> RNA-seq or RNA-seq -> structure, Figure 2F).
    """
    query = np.asarray(query, dtype=np.float64)
    gallery = np.asarray(gallery, dtype=np.float64)
    if len(query) != len(gallery):
        raise ValueError("query and gallery must hold matched pairs of equal length")
    sims = cosine_similarity_matrix(query, gallery)
    # Similarity of every query to its own match, before masking the diagonal.
    true_sims = sims[np.arange(len(query)), np.arange(len(gallery))].copy()
    if exclude_self:
        sims[np.arange(len(query)), np.arange(len(gallery))] = -np.inf
    # 0-based rank: number of candidates scored strictly above the true match.
    ranks = np.array([int((row > true_sims[i]).sum()) for i, row in enumerate(sims)])
    recall = {k: float(np.mean(ranks < k)) for k in ks}
    return RetrievalResult(recall_at=recall, ranks=ranks)


def neighbourhood_purity(
    embeddings: np.ndarray,
    labels: Sequence[str],
    k: int = 10,
) -> tuple[float, np.ndarray]:
    """Mean fraction of the k nearest neighbours sharing the query's label."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels)
    sims = cosine_similarity_matrix(embeddings)
    np.fill_diagonal(sims, -np.inf)
    nn = np.argpartition(-sims, k, axis=1)[:, :k]
    purities = np.array(
        [(labels[row] == labels[i]).mean() for i, row in enumerate(nn)]
    )
    return float(purities.mean()), purities


def label_purity(
    embeddings: np.ndarray, labels: Sequence[str], target_label: str, k: int = 10
) -> tuple[float, int]:
    """Purity and size of a specific label class (Figure 3F-O)."""
    labels = np.asarray(labels)
    in_class = labels == target_label
    if in_class.sum() == 0:
        return float("nan"), 0
    purity, per_drug = neighbourhood_purity(embeddings, labels, k=k)
    return float(per_drug[in_class].mean()), int(in_class.sum())


def random_reference_purity(n_pool: int, n_class: int, k: int = 10) -> float:
    """Expected purity when neighbours are drawn at random without replacement."""
    return (n_class - 1) / max(n_pool - 1, 1) * min(k, n_pool - 1) / k


def enrichment(purity: float, reference: float) -> float:
    return float(purity / reference) if reference > 0 else float("nan")


# --------------------------------------------------------------------------- #
# Classification metrics
# --------------------------------------------------------------------------- #
def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    sum_pos = ranks[y_true == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve, step form)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    recall = tp / y_true.sum()
    ap = float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))
    return ap


def aupr_lift(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUPR relative to the positive prevalence (Figure 4D)."""
    prevalence = float(np.mean(np.asarray(y_true).astype(int)))
    if prevalence in (0.0, 1.0):
        return float("nan")
    return average_precision(y_true, y_score) / prevalence


def brier_score(y_true: np.ndarray, prob: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    return float(np.mean((np.asarray(prob, dtype=np.float64) - y_true) ** 2))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def scaled_mae(y_true: np.ndarray, y_pred: np.ndarray, median: float, iqr: float) -> float:
    """MAE scaled by training-set median and interquartile range (Methods)."""
    return mae(y_true, y_pred) / max(iqr, 1e-8)


def pearson_per_column(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Per-gene Pearson correlation across observations (organoids, Figure 5)."""
    pred = np.asarray(pred, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    pc = pred - pred.mean(axis=0, keepdims=True)
    oc = obs - obs.mean(axis=0, keepdims=True)
    num = np.sum(pc * oc, axis=0)
    den = np.sqrt(np.sum(pc**2, axis=0) * np.sum(oc**2, axis=0))
    return num / np.clip(den, 1e-12, None)


# --------------------------------------------------------------------------- #
# Statistical comparisons
# --------------------------------------------------------------------------- #
def friedman_ranks(scores: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Friedman test over rows=items, columns=methods (Figure 4B).

    Returns average ranks per method, the Friedman Q statistic and its p-value.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n, k = scores.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, -scores)  # 1 = best (highest score)
    avg_ranks = ranks.mean(axis=0)
    q, p = stats.friedmanchisquare(*[scores[:, j] for j in range(k)])
    return avg_ranks, float(q), float(p)


def nemenyi_critical_difference(k: int, n: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference for mean ranks (Demšar 2006)."""
    from scipy.stats import studentized_range

    q_alpha = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n)))


def bonferroni_dunn_critical_difference(k: int, n: int, alpha: float = 0.05) -> float:
    """Bonferroni-Dunn critical difference against a control method."""
    from scipy.stats import studentized_range

    q_alpha = studentized_range.ppf(1 - alpha / (k - 1), k, np.inf) / np.sqrt(2)
    return float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n)))


def wilcoxon_paired_pvalues(
    a: np.ndarray, b: np.ndarray, alternative: str = "two-sided"
) -> np.ndarray:
    """Per-column paired Wilcoxon signed-rank p-values (Figure 4E)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = []
    for j in range(a.shape[1]):
        diff = a[:, j] - b[:, j]
        diff = diff[np.isfinite(diff)]
        if diff.size < 10 or np.allclose(diff, 0):
            out.append(1.0)
            continue
        out.append(float(stats.wilcoxon(diff, alternative=alternative).pvalue))
    return np.asarray(out)


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=np.float64)
    n = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def binomial_sign_test(wins: int, n: int) -> float:
    """Two-sided exact binomial sign test against p=0.5 (win rates, Fig. 9)."""
    if n == 0:
        return float("nan")
    return float(stats.binomtest(wins, n, 0.5, alternative="two-sided").pvalue)


def sign_flip_permutation(
    differences: np.ndarray, n_perm: int = 10_000, seed: int = 0
) -> np.ndarray:
    """Null distribution of the mean paired difference under random sign flips."""
    rng = np.random.default_rng(seed)
    diffs = np.asarray(differences, dtype=np.float64)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    return (signs * diffs).mean(axis=1)


def empirical_pvalue(observed: float, null: np.ndarray, higher_is_better: bool = True) -> float:
    null = np.asarray(null)
    if higher_is_better:
        return float((np.sum(null >= observed) + 1) / (len(null) + 1))
    return float((np.sum(null <= observed) + 1) / (len(null) + 1))


def bootstrap_ci(
    values: np.ndarray, statistic=np.mean, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    boots = np.array(
        [statistic(rng.choice(values, size=len(values), replace=True)) for _ in range(n_boot)]
    )
    return float(statistic(values)), float(np.quantile(boots, alpha / 2)), float(
        np.quantile(boots, 1 - alpha / 2)
    )
