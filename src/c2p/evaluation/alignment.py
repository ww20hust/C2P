"""Cross-view correspondence of the four-view perturbation space (Figure 2).

The three aligned comparisons are

* compound structure - protein sequence (known compound-target pairs),
* compound structure - compound-perturbed profile (same compound),
* protein sequence - gene-perturbed profile (same gene).

For each, matched pairs are compared with random pairs: mean cosine similarity,
AUROC for discriminating matched from random pairs, the matched-minus-random
difference with a bootstrap 95% CI and Cohen's d, and retrieval quality
(median percentile rank and mean reciprocal rank). The two profile comparisons
are also reported within each cell line (Figure 2d, f).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..metrics import cosine_similarity_matrix, roc_auc

COMPARISONS = ("structure_protein", "structure_compound_profile", "protein_gene_profile")


@dataclass
class PairComparison:
    name: str
    n_matched: int
    matched_mean: float
    random_mean: float
    auroc: float
    diff_mean: float
    diff_ci_low: float
    diff_ci_high: float
    cohens_d: float
    median_percentile_rank: float
    mean_reciprocal_rank: float
    per_cell_line: dict[str, dict] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "n_matched": self.n_matched,
            "matched_mean": self.matched_mean,
            "random_mean": self.random_mean,
            "auroc": self.auroc,
            "diff_mean": self.diff_mean,
            "diff_ci": [self.diff_ci_low, self.diff_ci_high],
            "cohens_d": self.cohens_d,
            "median_percentile_rank": self.median_percentile_rank,
            "mean_reciprocal_rank": self.mean_reciprocal_rank,
            "per_cell_line": self.per_cell_line,
        }


def _random_pairs(sims: np.ndarray, excluded: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample random (row, col) entries not in the matched set."""
    rows, cols = np.nonzero(np.ones_like(sims, dtype=bool))
    keep = ~excluded[rows, cols] if excluded.shape == sims.shape else np.ones(len(rows), dtype=bool)
    rows, cols = rows[keep], cols[keep]
    idx = rng.integers(0, len(rows), size=n)
    return sims[rows[idx], cols[idx]]


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)])
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def _retrieval_stats(sims: np.ndarray, matched_mask: np.ndarray) -> tuple[float, float]:
    """Median percentile rank and mean reciprocal rank of each matched pair.

    For each matched (i, j), its percentile rank is the fraction of all entries
    in row i scoring below it; the reciprocal rank is 1 / rank among the row.
    """
    pct, rr = [], []
    for i, j in zip(*np.nonzero(matched_mask)):
        row = sims[i]
        below = np.sum(row < row[j]) / max(len(row) - 1, 1)
        rank = int(np.sum(row > row[j])) + 1
        pct.append(below)
        rr.append(1.0 / rank)
    return float(np.median(pct)) if pct else float("nan"), float(np.mean(rr)) if rr else float("nan")


def compare_pair(
    z_a: np.ndarray,
    z_b: np.ndarray,
    pairs: np.ndarray,
    name: str,
    n_random: int = 200_000,
    seed: int = 0,
    cell_line_of_pair: np.ndarray | None = None,
) -> PairComparison:
    """Matched-vs-random comparison for one pair of views.

    ``z_a`` (n_a, d) and ``z_b`` (n_b, d) are aligned embeddings; ``pairs`` is
    (n_matched, 2) of matched row indices (a-index, b-index).
    """
    rng = np.random.default_rng(seed)
    sims = cosine_similarity_matrix(z_a, z_b)
    mask = np.zeros_like(sims, dtype=bool)
    mask[pairs[:, 0], pairs[:, 1]] = True
    matched = sims[mask]
    random = _random_pairs(sims, mask, rng, n_random)
    y = np.concatenate([np.ones(len(matched)), np.zeros(len(random))])
    s = np.concatenate([matched, random])
    auroc = roc_auc(y, s)

    diff = matched.mean() - random.mean()
    lo, hi = _bootstrap_ci(np.concatenate([matched, -random]), seed=seed)
    pooled = np.sqrt((matched.var(ddof=1) + random.var(ddof=1)) / 2)
    d = float(diff / pooled) if pooled > 0 else float("nan")
    pct, mrr = _retrieval_stats(sims, mask)

    per_cl: dict[str, dict] = {}
    if cell_line_of_pair is not None:
        for cl in np.unique(cell_line_of_pair):
            sel = cell_line_of_pair == cl
            m = matched[sel]
            r = _random_pairs(sims, mask, np.random.default_rng(seed + 2), max(20_000, int(sel.sum()) * 20))
            per_cl[str(cl)] = {
                "n_matched": int(sel.sum()),
                "matched_mean": float(m.mean()),
                "random_mean": float(r.mean()),
                "auroc": roc_auc(np.concatenate([np.ones(len(m)), np.zeros(len(r))]), np.concatenate([m, r])),
            }

    return PairComparison(
        name=name,
        n_matched=int(len(matched)),
        matched_mean=float(matched.mean()),
        random_mean=float(random.mean()),
        auroc=float(auroc),
        diff_mean=float(diff),
        diff_ci_low=float(lo),
        diff_ci_high=float(hi),
        cohens_d=d,
        median_percentile_rank=pct,
        mean_reciprocal_rank=mrr,
        per_cell_line=per_cl,
    )


def compare_four_views(
    z_structure: np.ndarray,
    z_protein: np.ndarray,
    z_compound_profile: np.ndarray,
    z_gene_profile: np.ndarray,
    compound_target_pairs: np.ndarray,
    structure_profile_pairs: np.ndarray,
    sequence_profile_pairs: np.ndarray,
    compound_profile_cell_line: np.ndarray | None = None,
    gene_profile_cell_line: np.ndarray | None = None,
    n_random: int = 200_000,
    seed: int = 0,
) -> dict[str, PairComparison]:
    """All three Figure 2c-g comparisons on the evaluation pairs."""
    return {
        "structure_protein": compare_pair(
            z_structure, z_protein, compound_target_pairs, "structure_protein", n_random, seed
        ),
        "structure_compound_profile": compare_pair(
            z_structure, z_compound_profile, structure_profile_pairs,
            "structure_compound_profile", n_random, seed + 10, compound_profile_cell_line,
        ),
        "protein_gene_profile": compare_pair(
            z_protein, z_gene_profile, sequence_profile_pairs,
            "protein_gene_profile", n_random, seed + 20, gene_profile_cell_line,
        ),
    }


def cumulative_matched_vs_random(
    z_a: np.ndarray, z_b: np.ndarray, pairs: np.ndarray, n_random: int = 100_000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical CDFs of matched and random cosine similarity for one comparison."""
    rng = np.random.default_rng(seed)
    sims = cosine_similarity_matrix(z_a, z_b)
    mask = np.zeros_like(sims, dtype=bool)
    mask[pairs[:, 0], pairs[:, 1]] = True
    matched = np.sort(sims[mask])
    random = np.sort(_random_pairs(sims, mask, rng, n_random))
    grid = np.unique(np.sort(np.concatenate([matched, random])))
    return (
        grid,
        np.searchsorted(matched, grid, side="right") / len(matched),
        np.searchsorted(random, grid, side="right") / len(random),
    )
