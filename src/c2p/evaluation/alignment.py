"""Cross-modal correspondence of the aligned drug representation (Figure 2).

Reproduces the paper's quantitative statements:

1. Matched structure-RNA-seq pairs have much higher cosine similarity than the
   three cross-drug controls (structure-structure, RNA-seq-RNA-seq,
   structure-RNA-seq), whose RMS similarities sit near zero and above the
   isotropic chance baseline 1/sqrt(128) ~ 0.088.
2. Matched similarity exceeds a random cross-drug pair in ~94% of comparisons.
3. Mean similarity is highest for the same drug, intermediate for different
   drugs sharing a mechanism of action, and lowest across mechanisms.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..metrics import cosine_similarity_matrix, isotropic_rms_baseline, matched_cosine, rms


@dataclass
class SimilarityReport:
    matched_mean: float
    matched_rms: float
    cross_means: dict[str, float]
    cross_rms: dict[str, float]
    chance_baseline: float
    fraction_matched_above_random: float
    moa: dict[str, float] | None = None

    def as_dict(self) -> dict:
        return {
            "matched_mean": self.matched_mean,
            "matched_rms": self.matched_rms,
            "cross_means": self.cross_means,
            "cross_rms": self.cross_rms,
            "chance_baseline": self.chance_baseline,
            "fraction_matched_above_random": self.fraction_matched_above_random,
            "moa": self.moa,
        }


def _random_cross_pairs(sims: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample off-diagonal entries of a similarity matrix."""
    n_rows, n_cols = sims.shape
    rows = rng.integers(0, n_rows, size=n * 2)
    cols = rng.integers(0, n_cols, size=n * 2)
    keep = rows != cols
    rows, cols = rows[keep][:n], cols[keep][:n]
    return sims[rows, cols]


def compare_modalities(
    structure_before: np.ndarray,
    transcriptome_before: np.ndarray,
    structure_after: np.ndarray,
    transcriptome_after: np.ndarray,
    moa_labels: np.ndarray | None = None,
    n_random: int = 200_000,
    seed: int = 0,
) -> SimilarityReport:
    """Figure 2C-E on before/after aligned embeddings.

    All four inputs are (N, D) with row i the same drug in every array.
    ``*_before`` are the raw modality embeddings, ``*_after`` the aligned ones.
    """
    rng = np.random.default_rng(seed)
    dim = structure_after.shape[1]
    matched = matched_cosine(structure_after, transcriptome_after)
    n = len(matched)

    s_s = _random_cross_pairs(cosine_similarity_matrix(structure_after), rng, n_random)
    t_t = _random_cross_pairs(cosine_similarity_matrix(transcriptome_after), rng, n_random)
    s_t = _random_cross_pairs(
        cosine_similarity_matrix(structure_after, transcriptome_after), rng, n_random
    )
    random_pairs = _random_cross_pairs(
        cosine_similarity_matrix(structure_after, transcriptome_after), rng, n
    )

    report = SimilarityReport(
        matched_mean=float(matched.mean()),
        matched_rms=rms(matched),
        cross_means={"structure_structure": float(s_s.mean()),
                     "transcriptome_transcriptome": float(t_t.mean()),
                     "structure_transcriptome": float(s_t.mean())},
        cross_rms={"structure_structure": rms(s_s),
                   "transcriptome_transcriptome": rms(t_t),
                   "structure_transcriptome": rms(s_t)},
        chance_baseline=isotropic_rms_baseline(dim),
        fraction_matched_above_random=float(np.mean(matched > random_pairs)),
    )

    if moa_labels is not None:
        moa = np.asarray(moa_labels)
        report.moa = {
            "same_drug": float(matched.mean()),
            "same_moa": _mean_same_label_pairs(structure_after, transcriptome_after, moa, rng),
            "different_moa": _mean_different_label_pairs(structure_after, transcriptome_after, moa, rng),
        }
    return report


def _mean_same_label_pairs(
    s: np.ndarray, t: np.ndarray, labels: np.ndarray, rng: np.random.Generator, max_pairs: int = 50_000
) -> float:
    """Mean cross-modal similarity for distinct drug pairs sharing a label."""
    sims = cosine_similarity_matrix(s, t)
    vals = []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        if len(idx) < 2:
            continue
        a = rng.choice(idx, size=max_pairs // max(len(np.unique(labels)), 1), replace=True)
        b = rng.choice(idx, size=len(a), replace=True)
        keep = a != b
        vals.append(sims[a[keep], b[keep]])
    return float(np.concatenate(vals).mean()) if vals else float("nan")


def _mean_different_label_pairs(
    s: np.ndarray, t: np.ndarray, labels: np.ndarray, rng: np.random.Generator, n: int = 50_000
) -> float:
    sims = cosine_similarity_matrix(s, t)
    a = rng.integers(0, len(labels), size=n * 2)
    b = rng.integers(0, len(labels), size=n * 2)
    keep = labels[a] != labels[b]
    a, b = a[keep][:n], b[keep][:n]
    return float(sims[a, b].mean())


def cumulative_matched_vs_cross(
    structure: np.ndarray, transcriptome: np.ndarray, n_random: int = 52_631, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Figure 2D: empirical CDFs of matched vs random cross-drug similarity."""
    rng = np.random.default_rng(seed)
    matched = np.sort(matched_cosine(structure, transcriptome))
    cross = np.sort(
        _random_cross_pairs(cosine_similarity_matrix(structure, transcriptome), rng, n_random)
    )
    grid = np.concatenate([matched, cross])
    grid = np.unique(np.sort(grid))
    cdf_m = np.searchsorted(matched, grid, side="right") / len(matched)
    cdf_c = np.searchsorted(cross, grid, side="right") / len(cross)
    return grid, cdf_m, cdf_c
