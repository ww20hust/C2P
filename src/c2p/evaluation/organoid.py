"""Organoid transcriptional-response evaluation (Figure 5).

Design reproduced from Methods:

* 20 random 20% patient-drug observation holdouts, retaining >= 1 training
  observation per drug and >= 2 per patient (so patients and drugs can occur in
  both splits).
* Two models share the state encoder and head; only the drug input differs
  (structure-only vs aligned token), and the token is projected to the same
  input width.
* Per gene, Pearson correlation between predicted and observed
  patient-centred changes in held-out observations.
* Paired differences: 10,000 sign-flip permutations, BH correction, and a
  precomputed 95th-percentile same-representation seed-variation threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..metrics import benjamini_hochberg, pearson_per_column, sign_flip_permutation


@dataclass
class SplitSpec:
    n_splits: int = 20
    test_fraction: float = 0.2
    min_train_per_drug: int = 1
    min_train_per_patient: int = 2
    seed: int = 0


def make_holdouts(
    patient_ids: np.ndarray, drug_names: np.ndarray, spec: SplitSpec
) -> list[np.ndarray]:
    """Return test-observation index arrays for each random holdout."""
    rng = np.random.default_rng(spec.seed)
    n = len(patient_ids)
    splits = []
    for _ in range(spec.n_splits):
        for _attempt in range(100):
            test = rng.random(n) < spec.test_fraction
            train = ~test
            ok = True
            for key in (patient_ids, drug_names):
                for val in np.unique(key):
                    sel = key == val
                    if train[sel].sum() < (
                        spec.min_train_per_drug if key is drug_names else spec.min_train_per_patient
                    ):
                        ok = False
                        break
                if not ok:
                    break
            if ok and test.sum() > 0:
                splits.append(np.where(test)[0])
                break
    return splits


def paired_gene_correlations(
    predictions_a: list[np.ndarray],
    predictions_b: list[np.ndarray],
    observations: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene correlation for two representation arms, averaged over splits.

    Each entry ``predictions_x[s]`` has shape (n_test_s, n_genes), already
    patient-centred.
    """
    corr_a, corr_b = [], []
    for pa, pb, obs in zip(predictions_a, predictions_b, observations):
        corr_a.append(pearson_per_column(pa, obs))
        corr_b.append(pearson_per_column(pb, obs))
    return np.nanmean(np.stack(corr_a), axis=0), np.nanmean(np.stack(corr_b), axis=0)


def permuted_gene_tests(
    corr_aligned: np.ndarray,
    corr_structure: np.ndarray,
    seed_threshold: float = 0.0497,
    n_perm: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Figure 5b-c: which genes favour alignment beyond seed variation."""
    diff = corr_aligned - corr_structure
    finite = np.isfinite(diff)
    null = sign_flip_permutation(diff[finite], n_perm=n_perm, seed=seed)
    # two-sided empirical p per gene using the pooled null scale
    abs_null = np.abs(np.sort(null))
    pvals = np.array(
        [(np.sum(abs_null >= abs(d)) + 1) / (len(abs_null) + 1) for d in diff]
    )
    qvals = benjamini_hochberg(pvals)
    favours_aligned = (qvals < alpha) & (diff > seed_threshold)
    favours_structure = (qvals < alpha) & (diff < -seed_threshold)
    return {
        "diff": diff,
        "qvalues": qvals,
        "favours_aligned": favours_aligned,
        "favours_structure": favours_structure,
        "n_favours_aligned": int(favours_aligned.sum()),
        "n_favours_structure": int(favours_structure.sum()),
        "median_corr_aligned": float(np.nanmedian(corr_aligned)),
        "median_corr_structure": float(np.nanmedian(corr_structure)),
        "mean_paired_diff": float(np.nanmean(diff)),
        "seed_threshold": seed_threshold,
    }


def top_genes(summary: dict, gene_names: list[str], n: int = 14) -> list[dict]:
    diff = summary["diff"]
    order = np.argsort(-np.nan_to_num(diff, nan=-np.inf))[:n]
    return [
        {"gene": gene_names[i], "delta_correlation": float(diff[i])}
        for i in order
    ]
