"""Clinical-profile alignment and ATC direction analysis (Figure 3A-D).

The CHAI cohort is restricted; this module implements the analysis given a
matrix of per-drug laboratory-change profiles (rows = drugs, columns =
lab-change features) — the "clinical-profile representation" of the paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..metrics import cosine_similarity_matrix, matched_cosine


@dataclass
class ProfileAlignment:
    matched_mean: float
    random_mean: float
    fraction_above_drug_95th: float
    per_drug_matched: np.ndarray
    per_drug_null_mean: np.ndarray
    per_drug_null_q95: np.ndarray

    def as_dict(self) -> dict:
        return {
            "matched_mean": self.matched_mean,
            "random_mean": self.random_mean,
            "fraction_above_drug_95th": self.fraction_above_drug_95th,
            "n_drugs": int(len(self.per_drug_matched)),
        }


def align_drug_and_clinical_profiles(
    drug_embeddings: np.ndarray,
    clinical_profiles: np.ndarray,
    n_null: int = 1000,
    seed: int = 0,
) -> ProfileAlignment:
    """Figure 3B-C.

    Each row of ``clinical_profiles`` is the laboratory-change representation of
    the drug in the same row of ``drug_embeddings``. The null for drug *i* is
    the distribution of similarities between that drug and randomly chosen
    *other* clinical profiles, which controls for drug-specific background
    similarity.
    """
    rng = np.random.default_rng(seed)
    matched = matched_cosine(drug_embeddings, clinical_profiles)
    sims = cosine_similarity_matrix(drug_embeddings, clinical_profiles)
    n = len(matched)

    null_means = np.empty(n)
    null_q95 = np.empty(n)
    for i in range(n):
        candidates = np.delete(np.arange(n), i)
        cols = rng.choice(candidates, size=min(n_null, len(candidates)), replace=False)
        null = sims[i, cols]
        null_means[i] = null.mean()
        null_q95[i] = np.quantile(null, 0.95)

    all_off = sims[~np.eye(n, dtype=bool)]
    return ProfileAlignment(
        matched_mean=float(matched.mean()),
        random_mean=float(all_off.mean()),
        fraction_above_drug_95th=float(np.mean(matched > null_q95)),
        per_drug_matched=matched,
        per_drug_null_mean=null_means,
        per_drug_null_q95=null_q95,
    )


def atc_direction_summary(
    per_label_auroc: np.ndarray, direction_groups: dict[str, np.ndarray]
) -> dict:
    """Figure 3D: median AUROC per pharmacological-direction group.

    ``direction_groups`` maps group name -> boolean mask over labels.
    """
    out = {}
    for name, mask in direction_groups.items():
        vals = per_label_auroc[mask]
        out[name] = {
            "n_labels": int(mask.sum()),
            "median": float(np.median(vals)),
            "q25": float(np.quantile(vals, 0.25)),
            "q75": float(np.quantile(vals, 0.75)),
        }
    return out
