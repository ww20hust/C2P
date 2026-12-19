"""Retrieval and mechanism-of-action neighbourhood analyses (Figures 2g, 3e-o)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..metrics import (
    cross_modal_retrieval,
    enrichment,
    label_purity,
    neighbourhood_purity,
    random_reference_purity,
)


@dataclass
class RetrievalReport:
    structure_to_transcriptome: dict[int, float]
    transcriptome_to_structure: dict[int, float]

    def as_dict(self) -> dict:
        return {
            "structure_to_transcriptome": {str(k): v for k, v in self.structure_to_transcriptome.items()},
            "transcriptome_to_structure": {str(k): v for k, v in self.transcriptome_to_structure.items()},
        }


def cross_modal_retrieval_report(
    structure: np.ndarray,
    transcriptome: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10, 20, 50, 100),
) -> RetrievalReport:
    """Figure 2g: recall@k in both directions over all aligned entities."""
    s2t = cross_modal_retrieval(structure, transcriptome, ks=ks)
    t2s = cross_modal_retrieval(transcriptome, structure, ks=ks)
    return RetrievalReport(s2t.recall_at, t2s.recall_at)


def moa_neighbourhood_report(
    embeddings: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    pool_size: int | None = None,
    k: int = 10,
) -> dict:
    """Overall purity plus per-class purity, random reference and enrichment.

    ``pool_size`` is the reference drug pool for the random baseline
    (7,856 drugs in the paper); defaults to the number of labelled drugs.
    """
    overall, _ = neighbourhood_purity(embeddings, labels, k=k)
    pool = pool_size or len(labels)
    per_class = {}
    for cls in classes:
        purity, n_members = label_purity(embeddings, labels, cls, k=k)
        ref = random_reference_purity(pool, n_members, k=k)
        per_class[cls] = {
            "n": n_members,
            "purity": purity,
            "random_reference": ref,
            "enrichment": enrichment(purity, ref),
        }
    return {"overall_purity": overall, "per_class": per_class}
