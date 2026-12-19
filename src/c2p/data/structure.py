"""Molecular structure featurisation.

The alignment uses compound structure as one of four views: 2,048-bit ECFP4
fingerprints for 8,523 compounds. This module converts SMILES strings into
fixed-length fingerprints without making the core package depend on RDKit: the
Morgan path (radius 2, 2,048 bits) is used when RDKit is importable, otherwise
a documented character n-gram fallback keeps the pipeline runnable (e.g. for
tests and toy demos).

For publication-scale runs install the ``chem`` extra::

    pip install -e ".[chem]"
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class FingerprintConfig:
    n_bits: int = 2048
    radius: int = 2
    use_morgan: bool = True


def _morgan_fingerprints(smiles: Sequence[str], cfg: FingerprintConfig) -> np.ndarray | None:
    try:  # pragma: no cover - exercised only when RDKit is installed
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except Exception:
        return None

    rows = np.zeros((len(smiles), cfg.n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, cfg.radius, nBits=cfg.n_bits)
        rows[i] = np.asarray(fp, dtype=np.float32)
    return rows


def _ngram_fingerprints(smiles: Sequence[str], cfg: FingerprintConfig) -> np.ndarray:
    """Deterministic hashed character n-grams (fallback, not chemistry-aware)."""
    rows = np.zeros((len(smiles), cfg.n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles):
        for n in (2, 3, 4):
            for j in range(max(len(smi) - n + 1, 0)):
                gram = smi[j : j + n].encode("utf-8")
                h = int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), "little")
                rows[i, h % cfg.n_bits] += 1.0
        norm = np.linalg.norm(rows[i])
        if norm > 0:
            rows[i] /= norm
    return rows


def featurize_smiles(
    smiles: Sequence[str], cfg: FingerprintConfig | None = None
) -> tuple[np.ndarray, str]:
    """Return ``(features, backend)`` where backend is ``rdkit`` or ``ngram``."""
    cfg = cfg or FingerprintConfig()
    if cfg.use_morgan:
        feats = _morgan_fingerprints(smiles, cfg)
        if feats is not None:
            return feats, "rdkit"
    return _ngram_fingerprints(smiles, cfg), "ngram"


def aligned_modality_mask(
    structure: np.ndarray, transcriptome: np.ndarray | None
) -> np.ndarray:
    """Which drugs have both views; only these participate in alignment."""
    has_s = np.isfinite(structure).any(axis=1) & (np.abs(structure).sum(axis=1) > 0)
    if transcriptome is None:
        return has_s
    has_t = np.isfinite(transcriptome).any(axis=1) & (np.abs(transcriptome).sum(axis=1) > 0)
    return has_s & has_t
