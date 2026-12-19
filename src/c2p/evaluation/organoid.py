"""Organoid / PTC transcriptional-response evaluation (Figure 6).

Protocol
--------
* 20 random 20% hold-outs of the 313 (patient, drug) rows (225 train / 25 validation
  / 63 test); a draw is rejected if a drug loses all training rows or a patient
  keeps fewer than two.
* Each split trains two arms through the **same** perturbation head: a
  structure-only drug vector versus the aligned structure ⊕ perturbation token.
  A third arm (the structure arm trained with a second initialisation seed)
  provides the empirical seed-noise floor.
* The model outputs 978-d absolute expression on the log2 scale; the predicted
  change is ``pred_delta = prediction − control``.
* Two per-gene readouts, Pearson r over the held-out rows:

  ``raw``
      ``pred_delta`` against ``Δ = Y − C``.
  ``patient-centred`` (primary)
      both sides have each patient's mean response subtracted, computed over
      that patient's *training* rows only.  The predicted side uses the model's
      own predictions, never the observed mean, so a drug-blind model that emits
      one profile per patient scores zero.

* Statistics: ``Δr(g) = mean_s [r_aligned,s(g) − r_structure,s(g)]``; a two-sided
  sign-flip permutation test over the splits (10,000 sign vectors), Benjamini–
  Hochberg FDR across genes, and the seed-noise floor (95th percentile of
  ``|Δr_noise|`` from the second-seed structure arm).  A gene counts as better
  under the aligned representation only if ``Δr > floor`` and ``q < 0.05``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..metrics import benjamini_hochberg, pearson_per_column
from ..models.organoid import PerturbationDims, SlidingWindowPerturbationModel  # noqa: F401

READOUTS = ("ctr", "raw")


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
@dataclass
class SplitSpec:
    """Random (patient, drug) row holdouts.

    Defaults target 313 observations: 225 training / 25 validation / 63 test rows,
    drawn with ``numpy.random.RandomState(1000 + s)`` for split ``s``.
    """

    n_splits: int = 20
    test_fraction: float = 0.2
    valid_fraction: float = 0.1
    min_train_per_drug: int = 1
    min_train_per_patient: int = 2
    seed: int = 1000

    def __post_init__(self) -> None:
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must be in (0, 1)")
        if not 0.0 <= self.valid_fraction < 1.0 - self.test_fraction:
            raise ValueError("valid_fraction leaves no training rows")


def _meets_minimums(train: np.ndarray, keys: list[np.ndarray], minimums: list[int]) -> bool:
    for key, minimum in zip(keys, minimums):
        present = np.unique(key)
        counts = np.bincount(key[train], minlength=int(key.max()) + 1)
        if (counts[present] < minimum).any():
            return False
    return True


def _draw_one(
    patient_ids: np.ndarray,
    drug_ids: np.ndarray,
    rng: np.random.RandomState,
    test_fraction: float,
    valid_fraction: float,
    min_train_per_patient: int,
    min_train_per_drug: int,
    max_try: int = 5000,
) -> dict[str, np.ndarray]:
    n = len(patient_ids)
    n_test = max(8, int(round(n * test_fraction)))
    per_drug: dict[int, list[int]] = {}
    per_pat: dict[int, list[int]] = {}
    for i, (c, d) in enumerate(zip(patient_ids.tolist(), drug_ids.tolist())):
        per_drug.setdefault(d, []).append(i)
        per_pat.setdefault(c, []).append(i)
    for _ in range(max_try):
        test = set(rng.choice(n, size=n_test, replace=False).tolist())
        if any(all(i in test for i in idxs) for idxs in per_drug.values()):
            continue
        rest = [i for i in range(n) if i not in test]
        n_val = max(4, int(round(len(rest) * valid_fraction)))
        valid = set(rng.choice(rest, size=n_val, replace=False).tolist())
        train = [i for i in rest if i not in valid]
        tr = set(train)
        if any(sum(1 for i in idxs if i in tr) < min_train_per_drug for idxs in per_drug.values()):
            continue
        if any(sum(1 for i in idxs if i in tr) < min_train_per_patient for idxs in per_pat.values()):
            continue
        return {
            "train": np.array(sorted(train)),
            "valid": np.array(sorted(valid)),
            "test": np.array(sorted(test)),
        }
    raise RuntimeError("could not draw a split meeting the training-row minima")


def make_splits(
    patient_ids: np.ndarray,
    drug_ids: np.ndarray,
    spec: SplitSpec | None = None,
) -> list[dict[str, np.ndarray]]:
    """Return ``{'train', 'valid', 'test'}`` index arrays for each split.

    Patients and drugs may appear in training and test simultaneously: the
    setting is completion of unseen (patient, drug) cells for seen patients and
    seen drugs, not extrapolation to new drugs or new patients.  Split ``s`` uses
    ``RandomState(spec.seed + s)``.
    """
    spec = spec or SplitSpec()
    patient_ids = np.asarray(patient_ids)
    drug_ids = np.asarray(drug_ids)
    return [
        _draw_one(
            patient_ids, drug_ids, np.random.RandomState(spec.seed + s),
            spec.test_fraction, spec.valid_fraction,
            spec.min_train_per_patient, spec.min_train_per_drug,
        )
        for s in range(spec.n_splits)
    ]


# --------------------------------------------------------------------------- #
# Patient centring
# --------------------------------------------------------------------------- #
def patient_offsets(values: np.ndarray, patient_ids: np.ndarray, train_idx: np.ndarray) -> dict[int, np.ndarray]:
    """Per-patient mean of ``values`` over that patient's rows in ``train_idx``."""
    return {
        int(p): values[train_idx[patient_ids[train_idx] == p]].mean(axis=0)
        for p in np.unique(patient_ids[train_idx])
    }


def patient_centred_scores(
    predicted_delta: np.ndarray,
    observed_delta: np.ndarray,
    patient_ids: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract each patient's mean *training* response from both sides.

    ``predicted_delta`` and ``observed_delta`` are full-length (n_rows, n_genes)
    arrays indexed by the same rows as ``patient_ids``; ``train_idx`` are row
    indices into those arrays.  The offset for patient *c* is the mean over rows
    of *c* that are in ``train_idx`` and is applied to every row of *c*.  A
    patient with no training rows is left unchanged.
    """
    predicted = np.array(predicted_delta, dtype=np.float64, copy=True)
    observed = np.array(observed_delta, dtype=np.float64, copy=True)
    offsets_p = patient_offsets(predicted, patient_ids, train_idx)
    offsets_o = patient_offsets(observed, patient_ids, train_idx)
    for p, off in offsets_p.items():
        rows = patient_ids == p
        predicted[rows] -= off
        observed[rows] -= offsets_o[p]
    return predicted, observed


# --------------------------------------------------------------------------- #
# Per-split, per-gene metrics
# --------------------------------------------------------------------------- #
@dataclass
class ArmMetrics:
    """Per-split, per-gene metrics for one arm (rows = splits, cols = genes)."""

    r_ctr: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    r_raw: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    mse_ctr: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    mse_raw: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))


def split_gene_metrics(
    pred_all: np.ndarray,
    bundle,
    split: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Per-gene r and MSE for one split and one arm from predictions on all rows.

    ``pred_all`` is (n_rows, n_genes) absolute predicted expression (log2).
    Returns ``{'r_ctr', 'r_raw', 'mse_ctr', 'mse_raw'}`` arrays of length n_genes.
    """
    patient = np.asarray(bundle.patient)
    control = bundle.control
    observed_delta = bundle.Y - control
    predicted_delta = np.asarray(pred_all, dtype=np.float64) - control
    train_idx, test_idx = np.asarray(split["train"]), np.asarray(split["test"])

    p_ctr, t_ctr = patient_centred_scores(predicted_delta, observed_delta, patient, train_idx)
    out = {}
    for name, p, t in (
        ("raw", predicted_delta[test_idx], observed_delta[test_idx]),
        ("ctr", p_ctr[test_idx], t_ctr[test_idx]),
    ):
        out[f"r_{name}"] = pearson_per_column(p, t)
        out[f"mse_{name}"] = np.mean((p - t) ** 2, axis=0)
    return out


def stack_arm_metrics(per_split: list[dict[str, np.ndarray]]) -> ArmMetrics:
    return ArmMetrics(
        r_ctr=np.stack([m["r_ctr"] for m in per_split]),
        r_raw=np.stack([m["r_raw"] for m in per_split]),
        mse_ctr=np.stack([m["mse_ctr"] for m in per_split]),
        mse_raw=np.stack([m["mse_raw"] for m in per_split]),
    )


# --------------------------------------------------------------------------- #
# Gene-level statistics
# --------------------------------------------------------------------------- #
@dataclass
class GeneTestResult:
    gene_names: list[str]
    corr_aligned: np.ndarray
    corr_structure: np.ndarray
    split_differences: np.ndarray   # (n_splits, n_genes)
    mse_aligned: np.ndarray
    mse_structure: np.ndarray
    noise_floor: float = 0.0
    pvalues: np.ndarray | None = None
    qvalues: np.ndarray | None = None
    noise_delta_r: np.ndarray | None = None

    @property
    def diff(self) -> np.ndarray:
        return self.corr_aligned - self.corr_structure

    @property
    def favours_aligned(self) -> np.ndarray:
        return (self.diff > self.noise_floor) & (self.qvalues < 0.05)

    @property
    def favours_structure(self) -> np.ndarray:
        return (self.diff < -self.noise_floor) & (self.qvalues < 0.05)

    def summary(self) -> dict:
        n_align = int(self.favours_aligned.sum())
        n_struct = int(self.favours_structure.sum())
        diff = self.diff
        better = self.favours_aligned
        return {
            "n_genes": len(self.gene_names),
            "noise_floor": float(self.noise_floor),
            # r of the aligned vs structure arm, gene by gene: did r increase or decrease
            "n_genes_increased": int(np.sum(diff > 0)),
            "n_genes_decreased": int(np.sum(diff < 0)),
            "n_genes_unchanged": int(np.sum(diff == 0)),
            "n_genes_favouring_aligned": int(np.sum(diff > 0)),
            # significant: |Δr| above the seed-noise floor and BH q < 0.05
            "n_sig_increased": n_align,
            "n_sig_decreased": n_struct,
            "n_favours_aligned": n_align,
            "n_favours_structure": n_struct,
            "median_corr_aligned": float(np.nanmedian(self.corr_aligned)),
            "median_corr_structure": float(np.nanmedian(self.corr_structure)),
            "mean_paired_diff": float(np.nanmean(diff)),
            "median_paired_diff": float(np.nanmedian(diff)),
            "median_corr_aligned_on_better": float(np.nanmedian(self.corr_aligned[better])) if n_align else None,
            "median_corr_structure_on_better": float(np.nanmedian(self.corr_structure[better])) if n_align else None,
            "mean_delta_mse": float(np.nanmean(self.mse_structure - self.mse_aligned)),
        }

    def per_gene_table(self) -> list[dict]:
        rows = []
        for g, name in enumerate(self.gene_names):
            if self.favours_aligned[g]:
                fav = "aligned"
            elif self.favours_structure[g]:
                fav = "structure"
            else:
                fav = "ns"
            rows.append(
                {
                    "gene": name,
                    "r_structure": float(self.corr_structure[g]),
                    "r_aligned": float(self.corr_aligned[g]),
                    "delta_r": float(self.diff[g]),
                    "p_permutation": float(self.pvalues[g]),
                    "q_BH": float(self.qvalues[g]),
                    "mse_structure": float(self.mse_structure[g]),
                    "mse_aligned": float(self.mse_aligned[g]),
                    "delta_mse": float(self.mse_structure[g] - self.mse_aligned[g]),
                    "noise_floor": float(self.noise_floor),
                    "beats_noise_floor": bool(abs(self.diff[g]) > self.noise_floor),
                    "favours": fav,
                }
            )
        rows.sort(key=lambda r: -r["delta_r"])
        return rows


def sign_flip_pvalues(differences: np.ndarray, n_perm: int = 10_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided sign-flip permutation test per column of a (n_splits, n_genes) matrix.

    Each column's mean difference is compared with the null obtained by randomly
    flipping the sign of each split-level difference: ``p = (1 + #{|null| >= |obs|}) / (1 + n_perm)``.
    Returns ``(observed_mean, pvalues)``.
    """
    diffs = np.nan_to_num(np.asarray(differences, dtype=np.float64))
    n = diffs.shape[0]
    rng = np.random.RandomState(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    obs = diffs.mean(axis=0)
    null = (signs @ diffs) / n
    p = (1 + (np.abs(null) >= np.abs(obs)).sum(axis=0)) / (1 + n_perm)
    return obs, p


def noise_floor_from(
    noise_r: np.ndarray, base_r: np.ndarray, n_perm: int = 10_000, seed: int = 0
) -> tuple[float, np.ndarray]:
    """Seed-noise floor: 95th percentile of ``|Δr|`` between two seeds of one arm."""
    noise_delta, _ = sign_flip_pvalues(noise_r - base_r, n_perm=n_perm, seed=seed)
    return float(np.nanpercentile(np.abs(noise_delta), 95)), noise_delta


def gene_contrast(
    aligned: ArmMetrics,
    structure: ArmMetrics,
    genes: list[str],
    readout: str = "ctr",
    noise_arm: ArmMetrics | None = None,
    noise_floor: float | None = None,
    n_perm: int = 10_000,
    seed: int = 0,
) -> GeneTestResult:
    """Aligned-minus-structure per-gene contrast for one readout.

    ``readout`` is ``'ctr'`` (patient-centred, primary) or ``'raw'``.
    ``noise_floor`` is measured from a second-seed structure arm via
    :func:`noise_floor_from` when not supplied.
    """
    if readout not in READOUTS:
        raise ValueError(f"readout must be one of {READOUTS}")
    r_a = getattr(aligned, f"r_{readout}")
    r_s = getattr(structure, f"r_{readout}")
    mse_a = np.nanmean(getattr(aligned, f"mse_{readout}"), axis=0)
    mse_s = np.nanmean(getattr(structure, f"mse_{readout}"), axis=0)
    diff_matrix = r_a - r_s
    diff, pvals = sign_flip_pvalues(diff_matrix, n_perm=n_perm, seed=seed)
    qvals = benjamini_hochberg(pvals)
    noise_delta = None
    if noise_floor is None:
        if noise_arm is None:
            raise ValueError("provide noise_floor or noise_arm")
        noise_floor, noise_delta = noise_floor_from(
            getattr(noise_arm, f"r_{readout}"), r_s, n_perm=n_perm, seed=seed
        )
    return GeneTestResult(
        gene_names=list(genes),
        corr_aligned=np.nanmean(r_a, axis=0),
        corr_structure=np.nanmean(r_s, axis=0),
        split_differences=diff_matrix,
        mse_aligned=mse_a,
        mse_structure=mse_s,
        noise_floor=float(noise_floor),
        pvalues=pvals,
        qvalues=qvals,
        noise_delta_r=noise_delta,
    )


def sign_flip_gene_tests(
    result: GeneTestResult,
    seed_threshold: float | None = None,
    n_perm: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Per-gene significance for a :class:`GeneTestResult`.

    Recomputes the sign-flip p-values and BH q-values from
    ``result.split_differences`` and applies the noise floor.  Returns a dict
    with the masks and counts.
    """
    diff, pvals = sign_flip_pvalues(result.split_differences, n_perm=n_perm, seed=seed)
    qvals = benjamini_hochberg(pvals)
    floor = result.noise_floor if seed_threshold is None else seed_threshold
    favours_aligned = (qvals < alpha) & (diff > floor)
    favours_structure = (qvals < alpha) & (diff < -floor)
    return {
        "diff": diff,
        "pvalues": pvals,
        "qvalues": qvals,
        "favours_aligned": favours_aligned,
        "favours_structure": favours_structure,
        "n_favours_aligned": int(favours_aligned.sum()),
        "n_favours_structure": int(favours_structure.sum()),
        "seed_threshold": floor,
        "mse_aligned": result.mse_aligned,
        "mse_structure": result.mse_structure,
    }


def top_genes(result: GeneTestResult, n: int = 14) -> list[dict]:
    """Genes with the largest positive difference in correlation."""
    order = np.argsort(-np.nan_to_num(result.diff, nan=-np.inf))[:n]
    return [
        {
            "gene": result.gene_names[i],
            "delta_correlation": float(result.diff[i]),
            "corr_aligned": float(result.corr_aligned[i]),
            "corr_structure": float(result.corr_structure[i]),
        }
        for i in order
    ]


# --------------------------------------------------------------------------- #
# Whole-protocol orchestration
# --------------------------------------------------------------------------- #
@dataclass
class PTCAnalysisResult:
    genes: list[str]
    primary: GeneTestResult        # patient-centred
    raw: GeneTestResult            # raw change (secondary)
    arms_metrics: dict[str, ArmMetrics]

    def summary(self) -> dict:
        return {
            "primary": {"readout": "patient-centred", **self.primary.summary()},
            "secondary": {"readout": "raw", **self.raw.summary()},
            "n_splits": int(self.primary.split_differences.shape[0]),
        }


def run_ptc_protocol(
    bundle,
    splits: list[dict[str, np.ndarray]],
    train_and_predict,
    n_perm: int = 10_000,
    seed: int = 0,
    progress=None,
) -> PTCAnalysisResult:
    """Run every split and arm and return the gene-level analysis.

    ``train_and_predict(arm, seed, split)`` must return predictions on **all**
    rows for that arm/split: ``'structure'`` (seed 1), ``'aligned'`` (seed 1) and
    ``'structure_seed2'`` (seed 2026, the noise-floor arm).
    """
    per_arm: dict[str, list[dict[str, np.ndarray]]] = {
        "structure": [], "aligned": [], "structure_seed2": []
    }
    for s, split in enumerate(splits):
        for arm_key in ("structure", "aligned", "structure_seed2"):
            if progress:
                progress({"split": s, "arm": arm_key, "n_splits": len(splits)})
            pred = train_and_predict(arm_key, split)
            per_arm[arm_key].append(split_gene_metrics(pred, bundle, split))

    arms = {k: stack_arm_metrics(v) for k, v in per_arm.items()}
    genes = list(bundle.genes)
    primary = gene_contrast(
        arms["aligned"], arms["structure"], genes, readout="ctr",
        noise_arm=arms["structure_seed2"], n_perm=n_perm, seed=seed,
    )
    raw = gene_contrast(
        arms["aligned"], arms["structure"], genes, readout="raw",
        noise_arm=arms["structure_seed2"], n_perm=n_perm, seed=seed,
    )
    return PTCAnalysisResult(genes=genes, primary=primary, raw=raw, arms_metrics=arms)


# --------------------------------------------------------------------------- #
# Model capacity
# --------------------------------------------------------------------------- #
def parameter_table(dims: PerturbationDims | None = None) -> dict[str, int]:
    """Parameter counts by module, for the reported capacity breakdown."""
    dims = dims or PerturbationDims()
    model = SlidingWindowPerturbationModel(dims)

    def count(module) -> int:
        return sum(p.numel() for p in module.parameters())

    return {
        "drug_projection": count(model.drug_proj),
        "qkv_projection": count(model.query) + count(model.key) + count(model.value),
        "fusion": count(model.fusion),
        "decoder": count(model.decoder),
        "total": count(model),
    }
