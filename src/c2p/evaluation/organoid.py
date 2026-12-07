"""Organoid / PTC transcriptional-response evaluation (Figure 5).

Design reproduced from the analysis:

* 20 random 20% holdouts of (patient, drug) rows; from the remaining rows, 10%
  form the validation split. Each drug keeps >= 1 training row and each patient
  >= 2, so a three-row patient still has a usable mean.
* The model outputs 978-d absolute expression on the log2 scale; the predicted
  change is Δ = prediction − the patient's control.
* Before scoring, both sides are **patient-centred**: each row has its patient's
  mean response subtracted, computed over that patient's *training* rows only.
  The predicted side uses the model's own predictions, never the observed mean.
  A drug-blind model that emits the same profile for every drug of a patient
  therefore yields an all-zero score and cannot gain from patient identity.
* Per gene, Pearson correlation is computed on the held-out rows and averaged
  across splits; significance uses a sign-flip permutation test over splits with
  Benjamini–Hochberg control, and MSE is reported as an effect size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..metrics import benjamini_hochberg, pearson_per_column
from ..models.organoid import PerturbationDims, SlidingWindowPerturbationModel  # noqa: F401


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
@dataclass
class SplitSpec:
    """Random (patient, drug) row holdouts.

    Defaults target 313 observations: 225 training / 25 validation / 63 test rows.
    """

    n_splits: int = 20
    test_fraction: float = 0.2
    valid_fraction: float = 0.1
    min_train_per_drug: int = 1
    min_train_per_patient: int = 2
    seed: int = 0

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


def make_splits(
    patient_ids: np.ndarray,
    drug_ids: np.ndarray,
    spec: SplitSpec | None = None,
) -> list[dict[str, np.ndarray]]:
    """Return ``{'train', 'valid', 'test'}`` index arrays for each split.

    Patients and drugs may appear in training and test simultaneously: the
    setting is completion of unseen (patient, drug) cells for seen patients and
    seen drugs, not extrapolation to new drugs or new patients.
    """
    spec = spec or SplitSpec()
    patient_ids = np.asarray(patient_ids)
    drug_ids = np.asarray(drug_ids)
    n = len(patient_ids)
    rng = np.random.default_rng(spec.seed)
    keys = [patient_ids, drug_ids]
    minimums = [spec.min_train_per_patient, spec.min_train_per_drug]
    splits: list[dict[str, np.ndarray]] = []

    for _ in range(spec.n_splits):
        for _attempt in range(1000):
            test = rng.random(n) < spec.test_fraction
            if test.sum() == 0:
                continue
            remaining = np.where(~test)[0]
            n_valid = int(round(len(remaining) * spec.valid_fraction))
            valid = rng.choice(remaining, size=n_valid, replace=False)
            train = np.setdiff1d(remaining, valid)
            if _meets_minimums(train, keys, minimums):
                splits.append(
                    {
                        "train": np.sort(train),
                        "valid": np.sort(valid),
                        "test": np.sort(np.where(test)[0]),
                    }
                )
                break
        else:
            raise RuntimeError(
                "Could not draw a split meeting the minimum training rows per patient "
                "and drug; relax SplitSpec.min_train_per_* or lower test_fraction."
            )
    return splits


# --------------------------------------------------------------------------- #
# Patient centring
# --------------------------------------------------------------------------- #
def patient_centred_scores(
    predicted_delta: np.ndarray,
    observed_delta: np.ndarray,
    patient_ids: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract each patient's mean *training* response from both sides.

    ``predicted_delta`` and ``observed_delta`` are (n_rows, n_genes). The offset
    for patient *c* is the mean over rows of *c* that are in ``train_idx``.
    """
    predicted = np.array(predicted_delta, dtype=np.float64, copy=True)
    observed = np.array(observed_delta, dtype=np.float64, copy=True)
    for patient in np.unique(patient_ids):
        rows = np.where(patient_ids == patient)[0]
        train_rows = np.intersect1d(rows, train_idx)
        if len(train_rows) == 0:
            continue
        predicted[rows] -= predicted[train_rows].mean(axis=0, keepdims=True)
        observed[rows] -= observed[train_rows].mean(axis=0, keepdims=True)
    return predicted, observed


# --------------------------------------------------------------------------- #
# Per-gene statistics
# --------------------------------------------------------------------------- #
@dataclass
class GeneTestResult:
    gene_names: list[str]
    corr_aligned: np.ndarray
    corr_structure: np.ndarray
    split_differences: np.ndarray   # (n_splits, n_genes)
    mse_aligned: np.ndarray
    mse_structure: np.ndarray

    @property
    def diff(self) -> np.ndarray:
        return self.corr_aligned - self.corr_structure

    def summary(self) -> dict:
        return {
            "n_genes": len(self.gene_names),
            "median_corr_aligned": float(np.nanmedian(self.corr_aligned)),
            "median_corr_structure": float(np.nanmedian(self.corr_structure)),
            "mean_paired_diff": float(np.nanmean(self.diff)),
            "n_genes_favouring_aligned": int(np.sum(self.diff > 0)),
        }


def evaluate_splits(
    run_split,
    patient_ids: np.ndarray,
    drug_ids: np.ndarray,
    gene_names: list[str],
    spec: SplitSpec | None = None,
) -> GeneTestResult:
    """Run every split and aggregate per-gene correlation.

    ``run_split(test_idx, train_idx, arm)`` returns ``(pred_delta, obs_delta)``
    for the test rows of one arm, with shape ``(n_test, n_genes)``. Keeping the
    model call behind a callback lets the same harness score any architecture and
    keeps the statistics independent of the training code.
    """
    spec = spec or SplitSpec()
    splits = make_splits(patient_ids, drug_ids, spec)
    corr_a, corr_b, mse_a, mse_b = [], [], [], []

    for split in splits:
        test = split["test"]
        pred_a, obs = run_split(test, split["train"], arm="aligned")
        pred_b, _ = run_split(test, split["train"], arm="structure")
        obs = np.asarray(obs, dtype=np.float64)
        p_a, t_a = patient_centred_scores(pred_a, obs, patient_ids[test], split["train"])
        p_b, t_b = patient_centred_scores(pred_b, obs, patient_ids[test], split["train"])
        corr_a.append(pearson_per_column(p_a, t_a))
        corr_b.append(pearson_per_column(p_b, t_b))
        mse_a.append(np.mean((p_a - t_a) ** 2, axis=0))
        mse_b.append(np.mean((p_b - t_b) ** 2, axis=0))

    stack_a, stack_b = np.stack(corr_a), np.stack(corr_b)
    return GeneTestResult(
        gene_names=list(gene_names),
        corr_aligned=np.nanmean(stack_a, axis=0),
        corr_structure=np.nanmean(stack_b, axis=0),
        split_differences=stack_a - stack_b,
        mse_aligned=np.nanmean(np.stack(mse_a), axis=0),
        mse_structure=np.nanmean(np.stack(mse_b), axis=0),
    )


def sign_flip_gene_tests(
    result: GeneTestResult,
    seed_threshold: float = 0.0497,
    n_perm: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Figure 5b-c: per-gene significance against seed variation.

    For each gene the observed mean paired difference across splits is compared
    with a null built by randomly flipping the sign of each split-level
    deviation — a paired test that keeps the training-seed structure. A gene
    counts only if it passes the FDR threshold *and* exceeds the empirical
    same-representation seed-variation threshold.
    """
    sd = np.asarray(result.split_differences, dtype=np.float64)
    diff = result.diff
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, sd.shape[0]))
    null = signs @ sd / sd.shape[0]                 # (n_perm, n_genes)
    abs_obs = np.abs(diff)
    abs_null = np.abs(null)
    pvals = ((abs_null >= abs_obs[None, :]).sum(axis=0) + 1) / (n_perm + 1)
    qvals = benjamini_hochberg(pvals)
    favours_aligned = (qvals < alpha) & (diff > seed_threshold)
    favours_structure = (qvals < alpha) & (diff < -seed_threshold)
    return {
        "diff": diff,
        "pvalues": pvals,
        "qvalues": qvals,
        "favours_aligned": favours_aligned,
        "favours_structure": favours_structure,
        "n_favours_aligned": int(favours_aligned.sum()),
        "n_favours_structure": int(favours_structure.sum()),
        "seed_threshold": seed_threshold,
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
