"""Compact PTC (patient-derived tumour cell) bundle and its frozen train/validation/test splits.

The bundle ``data/ptc/ptc_inputs.npz`` holds the 313 (patient, drug) observations used
in the organoid / PTC transcriptional-response analysis (Fig. 6):

=============  ==============  ===========================================================
key            shape           meaning
=============  ==============  ===========================================================
``Y``          313 x 978       perturbed expression, log2(x + 1)
``C_unq``      26 x 978        control (untreated) expression per patient, log2(x + 1)
``Ec_unq``     26 x 1280       frozen UCE-LoRA embedding of each patient's control sample
``Ed512``      39 x 512        structure-only drug vector
``Ed128``      39 x 128        aligned structure + perturbation drug token
``patient``    313             row -> patient index
``drug``       313             row -> drug index
``patients``   26              patient names (cohort-prefixed)
``drugs``      39              drug names
``genes``      978             ordered L1000 landmark gene names
=============  ==============  ===========================================================

Composition: LUAD 3 cell lines x 39 drugs = 117 rows; BLCA 3 x 39 = 117; TNBC 20 patients
x 4 drugs (one paclitaxel row missing) = 79; total 313.  The aligned token is 128-d and
the structure-only vector 512-d; both are fixed inputs to the perturbation head.

Splits
------
20 random 20% hold-outs of the 313 (patient, drug) rows.  For split ``s`` the RNG is
``numpy.random.RandomState(1000 + s)``; a draw is rejected and redrawn if any drug loses
all of its rows from training or any patient keeps fewer than two training rows.  The
accepted splits (225 train / 25 validation / 63 test rows) are stored in
``data/ptc/splits.json`` and can be regenerated exactly with :func:`regenerate_splits`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PTC_N_PATIENTS = 26
PTC_N_DRUGS = 39
PTC_N_ROWS = 313
PTC_N_GENES = 978
PTC_CELL_STATE_DIM = 1280
PTC_DRUG_TOKEN_DIM = 128
PTC_STRUCTURE_VEC_DIM = 512
PTC_SPLIT_SEED0 = 1000


def default_ptc_dir() -> Path:
    """Directory holding ``ptc_inputs.npz`` and ``splits.json``."""
    env = os.environ.get("C2P_PTC_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data" / "ptc"
        if (candidate / "ptc_inputs.npz").exists():
            return candidate
    return Path.cwd() / "data" / "ptc"


@dataclass
class PTCBundle:
    """Row-aligned view of the 313 PTC observations plus the per-entity inputs."""

    Y: np.ndarray                 # (313, 978) perturbed expression, log2
    C_unq: np.ndarray             # (26, 978) control expression per patient, log2
    Ec_unq: np.ndarray            # (26, 1280) control UCE-LoRA cell embeddings
    Ed512: np.ndarray             # (39, 512) structure-only drug vectors
    Ed128: np.ndarray             # (39, 128) aligned drug tokens
    patient: np.ndarray           # (313,) patient index
    drug: np.ndarray              # (313,) drug index
    patients: list[str]
    drugs: list[str]
    genes: list[str]

    # ---- row-aligned convenience arrays -------------------------------- #
    @property
    def n_rows(self) -> int:
        return int(len(self.patient))

    @property
    def control(self) -> np.ndarray:
        """(313, 978) control expression of each row's patient."""
        return self.C_unq[self.patient]

    @property
    def delta(self) -> np.ndarray:
        """(313, 978) observed change Δ = Y − C."""
        return self.Y - self.control

    @property
    def cell_state(self) -> np.ndarray:
        """(313, 1280) frozen control embedding of each row's patient."""
        return self.Ec_unq[self.patient]

    @property
    def drug_token(self) -> np.ndarray:
        """(313, 128) aligned drug token of each row's drug."""
        return self.Ed128[self.drug]

    @property
    def drug_structure(self) -> np.ndarray:
        """(313, 512) structure-only drug vector of each row's drug."""
        return self.Ed512[self.drug]

    def summary(self) -> dict:
        cohorts: dict[str, int] = {}
        for p in self.patients:
            cohorts[p.split(":")[0]] = cohorts.get(p.split(":")[0], 0) + 1
        return {
            "n_rows": self.n_rows,
            "n_patients": len(self.patients),
            "n_drugs": len(self.drugs),
            "n_genes": len(self.genes),
            "patients_per_cohort": cohorts,
        }


def load_ptc_bundle(path: str | os.PathLike[str] | None = None) -> PTCBundle:
    """Load ``ptc_inputs.npz`` (default: the copy in ``data/ptc/``)."""
    path = Path(path) if path is not None else default_ptc_dir() / "ptc_inputs.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"PTC bundle not found at {path}. It ships with the repository under data/ptc/ "
            "(or set C2P_PTC_DIR to a directory containing ptc_inputs.npz)."
        )
    z = np.load(path, allow_pickle=True)
    return PTCBundle(
        Y=z["Y"].astype(np.float32),
        C_unq=z["C_unq"].astype(np.float32),
        Ec_unq=z["Ec_unq"].astype(np.float32),
        Ed512=z["Ed512"].astype(np.float32),
        Ed128=z["Ed128"].astype(np.float32),
        patient=z["patient"].astype(np.int64),
        drug=z["drug"].astype(np.int64),
        patients=[str(x) for x in z["patients"]],
        drugs=[str(x) for x in z["drugs"]],
        genes=[str(x) for x in z["genes"]],
    )


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def draw_split(
    patient: np.ndarray,
    drug: np.ndarray,
    rng: np.random.RandomState,
    test_frac: float = 0.20,
    val_frac: float = 0.10,
    min_train_per_patient: int = 2,
    max_try: int = 5000,
) -> dict[str, list[int]]:
    """Draw one random 20% row hold-out with the study's rejection rules.

    Rejected and redrawn if any drug would lose all of its rows from training
    (every drug keeps at least one training row) or any patient would keep fewer
    than ``min_train_per_patient`` training rows (the patient-centred readout
    needs each patient's own training mean).
    """
    n = len(patient)
    n_test = max(8, int(round(n * test_frac)))
    per_drug: dict[int, list[int]] = {}
    per_pat: dict[int, list[int]] = {}
    for i, (c, d) in enumerate(zip(patient.tolist(), drug.tolist())):
        per_drug.setdefault(d, []).append(i)
        per_pat.setdefault(c, []).append(i)

    for _ in range(max_try):
        test = set(rng.choice(n, size=n_test, replace=False).tolist())
        if any(all(i in test for i in idxs) for idxs in per_drug.values()):
            continue
        rest = [i for i in range(n) if i not in test]
        n_val = max(4, int(round(len(rest) * val_frac)))
        val = set(rng.choice(rest, size=n_val, replace=False).tolist())
        train = [i for i in rest if i not in val]
        tr_set = set(train)
        if any(not any(i in tr_set for i in idxs) for idxs in per_drug.values()):
            continue
        if any(sum(1 for i in idxs if i in tr_set) < min_train_per_patient
               for idxs in per_pat.values()):
            continue
        return {"train": sorted(train), "valid": sorted(val), "test": sorted(test)}
    raise RuntimeError("could not draw a valid split")


def regenerate_splits(
    patient: np.ndarray, drug: np.ndarray, n_splits: int = 20, seed0: int = PTC_SPLIT_SEED0
) -> list[dict[str, list[int]]]:
    """Deterministically rebuild splits ``0..n_splits-1`` (RNG ``RandomState(seed0 + s)``)."""
    return [
        draw_split(np.asarray(patient), np.asarray(drug), np.random.RandomState(seed0 + s))
        for s in range(n_splits)
    ]


def load_splits(
    n_splits: int = 20,
    path: str | os.PathLike[str] | None = None,
    bundle: PTCBundle | None = None,
) -> list[dict[str, list[int]]]:
    """Load the frozen splits; fall back to regenerating them from the seed rule."""
    path = Path(path) if path is not None else default_ptc_dir() / "splits.json"
    if path.exists():
        import json

        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        splits = data.get("splits", data)
        return [
            {"train": list(s["train"]), "valid": list(s.get("valid", s.get("val"))), "test": list(s["test"])}
            for s in splits[:n_splits]
        ]
    if bundle is None:
        bundle = load_ptc_bundle()
    return regenerate_splits(bundle.patient, bundle.drug, n_splits=n_splits)
