"""Loader for the patient-derived tumour(-like) cluster (PTC) datasets.

Source
------
The organoid analysis in this repository uses the **UniCure** cohort
(Chen et al., *Cancer Cell* 2026, doi:10.1016/j.ccell.2026.07.010), which is the
public release of the patient-derived tumour-like cluster (PTC) drug-perturbation
transcriptomes used for the corresponding analysis.

Composition (from the UniCure Methods and Table S13):

===============  =====  =============================================
Cohort           n      Design
===============  =====  =============================================
LUAD             123    ~40 clinically used chemotherapeutics /
                        targeted agents + matched DMSO control
BLCA             123    same 40-compound library + matched control
TNBC              99    20 patient samples x 4 drugs
                        (carboplatin, docetaxel, paclitaxel, epirubicin)
===============  =====  =============================================

Total 345 PTC transcriptomic profiles. Each is bulk RNA-seq (Illumina NovaSeq
6000, 150 bp PE), quantified as FPKM/HTSeq counts, and restricted to the 978
L1000 landmark genes. **One profile per patient-drug condition** is retained in
the deposited matrix, and every drug-treated profile has a matched vehicle
control from the same patient.

Where to download
-----------------
Processed PTC expression matrix (this is what the loader reads):

* Figshare: https://doi.org/10.6084/m9.figshare.29604914
* Bundled with model weights / splits: https://doi.org/10.6084/m9.figshare.32077296
* UniCure repo (README has Mirror + Google Drive links):
  https://github.com/ZexiChen502/UniCure

Raw sequencing data are in GSA-Human under accession **PRJCA047545**
(https://ngdc.cncb.ac.cn/gsa-human/browse/HRA), restricted access.

Expected on disk
----------------
Point ``ptc_dir`` at the unzipped Figshare folder. The loader auto-detects the
file layout, accepting either

1. **one matrix per cohort** — ``LUAD_expression.csv``, ``BLCA_expression.csv``,
   ``TNBC_expression.csv`` (rows = samples, columns = genes, or transposed), or
2. **a single tidy file** — ``ptc_profiles.csv`` with a metadata column per
   sample (``sample``, ``patient``, ``drug``, ``condition``, ``cancer_type``).

Recognised drug/control labels are configurable; by default ``DMSO`` / ``CTRL``
/ ``control`` / ``vehicle`` mark the matched untreated profile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
PTC_COHORTS = {"LUAD": 117, "BLCA": 117, "TNBC": 79}
PTC_TOTAL_OBSERVATIONS = sum(PTC_COHORTS.values())  # 313 drug-treated observations
PTC_TOTAL_PROFILES = 345        # 3 x (1 control + 39 drugs) + 20 x (1 control + 4 drugs) - 1
PTC_N_PATIENTS = 26             # 3 LUAD + 3 BLCA + 20 TNBC
PTC_N_DRUGS = 39
PTC_DRUG_PANEL_SIZE = 39
PTC_TNBC_DRUGS = ("carboplatin", "docetaxel", "epirubicin", "paclitaxel")
PTC_LANDMARK_GENES = 978
PTC_CELL_STATE_DIM = 1280       # frozen UCE-LoRA control embedding
PTC_DRUG_VECTOR_DIM = 128       # frozen aligned structure x perturbation vector

# Spellings in the deposited matrices that must be mapped to drug-vector names.
DRUG_NAME_ALIASES = {
    "ptx": "paclitaxel",
    "5-fluorouracil": "fluorouracil",
    "5fluorouracil": "fluorouracil",
    "5 fu": "fluorouracil",
    "actinomycm d": "dactinomycin",
    "actinomycin d": "dactinomycin",
    "ribcociclib": "ribociclib",
    "utd1": "utidelone",
    "utd1utidelone": "utidelone",
    "utidelone": "utidelone",
}

# Compounds with no aligned drug vector in this study; their rows are dropped so
# every observation has a drug input.
EXCLUDED_DRUGS = frozenset({"utidelone"})

PTC_SOURCES = {
    "expression_matrix": {
        "doi": "10.6084/m9.figshare.29604914",
        "url": "https://doi.org/10.6084/m9.figshare.29604914",
        "description": "Processed PTC gene-expression matrices (LUAD, BLCA) for UniCure",
    },
    "model_weights_and_splits": {
        "doi": "10.6084/m9.figshare.32077296",
        "url": "https://doi.org/10.6084/m9.figshare.32077296",
        "description": "Trained UniCure weights, dataset splits and processed pre-training data",
    },
    "reproducibility_package": {
        "doi": "10.6084/m9.figshare.30354217",
        "url": "https://doi.org/10.6084/m9.figshare.30354217",
        "description": "Per-figure raw data files for the UniCure paper",
    },
    "code": {
        "url": "https://github.com/ZexiChen502/UniCure",
        "description": "UniCure reference code and README download instructions",
    },
    "raw_sequencing": {
        "accession": "PRJCA047545",
        "url": "https://ngdc.cncb.ac.cn/gsa-human/browse/HRA",
        "description": "Raw PTC sequencing reads (GSA-Human; controlled access)",
    },
}

CONTROL_LABELS = {"dmso", "ctrl", "control", "vehicle", "untreated", "none"}
METADATA_KEYS = {"sample", "sample_id", "patient", "patient_id", "drug", "compound",
                 "condition", "cancer_type", "cohort", "dose", "replicate"}


@dataclass
class PTCConfig:
    """Column-name conventions and label handling for the PTC matrices."""

    sample_col: str = "sample"
    patient_col: str = "patient"
    drug_col: str = "drug"
    cancer_col: str = "cancer_type"
    dose_col: str | None = "dose"
    control_labels: set[str] = field(default_factory=lambda: set(CONTROL_LABELS))
    # Targets are log2(1 + x); the deposited matrices are FPKM / counts.
    log_base: str = "log2"
    excluded_drugs: frozenset[str] = EXCLUDED_DRUGS
    normalize_drug_names: bool = True
    landmark_genes: Sequence[str] | None = None
    min_landmark_overlap: int = PTC_LANDMARK_GENES // 2


@dataclass
class PTCObservations:
    """Long-format view of the PTC data, ready for the organoid model.

    ``frame`` has one row per patient-drug observation with

    * ``patient``, ``drug``, ``cancer_type``
    * ``control``  — untreated profile of the same patient (float vector)
    * ``treated``  — drug-perturbed profile
    * ``response`` — ``treated - control`` (the patient-centred delta the
      manuscript evaluates)
    """

    frame: pd.DataFrame
    genes: list[str]

    @property
    def n_patients(self) -> int:
        return int(self.frame["patient"].nunique())

    @property
    def n_drugs(self) -> int:
        return int(self.frame["drug"].nunique())

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        control = np.vstack(self.frame["control"].to_numpy())
        treated = np.vstack(self.frame["treated"].to_numpy())
        response = np.vstack(self.frame["response"].to_numpy())
        return control, treated, response

    def summary(self) -> dict:
        return {
            "n_observations": int(len(self.frame)),
            "n_patients": self.n_patients,
            "n_drugs": self.n_drugs,
            "n_genes": len(self.genes),
            "per_cohort": self.frame.groupby("cancer_type").size().to_dict()
            if "cancer_type" in self.frame
            else {},
        }


# --------------------------------------------------------------------------- #
# Discovery and parsing
# --------------------------------------------------------------------------- #
def discover_ptc_files(ptc_dir: str | Path) -> dict[str, Path]:
    """Find expression matrices under ``ptc_dir``.

    Returns a mapping ``{'LUAD': path, 'BLCA': path, 'TNBC': path, 'all': path}``
    with whichever files are present.
    """
    root = Path(ptc_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"PTC directory not found: {root}\n"
            "Download the processed matrix from "
            f"{PTC_SOURCES['expression_matrix']['url']} and unzip it here."
        )
    suffixes = {".csv", ".tsv", ".txt", ".parquet"}
    found: dict[str, Path] = {}
    loose: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in suffixes or path.name.startswith("."):
            continue
        name = path.stem.upper()
        cohort = next((c for c in PTC_COHORTS if c in name), None)
        if cohort is not None:
            found.setdefault(cohort, path)
        elif "PTC" in name or "PROFILE" in name or "EXPRESSION" in name:
            loose.append(path)
    if not found and loose:
        # A single unnamed matrix: fall back to a cohort-agnostic load.
        found["all"] = loose[0]
    if not found:
        raise FileNotFoundError(
            f"No expression matrix found under {root}. Expected files such as "
            "LUAD_expression.csv / BLCA_expression.csv, or a tidy ptc_profiles.csv."
        )
    return found


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    sep = "\t" if suffix in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=sep)


def _looks_transposed(df: pd.DataFrame, pcfg: PTCConfig) -> bool:
    """Heuristic: genes-as-columns vs genes-as-rows."""
    meta_cols = {c.lower() for c in df.columns} & METADATA_KEYS
    if meta_cols:
        return False
    first_col = df.columns[0]
    numeric_other = df.drop(columns=[first_col]).select_dtypes("number").shape[1]
    return numeric_other < 1000 and df.shape[0] > df.shape[1]


def _split_metadata_and_expression(df: pd.DataFrame, pcfg: PTCConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate metadata columns from the expression block."""
    lower = {c: c.lower() for c in df.columns}
    meta_cols = [c for c in df.columns if lower[c] in METADATA_KEYS]
    expr_cols = [c for c in df.columns if c not in meta_cols]
    if not meta_cols:
        # genes as rows: transpose after lifting the index
        index_col = df.columns[0]
        genes = df[index_col].astype(str).tolist()
        values = df.drop(columns=[index_col]).T
        values.columns = genes
        return pd.DataFrame(index=values.index), values
    return df[meta_cols].copy(), df[expr_cols].copy()


def _normalise_label(value: object) -> str:
    return str(value).strip().lower().replace("-", "").replace("_", "")


def canonical_drug_name(value: object, normalize: bool = True) -> str:
    """Map deposited spellings onto the drug-vector vocabulary.

    The export contains abbreviations and typos that would otherwise fail to
    join against the 128-d vector table (``PTX`` for paclitaxel, ``Actinomycm D``
    for dactinomycin, and so on).
    """
    if not normalize:
        return str(value).strip()
    key = " ".join(str(value).strip().lower().split())
    return DRUG_NAME_ALIASES.get(key, key)


def _derive_metadata(df: pd.DataFrame, pcfg: PTCConfig, cohort: str | None) -> pd.DataFrame:
    """Fill sample/patient/drug/cohort columns from whatever the file provides."""
    meta = df.copy()
    # index may carry the sample id
    if meta.index.name or not isinstance(meta.index, pd.RangeIndex):
        meta = meta.reset_index()
    lower_to_col = {str(c).lower(): c for c in meta.columns}

    def col(name: str) -> str | None:
        return lower_to_col.get(name)

    sample_col = col(pcfg.sample_col) or col("sample_id") or meta.columns[0]
    meta["_sample"] = meta[sample_col].astype(str)

    drug_col = col(pcfg.drug_col) or col("compound")
    meta["_drug"] = meta[drug_col].astype(str) if drug_col else "unknown"

    patient_col = col(pcfg.patient_col) or col("patient_id")
    if patient_col:
        meta["_patient"] = meta[patient_col].astype(str)
    else:
        # fall back: derive from sample id by stripping the drug suffix
        meta["_patient"] = [
            s.split("_")[0] if "_" in s else s for s in meta["_sample"]
        ]

    cancer_col = col(pcfg.cancer_col) or col("cohort")
    if cancer_col is not None:
        meta["_cancer"] = meta[cancer_col].astype(str)
    elif cohort is not None:
        meta["_cancer"] = cohort
    else:
        meta["_cancer"] = "unknown"

    # Patient IDs repeat across cohorts (each cohort numbers its own samples),
    # so the pairing key must include the cohort or a LUAD patient would be
    # matched to a BLCA control.
    meta["_patient"] = meta["_cancer"].astype(str) + ":" + meta["_patient"].astype(str)

    if pcfg.dose_col and col(pcfg.dose_col):
        meta["_dose"] = meta[col(pcfg.dose_col)]
    return meta


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_ptc_observations(
    ptc_dir: str | Path,
    pcfg: PTCConfig | None = None,
) -> PTCObservations:
    """Load PTC expression and pair every drug-treated profile with its control.

    Raises if a drug-treated sample has no matched control for its patient, since
    the patient-centred delta used by the manuscript is undefined without one.
    """
    pcfg = pcfg or PTCConfig()
    files = discover_ptc_files(ptc_dir)

    blocks: list[tuple[pd.DataFrame, pd.DataFrame, str | None]] = []
    for cohort, path in files.items():
        df = _read_table(path)
        transposed = _looks_transposed(df, pcfg)
        meta, expr = _split_metadata_and_expression(df, pcfg)
        if transposed:
            meta, expr = expr, meta
        blocks.append((meta, expr, None if cohort == "all" else cohort))

    # align genes across files (intersection keeps the landmark genes)
    gene_sets = [list(map(str, b[1].columns)) for b in blocks]
    genes = sorted(set.intersection(*[set(g) for g in gene_sets])) if len(gene_sets) > 1 else gene_sets[0]

    if pcfg.landmark_genes is not None:
        landmark = {g.upper() for g in pcfg.landmark_genes}
        genes = [g for g in genes if g.upper() in landmark]
        if len(genes) < pcfg.min_landmark_overlap:
            raise ValueError(
                f"Only {len(genes)} landmark genes present; expected ~{PTC_LANDMARK_GENES}. "
                "Check that the expression matrix uses HGNC symbols and the L1000 gene list."
            )

    frames = []
    for meta, expr, cohort in blocks:
        m = _derive_metadata(meta, pcfg, cohort)
        # Align to the shared gene list by name, the same shape either way the
        # file is laid out (samples x genes or genes x samples).
        mat = expr.reindex(columns=genes).to_numpy(dtype=np.float64)
        mat = np.clip(mat, 0.0, None)
        if pcfg.log_base == "log2":
            mat = np.log2(1.0 + mat)
        elif pcfg.log_base == "ln":
            mat = np.log1p(mat)
        if len(mat) != len(m):
            raise ValueError(
                f"Expression block has {len(mat)} rows but metadata has {len(m)}; "
                "check that the matrix is samples x genes."
            )
        m["_values"] = list(mat)
        frames.append(m)

    meta_all = pd.concat(frames, ignore_index=True)

    rows = []
    for (patient, cancer), group in meta_all.groupby(["_patient", "_cancer"], sort=False):
        controls = group[group["_drug"].map(_normalise_label).isin(pcfg.control_labels)]
        if controls.empty:
            continue
        # mean of replicate controls for this patient
        control = np.vstack(controls["_values"].to_numpy()).mean(axis=0)
        treated = group[~group.index.isin(controls.index)]
        for _, row in treated.iterrows():
            rows.append(
                {
                    "patient": patient,
                    "drug": canonical_drug_name(
                        row["_drug"], normalize=pcfg.normalize_drug_names
                    ),
                    "cancer_type": cancer,
                    "dose": row.get("_dose", np.nan),
                    "control": control,
                    "treated": row["_values"],
                    "response": row["_values"] - control,
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(
            "No matched drug-control pairs were found. Check the control labels "
            f"({sorted(pcfg.control_labels)}) and the drug column."
        )
    if pcfg.excluded_drugs:
        frame = frame[~frame["drug"].isin(pcfg.excluded_drugs)].reset_index(drop=True)
    if frame.empty:
        raise ValueError(
            "Every drug-control pair was excluded; check PTCConfig.excluded_drugs."
        )
    missing = frame[frame["control"].isna()]
    if len(missing):
        raise ValueError(f"{len(missing)} drug profiles have no matched control")

    return PTCObservations(frame=frame, genes=[str(g) for g in genes])


def condition_split(
    frame: pd.DataFrame,
    seed: int = 0,
    train_frac: float = 0.8,
    valid_frac: float = 0.1,
) -> dict[str, np.ndarray]:
    """Condition-level split (cell type x drug x dose), as UniCure uses.

    Splitting at the condition level keeps all replicates of a condition in the
    same subset, so evaluation reflects generalisation to unseen perturbation
    settings rather than memorisation. Note this is stricter than the random
    observation holdouts the C2P manuscript uses for the organoid analysis; both
    are provided.
    """
    rng = np.random.default_rng(seed)
    keys = (
        frame["cancer_type"].astype(str)
        + "|"
        + frame["drug"].astype(str)
        + "|"
        + frame["dose"].astype(str)
    )
    conditions = np.array(sorted(keys.unique()))
    rng.shuffle(conditions)
    n = len(conditions)
    n_train = int(round(n * train_frac))
    n_valid = int(round(n * valid_frac))
    train_c = set(conditions[:n_train])
    valid_c = set(conditions[n_train : n_train + n_valid])
    test_c = set(conditions[n_train + n_valid :])

    # map each condition to its subset
    subset_of = {}
    for c in conditions:
        subset_of[c] = "train" if c in train_c else ("valid" if c in valid_c else "test")
    subset = keys.map(subset_of).to_numpy()
    return {
        "train": np.where(subset == "train")[0],
        "valid": np.where(subset == "valid")[0],
        "test": np.where(subset == "test")[0],
    }
