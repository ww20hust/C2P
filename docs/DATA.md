# Data guide

This repository ships **no patient-level data**. Everything below is either public or
access-controlled; this file lists exact sources, licences and the expected on-disk
format so the pipeline can be pointed at real data.

## 1. Drug-perturbation transcriptomes (public)

LINCS L1000, used for the 52,631 RNA-seq profiles of drug-treated cells.

| Resource | Access |
|---|---|
| CLUE Connectivity Map (query/bulk download) | <https://clue.io/> |
| GEO Phase I — GSE92742 | <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742> |
| GEO Phase II — GSE70138 | <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70138> |

Recommended files from each GEO series: the level-5 (z-scored, moderated z-score)
matrix restricted to the **978 landmark genes**, plus `GSE*_inst_info.txt`
(`pert_id`, `pert_iname`, `cell_id`, `pert_time`, `pert_dose`). Drug names used here are
the `pert_iname` with the paper's normalisation (lowercase, salt stripped).

Expected on disk (`configs/config.yaml → data.transcriptome`): an HDF5 file with

```
/genes        (978,)      landmark gene symbols
/drugs        (n_drugs,)  normalised drug names
/profiles/<drug>  (n_profiles_i, 978) float32, z-scored
```

`data/drug_names.txt` holds one drug name per line, in the same row order as
`data.structure`.

## 2. Molecular structures (mixed licence)

| Resource | Access | Notes |
|---|---|---|
| PubChem | <https://pubchem.ncbi.nlm.nih.gov/> (PUG-REST: `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/<name>/property/CanonicalSMILES/TXT`) | public |
| ChEMBL | <https://www.ebi.ac.uk/chembl/> | public, CC BY-SA 4.0 |
| DrugBank | <https://go.drugbank.com/releases/latest> | **academic licence required** |

Featurise SMILES with the helper:

```python
from c2p.data.structure import featurize_smiles, FingerprintConfig
X, backend = featurize_smiles(smiles, FingerprintConfig(n_bits=2048, radius=2))
```

`X` is `(n_drugs, 2048)` — save as `data/raw/drug_structure.npy`. Without RDKit
(`pip install -e ".[chem]"`) the module falls back to hashed character n-grams; that
fallback is for tests only, not for the reported results.

## 3. Mechanism-of-action annotations

Used for the alignment (656 MOA classes) and the neighbourhood-purity analysis
(Figs 2E, 3E–O).

- Primary: CLUE `pert_info` / `moa` fields from the L1000 metadata.
- Secondary: ChEMBL `target_dictionary` + `mechanism` tables, or DrugBank
  `targets → mechanism of action`.

Expected (`data.moa_labels`): TSV with header `drug\tmoa`, one row per annotated drug.

## 4. Adverse drug reactions

Used for the HLT-level ADR model (Fig. 4).

| Resource | Access |
|---|---|
| SIDER 4.1 | <http://sideeffects.embl.de/download/> |
| MedDRA terminology | <https://www.meddra.org/> |

SIDER's `meddra_all_se.tsv.gz` gives (STITCH/ PubChem ID, MedDRA concept ID, side-effect
name). MedDRA **HLT → HLGT → SOC** hierarchies require a MedDRA subscription (MSSO);
the `meddra_freq.tsv.gz` file includes LLT labels only, so map concepts to HLT/SOC with a
licensed MedDRA dictionary. Alternatively, open mappings exist via
<https://bioportal.bioontology.org/ontologies/MEDDRA> for research use.

Expected (`data.adr_labels`): Parquet with `drug`, `hlt`, `label` (0/1) long-format; the
loader pivots to a sparse drug × HLT matrix with NaN for unlabelled entries (the masked
BCE in `models/adverse_reactions.py` uses this directly).

Clinical-failure compounds (65 first-clinical-failure, 81 repurposing-failure, 170
documented failure items) are curated in the manuscript's supplementary tables and are not
reproduced here; `evaluation/adverse_reactions.failure_concordance_enrichment` accepts the
item list as `(drug_index, hlt_index)` pairs.

## 5. Clinical cohorts (restricted)

These are **not public** and are available from the corresponding author on reasonable
request subject to data-access and privacy requirements:

- **CHAI** — routine longitudinal clinical records used for the laboratory-profile
  alignment (667 drugs from 406,149 treatment records of 92,511 patients) and the
  immunotherapy cohorts (5,202 efficacy / 5,805 ADR patients).
- **MMC** — National Metabolic Management Center cohort (233,633 patients, 2,230,383
  encounters, 10 metabolic/cardiovascular drugs).
- **Pan-cancer** — mortality cohort for ten anticancer drugs (Table 1).

The organoid analysis uses public data; see section 7.

### Expected clinical schema

`prescriptions.parquet`

| column | type | meaning |
|---|---|---|
| `patient_id` | int/str | de-identified patient key |
| `drug` | str | normalised drug name |
| `start_day` | int | days since patient baseline |

`visits.parquet` — long format, one row per visit

| column | type | meaning |
|---|---|---|
| `patient_id` | key | |
| `day` | int | days since baseline |
| `drug` | str | drug in force at the visit |
| `x0 … x{F-1}` | float | clinical measurements (labs, vitals, …) |
| `x0_mask … x{F-1}_mask` | bool | measurement observed |

`outcomes.parquet`

| column | type | meaning |
|---|---|---|
| `patient_id` | key | |
| `drug` | str | regimen/drug the outcome refers to |
| `event` | 0/1 | binary endpoint (PFS milestone, ADR in window, mortality) |
| `y_continuous` | float | continuous endpoint (HbA1c, LDL, eGFR, weight, …) |
| `follow_up_days` | float | observation horizon |
| `event_observed` | 0/1 | censoring indicator |

Continuous endpoints in the MMC analysis use the paper's horizon rules: the 14-day target is
the first measurement after `t + 14 d`; the 90/180/365-day targets are the measurements
closest to those times within days 30–150, 90–270 and 270–460 after `t`.

## 6. Permitted use

DrugBank and MedDRA are licence-gated; check each terms of use before redistribution.
De-identify clinical data before analysis and never commit it to this repository
(`.gitignore` excludes `data/`, `artifacts/` and checkpoint formats).

## 7. Patient-derived tumour organoid (PTC) data — public

The organoid analysis uses the **PTC drug-perturbation transcriptomes released with
UniCure** (Chen et al., *Cancer Cell* 2026, doi:10.1016/j.ccell.2026.07.010). Bulk RNA-seq
of patient-derived tumour(-like) cell clusters, one untreated control and a matched
drug-treated profile per patient.

| Resource | Where |
|---|---|
| Processed PTC expression matrix (used here) | <https://doi.org/10.6084/m9.figshare.29604914> |
| Weights, splits and processed pre-training data | <https://doi.org/10.6084/m9.figshare.32077296> |
| Per-figure raw data | <https://doi.org/10.6084/m9.figshare.30354217> |
| Reference code and download instructions | <https://github.com/ZexiChen502/UniCure> |
| Raw sequencing reads (controlled access) | GSA-Human **PRJCA047545**, <https://ngdc.cncb.ac.cn/gsa-human/browse/HRA> |

### Composition

| Cohort | Patients | Drugs | Observations |
|---|---|---|---|
| LUAD (lung adenocarcinoma) | 3 | 39 | 117 |
| BLCA (bladder urothelial) | 3 | 39 | 117 |
| TNBC (triple-negative breast) | 20 | 4 | 79 |
| **Combined** | **26** | **39** | **313** |

The LUAD and BLCA cohorts share one 39-compound panel of chemotherapeutics and targeted
agents; the TNBC panel is a four-drug subset (carboplatin, docetaxel, epirubicin,
paclitaxel), with one patient lacking paclitaxel. The 978 L1000 landmark genes appear in
the same order in all three cohorts, so the matrices concatenate directly.

### Preprocessing applied by the loader

- Expression is `log2(1 + x)`; the model predicts absolute log2 expression and the
  change is `Δ = prediction − control`.
- Drug names are mapped onto the vector vocabulary (`PTX → paclitaxel`,
  `5-Fluorouracil → fluorouracil`, `Actinomycm D → dactinomycin`,
  `Ribcociclib → ribociclib`).
- **Utidelone is excluded**: six rows have no 128-d drug vector, so the release's 319
  raw rows become 313 (`PTCConfig.excluded_drugs`).
- Each patient's matched control is the untreated profile from the same cohort
  (`PTCConfig.control_labels`, default DMSO / control / vehicle).

### Two frozen inputs

| Input | Dimension | Source |
|---|---|---|
| Cell state | 1280 | UCE-LoRA embedding of the patient's control profile, L2-normalised, one per patient |
| Drug vector | 128 | Aligned structure ⊕ perturbation embedding, L2-normalised, one per drug |

Both are supplied as inputs and are not trained. If the UniCure cell embeddings are not
available, `scripts/run_organoid.py` builds a fixed random projection of the control
expression so the model and evaluation still run; substitute the UCE embeddings for
results comparable to the original analysis.

### Limits of this dataset

The rows are 313 (patient, drug) observations from 26 sources, and 75% of them come from
six cell lines. Each (patient, drug) pair is measured once, without dose or time variation.
The random row holdout is a completion setting: the same patient and the same drug can
appear in training and test, so the evaluation does not measure extrapolation to new drugs
or new patients. Per-gene correlations rest on about 60 test rows, which is why the
analysis averages 20 splits and tests gene effects with a permutation null rather than
reporting a single split.
