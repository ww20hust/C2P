# Data guide

This repository ships **no electronic health record data**. The only patient-derived data
committed is the prepared, de-identified PTC bundle in `data/ptc/` (§7), which is derived
from the UniCure release and lets `scripts/run_demo.py` run without a download. Everything
else below is either public or access-controlled; this file lists exact sources, licences
and the expected on-disk format so the pipeline can be pointed at real data.

## 1. Perturbation transcriptomes (public)

LINCS L1000 supplies both perturbation-profile views: **28,829 compound-perturbed** and
**24,092 gene-perturbed** profiles over the five cell lines A375, A549, HT29, MCF7 and PC3.

| Resource | Access |
|---|---|
| CLUE Connectivity Map (query/bulk download) | <https://clue.io/> |
| GEO Phase I — GSE92742 | <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742> |
| GEO Phase II — GSE70138 | <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70138> |

Recommended files from each GEO series: the level-5 matrix restricted to the **978
landmark genes**, plus `GSE*_inst_info.txt` (`pert_id`, `pert_iname`, `pert_type`,
`cell_id`, `pert_time`, `pert_dose`). `pert_type` separates `trt_cp` (compound-perturbed)
from `trt_sh` / `trt_sh.cgs` / `trt_oe` (gene-perturbed). Drug names are the `pert_iname`
with the paper's normalisation (lowercase, salt stripped).

Preprocessing before encoding: replicate signatures are averaged into one profile per
(compound or gene, cell line); profiles are rank-gauss transformed per cell line; the
cell line is supplied as an indicator to the perturbation-profile encoder.

Expected on disk (`configs/config.yaml → data.compound_profile` and `data.gene_profile`):
HDF5 files with

```
/genes        (978,)      landmark gene symbols
/entities     (n,)        compounds (or genes)
/profiles/<entity>  (n_profiles_i, 978) float32, rank-gauss
```

`data/drug_names.txt` and `data/gene_names.txt` hold one name per line in the same row
order as `data.drug_structure.npy` and `data.protein_esm2.npy`.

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

Used for the neighbourhood-purity analysis (Fig. 3e–o) and MOA annotation of the compound
space. The alignment itself uses compound–target pairs, not MOA labels; the paper reports
the 40 most frequent CLUE MOA classes in the 7,856-drug reference pool.

- Primary: CLUE `pert_info` / `moa` fields from the L1000 metadata.
- Secondary: ChEMBL `target_dictionary` + `mechanism` tables, or DrugBank
  `targets → mechanism of action`.

Expected (`data.moa_labels`): TSV with header `drug\tmoa`, one row per annotated drug.

## 4. Adverse drug reactions

Used for the HLT-level ADR model (Fig. 5).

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
  alignment (667 drugs from 406,149 treatment records of 92,511 patients) and the cancer
  treatment cohort (efficacy analysis: 5,202 patients, 2,915 in the unseen-treatment test
  set; ADR analysis: 5,805 patients, 3,256 in the unseen-treatment test set; OS subset:
  1,554 eligible, 701 in the unseen-treatment test set).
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
(`.gitignore` excludes `data/raw/`, `artifacts/` and checkpoint formats).

## 7. Patient-derived tumour organoid (PTC) data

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

### Bundled prepared inputs (`data/ptc/`)

The repository ships a prepared 1 MB bundle so `scripts/run_demo.py` runs without any
download:

| File | Content |
|---|---|
| `data/ptc/ptc_inputs.npz` | `Y` 313×978 perturbed expression (log2); `C_unq` 26×978 control expression; `Ec_unq` 26×1280 control UCE-LoRA cell embeddings; `Ed512` 39×512 structure-only drug vectors; `Ed128` 39×128 aligned drug tokens; `patient`/`drug` row→entity indices; `patients`, `drugs`, `genes` names |
| `data/ptc/splits.json` | the 20 frozen splits (`train` 225 / `valid` 25 / `test` 63 row indices), reproduced exactly by `c2p.data.ptc_bundle.regenerate_splits` (RNG `RandomState(1000 + s)`) |
| `data/ptc/NOTICE.unicure` | attribution for the UniCure-derived inputs |

`c2p.data.ptc_bundle.load_ptc_bundle()` exposes row-aligned views: `bundle.control`
(313×978), `bundle.delta` (= `Y − control`), `bundle.cell_state` (313×1280),
`bundle.drug_token` (313×128), `bundle.drug_structure` (313×512).

### Two frozen inputs

| Input | Dimension | Source |
|---|---|---|
| Cell state | 1280 | UCE-LoRA embedding of the patient's control profile, L2-normalised, one per patient (TNBC repeats averaged and re-normalised) |
| Drug vector, structure-only | fixed embedding (`Ed512` in the bundle) | `Ed512`: structure-only embedding, L2-normalised |
| Drug vector, aligned | 128 (`Ed128` in the bundle) | `Ed128`: aligned structure ⊕ perturbation token, L2-normalised |

Both are supplied as inputs and are not trained. The aligned token is lifted to the head's
working width by one `Linear`; the structure-only vector enters at that width directly, so
the two arms share the same sliding-window head.

`c2p.data.organoid_ptc.load_ptc_observations()` is a separate loader for the raw
Figshare expression matrices (LUAD/BLCA/TNBC cohorts) when rebuilding the bundle from the
upstream release.

### From raw release to bundle

`load_ptc_observations` documents the raw layout; the bundle was produced by merging the
three cohorts at the (patient, drug) level, applying `log2(1 + x)`, normalising drug names
(`PTX → paclitaxel`, `5-Fluorouracil → fluorouracil`, `Actinomycm D → dactinomycin`,
`Ribcociclib → ribociclib`), dropping the six utidelone rows (no 128-d vector; 319 → 313),
and averaging repeated TNBC control embeddings per patient.

### Limits of this dataset

The rows are 313 (patient, drug) observations from 26 sources, and 75% of them come from
six LUAD/BLCA cell lines. Each (patient, drug) pair is measured once, without dose or time
variation. The random row holdout is a completion setting: the same patient and the same
drug can appear in training and test, so the evaluation does not measure extrapolation to
new drugs or new patients. Per-gene correlations rest on 63 test rows, which is why the
analysis averages 20 splits, reports a seed-noise floor and tests gene effects with a
sign-flip permutation rather than relying on a single split.


## 8. Four-view alignment and target–indication progression

### 8.1 Compound structures

2,048-bit ECFP4 fingerprints for **8,523 compounds** (`data/drug_structure.npy`, rows in
`data/drug_names.txt` order). Featurise from SMILES with `c2p.data.structure.featurize_smiles`
(RDKit, radius 2, 2,048 bits). SMILES sources: PubChem, ChEMBL, DrugBank (licences in §2).

### 8.2 Protein sequences and ESM-2 embeddings

**6,373 genes**. Sequences from UniProt (<https://www.uniprot.org/>); ESM-2 embeddings
(Meta, <https://github.com/facebookresearch/esm>, model weights `esm2_t33_650M_UR50D`
and larger) saved as `data/protein_esm2.npy` `(6373, d_esm)`. The paper passes these
through a sequence-similarity graph neural network; `ProteinEncoder(graph=...)` accepts
that module, otherwise the ESM-2 embedding goes straight to the shared MLP.

### 8.3 Compound–target pairs

**35,780 known compound–target pairs**, TSV `compound	gene` in
`data/compound_target_edges.tsv`. Sources:

| Resource | Access |
|---|---|
| ChEMBL bioactivity / mechanism tables | <https://www.ebi.ac.uk/chembl/> (CC BY-SA 4.0) |
| DrugBank targets | <https://go.drugbank.com/releases/latest> (academic licence) |
| PubChem bioassays | <https://pubchem.ncbi.nlm.nih.gov/> |
| Open Targets Platform (target–disease–drug evidence) | <https://platform.opentargets.org/> |

### 8.4 Target–indication clinical progression (Fig. 4)

**13,022 target–indication pairs**, 1,436 genes, 670 MeSH indications. Parquet
`data/target_indication.parquet`:

| column | meaning |
|---|---|
| `gene` | target (HGNC symbol / Ensembl ID) |
| `mesh_indication` | MeSH indication term |
| `stage` | highest recorded clinical stage (phase I, II, III, launched) |
| `genetic_support` | 0/1, human genetic-support evidence |

Sources: ClinicalTrials.gov (<https://clinicaltrials.gov/>) and Open Targets
(<https://platform.opentargets.org/>) for target–indication–stage; MeSH
(<https://www.nlm.nih.gov/mesh/>) for indication terms; genetic-support evidence from
Open Targets Genetics / the GWAS Catalog (<https://www.ebi.ac.uk/gwas/>), following
Minikel et al. (Nature 2024, ref. 33). Indication semantic embeddings are built from the
MeSH term text (`c2p.models.target_indication.text_embedding` is a deterministic stand-in;
a pretrained biomedical text encoder can be substituted). Genetic-support text features
are hashed from the annotation text the same way, or supplied as precomputed embeddings.
