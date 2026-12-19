# C2P — Cell-to-Patient virtual-patient framework

Reference implementation for the manuscript *"Integrating virtual cells and patients to
predict individualized therapeutic responses and adverse effects."*

C2P embeds **compounds and their targets** — clinically characterized or not — in a shared
latent space of perturbation representations by aligning molecular features with perturbed
cellular transcriptional profiles. Mappings from those representations to human outcomes
are learned from characterized drugs and targets plus patient data, then applied to
candidates with no clinical data of their own.

```
   compound structure (ECFP4) ─┐                         ┌─► compound token ─┐
   compound-perturbed profiles ─┼─ four-view alignment ───┤   (structure ⊕    │
   protein sequence (ESM-2)  ──┤  (3 contrastive          │    profile)       ├─► population level
   gene-perturbed profiles   ───┘   objectives)           └─► target token ────┤   • ADR signals (HLT)
                                                              (sequence ⊕      │   • clinical failure
                                                               gene profile)   │   • target–indication
                                                                               │     progression
  longitudinal EHR ──► patient-state encoder ──► virtual-patient model ◄──────┘
  (labs, vitals)       (causal attention / GRU)   ├─ patient-only   (baseline)
  organoid baseline ──► cell state                └─ drug-informed  (state + token)
                                                                      │
                                                                      ▼
                                              individualized efficacy, ADR risk, survival
                                              for held-out treatments / drugs
```

## Repository layout

```
C2P/
├── src/c2p/
│   ├── data/
│   │   ├── structure.py      molecular fingerprints (RDKit Morgan, hashed n-gram fallback)
│   │   ├── holdouts.py       drug- / regimen-level holdout construction + leakage guards
│   │   ├── schema.py         long-format EHR → padded patient tensors
│   │   ├── ptc_bundle.py     bundled PTC data loader + frozen train/valid/test splits
│   │   ├── organoid_ptc.py   loader for raw PTC expression matrices (Figshare layout)
│   │   └── simulation.py     synthetic cohorts with the study's shape (no real patients)
│   ├── models/
│   │   ├── contrastive.py    four-view encoders (structure, protein, compound & gene
│   │   │                     profiles), three contrastive objectives, token aggregation
│   │   ├── patient_state.py  visit encoder, causal-attention & GRU patient encoders
│   │   ├── clinical.py       patient-only vs drug-informed outcome models
│   │   ├── adverse_reactions.py  multi-output MLP for MedDRA HLT prediction
│   │   ├── target_indication.py  target + indication (+ genetic-support text) progression model
│   │   └── organoid.py       sliding-window cross-attention response model (Fig. 6)
│   ├── training/             alignment and clinical training loops
│   ├── evaluation/           one module per results section (Figs 2–10, Table 1)
│   ├── metrics.py            AUROC/AUPR/R²/MAE/Brier, retrieval, purity, statistics
│   ├── figures.py            figure rendering from analysis output
│   └── config.py             YAML config with ${interpolation}
├── scripts/
│   ├── run_demo.py           PTC demo: Fig. 6 end-to-end on the bundled PTC data
│   └── run_synthetic.py      synthetic-cohort walkthrough of the other analyses
├── data/ptc/                 bundled PTC inputs (313 obs, 26 patients, 39 drugs, 978 genes)
│                             + the 20 frozen splits used by run_demo.py
├── results/ptc/              reproduced Fig. 6 outputs (summary, per-gene tables, figure, log)
├── configs/config.yaml       paths, hyperparameters, demo settings
├── docs/                     method notes, data guide, results map
└── tests/                    unit + integration tests
```

## Install

```bash
git clone https://github.com/ww20hust/C2P.git
cd C2P
python -m venv .venv && source .venv/bin/activate
pip install -e .            # add ".[chem]" for RDKit, ".[dev]" for tests
```

Requires Python ≥ 3.10. CPU is enough for the demo; CUDA/MPS are used automatically.

## Quick start: PTC organoid demo (Fig. 6)

The repository ships the prepared PTC input bundle (`data/ptc/ptc_inputs.npz`, 1 MB):
313 (patient, drug) observations from 26 patients and 39 drugs over 978 L1000 landmark
genes, with each patient's control expression, the frozen 1,280-d UCE-LoRA control
embedding, the 512-d structure-only drug vectors and the 128-d aligned drug tokens, plus
the 20 frozen (patient, drug) hold-out splits. No download is needed.

```bash
python scripts/run_demo.py                # 20 splits × 3 arms (~25–35 min on CPU, ~15–20 min on Apple GPU)
python scripts/run_demo.py --splits 3 --epochs 15   # quick trial run (~1 min)
```

For each split, two arms are trained through the same sliding-window cross-attention
head — `structure` (512-d structure-only drug vector) and `aligned` (128-d aligned
token) — plus a second-seed `structure` arm that gives the empirical seed-noise floor.
Per gene, Pearson r is computed over the held-out rows between predicted and observed
drug-induced changes; the primary readout is patient-centred, raw change is secondary.
Genes are tested with a sign-flip permutation over splits and Benjamini–Hochberg FDR.

Outputs land in `artifacts/ptc/`: `organoid_summary.json`, `per_gene_patient_centred.json`,
`per_gene_raw.json`, `training_log.json`, `run_manifest.json` and `fig6_organoid.png`
(4 panels: parity scatter, Δr vs mean r with the noise floor, Δr distribution, top genes).

The outputs of the full 20-split run are committed in [`results/ptc/`](results/ptc/)
(one A100, ~3 min). Patient-centred readout:

| Metric | Value |
|---|---:|
| seed-noise floor | 0.0497 |
| genes favouring the aligned token | 697 / 978 |
| significantly better / worse | **187 / 31** |
| mean / median Δr | **+0.02215 / +0.02409** |
| median per-gene r, structure → aligned | **0.073 → 0.099** |

Raw-change readout: 515 / 978 favouring aligned, 31 / 17 significant, median r 0.281 → 0.281.

The other analyses (four-view alignment, target–indication progression, ADR prediction,
clinical drug holdout) run on a synthetic cohort with the study's shape:

```bash
python scripts/run_synthetic.py           # → artifacts/demo/
```

## Using your own data

1. Put files under `data/raw/` following [docs/DATA.md](docs/DATA.md) and point
   `configs/config.yaml` at them.
2. Align the four views (compound structure, protein sequence, compound- and gene-perturbed
   profiles):

```python
from c2p.training.contrastive import (
    PerturbationTable, AlignmentConfig, align_perturbation_representation,
)
table = PerturbationTable(
    compound_structure=structure,            # (n_compounds, 2048) ECFP4
    compound_profiles=compound_profiles,     # list of (n_profiles_i, 978)
    protein=protein,                         # (n_genes, ESM-2 dim)
    gene_profiles=gene_profiles,             # list of (n_profiles_g, 978)
    edges=compound_target_pairs,             # (n_edges, 2) known compound–target pairs
)
model, info = align_perturbation_representation(table, cfg=AlignmentConfig())
```

3. Build a drug-token table and a longitudinal patient batch, then evaluate a drug
   holdout:

```python
from c2p.data import holdouts, schema
from c2p.models.clinical import build_model_pair
from c2p.models.patient_state import CausalAttentionPatientEncoder
from c2p.training.clinical import TrainConfig
from c2p.evaluation.clinical_holdout import evaluate_drug_holdout

split = holdouts.drug_holdout(prescriptions, "dapagliflozin")
holdouts.assert_no_leakage(split, prescriptions)          # hard guard

pair = build_model_pair(lambda: CausalAttentionPatientEncoder(n_features=42),
                        drug_dim=128, out_dim=1)
result = evaluate_drug_holdout(pair, batch, targets, split, TrainConfig(task="binary"))
print(result.delta())    # drug-informed − patient-only, sign-corrected
```

## Method summary

**Perturbation representations.** Four views share a 128-d space: compound structure
(2,048-bit ECFP4), protein sequence (ESM-2 embedding), compound-perturbed profiles and
gene-perturbed profiles (978 landmark genes + cell-line indicator). Three contrastive
objectives link known compound–target pairs, a compound's structure to its own
compounds' perturbation profiles, and a gene's protein sequence to its own gene-perturbed
profiles; no objective links the two profile views directly. The **compound token** is the
mean of the aligned structure embedding and the mean aligned compound-profile embedding;
the **target token** is the mean of the aligned protein-sequence embedding and the mean
gene-profile embedding. Both are built from molecular and cellular measurements only,
never from clinical outcomes.

**Patient state.** Each prediction time uses the measurements available up to that time,
encoded by a masked causal-attention transformer (or GRU). Padding and missing
measurements are handled explicitly; attention never sees future or absent visits.

**Prediction.** Two identically-parameterised arms: `PatientOnlyModel` (state only) and
`DrugInformedPatientModel` (state + regimen drug tokens, mean-aggregated over the regimen).
They share training data, loss, optimiser, epochs and early stopping; only the drug input
differs. Δ = drug-informed − patient-only, sign-corrected so **positive always favours the
drug-informed model** (MAE and Brier are negated).

**Evaluation.** Holdouts are defined at the **drug** or **regimen** level: all recipients
of the test drug/combination are reserved for testing and excluded from training.
`assert_no_leakage` fails loudly if any recipient leaks into training.

## Data and code availability

- **LINCS L1000** compound- and gene-perturbation transcriptomes: [CLUE](https://clue.io/) ·
  GEO [GSE92742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742) (Phase I) ·
  [GSE70138](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70138) (Phase II)
- **Patient-derived tumour cluster (PTC / organoid) transcriptomes** — released with
  UniCure: [processed matrix](https://doi.org/10.6084/m9.figshare.29604914) ·
  [weights and splits](https://doi.org/10.6084/m9.figshare.32077296) ·
  [code](https://github.com/ZexiChen502/UniCure). A prepared 1 MB subset (313 observations,
  978 genes, control and perturbed expression, control cell embeddings, both drug-vector
  sets, the 20 frozen splits) ships in `data/ptc/` so `scripts/run_demo.py` runs without a
  download.
- **SIDER** adverse-drug-reaction labels: <http://sideeffects.embl.de/download/>
- **Protein sequences / ESM-2 embeddings**, **compound–target pairs** (ChEMBL, DrugBank,
  PubChem), **MeSH indications** and **genetic-support evidence** (Open Targets / GWAS
  catalog): see [docs/DATA.md](docs/DATA.md)
- **DrugBank / ChEMBL / PubChem**: structures & mechanism annotations (licence-gated;
  see [docs/DATA.md](docs/DATA.md))
- **Clinical cohorts** (CHAI, MMC, pan-cancer): available from the corresponding author
  on reasonable request, subject to data-access and privacy requirements. This repository
  ships **no electronic health record data**; the only patient-derived data committed is
  the de-identified PTC bundle in `data/ptc/` described above.

Full download instructions, expected schemas and accession steps: [docs/DATA.md](docs/DATA.md).

## Caveats

- Retrospective analyses; prediction of an observed outcome is not a causal treatment
  effect.
- Cell-derived perturbation profiles depend on cell type, dose and exposure time.
- Independent external validation and prospective evaluation are required before
  clinical use.
- `scripts/run_demo.py` runs on the bundled PTC data (real inputs, 313 rows); a run on
  different hardware reproduces the summary statistics but not necessarily the last digits.
  `scripts/run_synthetic.py` numbers are for pipeline verification only.

## Citation

```bibtex
@article{c2p_virtual_patient,
  title  = {Integrating virtual cells and patients to predict individualized
            therapeutic responses and adverse effects},
  author = {C2P authors},
  year   = {2026},
  note   = {Code: https://github.com/ww20hust/C2P}
}
```

## License

MIT — see [LICENSE](LICENSE).
