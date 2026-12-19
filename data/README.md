# Data directory

`data/ptc/` ships with the repository so `scripts/run_demo.py` runs out of the box:

```
data/ptc/
├── ptc_inputs.npz     prepared PTC bundle: Y (313x978), C_unq (26x978), Ec_unq (26x1280),
│                      Ed512 (39x512), Ed128 (39x128), patient/drug indices, names, genes
├── splits.json        the 20 frozen (patient, drug) hold-out splits
└── NOTICE.unicure     attribution for the UniCure-derived inputs
```

Place further study inputs under `data/raw/` per [../docs/DATA.md](../docs/DATA.md):

```
data/
└── raw/
    ├── drug_structure.npy          (n_compounds, 2048) ECFP4 fingerprints
    ├── drug_names.txt              one normalised compound name per line
    ├── protein_esm2.npy            (n_genes, d_esm) ESM-2 embeddings
    ├── gene_names.txt              one gene symbol per line
    ├── compound_target_pairs.tsv   compound<TAB>gene (35,780 pairs)
    ├── compound_profiles.h5        /profiles/<compound> -> (n_profiles, 978)
    ├── gene_profiles.h5            /profiles/<gene> -> (n_profiles, 978)
    ├── moa_labels.tsv              drug<TAB>moa
    ├── sider_hlt.parquet           drug, hlt, label (long format)
    ├── target_indication.parquet   gene, mesh_indication, stage, genetic_support
    └── clinical/
        ├── visits.parquet
        ├── prescriptions.parquet
        └── outcomes.parquet
```

`weights/ptc/` ships with the repository: one compact checkpoint per split
(`split_XX.npz`, ≈2.5 MB each) holding the trained perturbation heads of the three arms,
for the inference-only demo (`scripts/run_demo_inference.py`).

`data/raw/` is not committed. The synthetic walkthrough (`scripts/run_synthetic.py`)
does not need it.
