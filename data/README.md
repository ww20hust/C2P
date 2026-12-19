# Data directory

Place study inputs here per [../docs/DATA.md](../docs/DATA.md):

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
    ├── ptc/                        UniCure PTC matrices (Figshare 29604914)
    └── clinical/
        ├── visits.parquet
        ├── prescriptions.parquet
        └── outcomes.parquet
```

Nothing in `data/` is committed. The demo pipeline (`scripts/run_demo.py`) does not need
this directory.
