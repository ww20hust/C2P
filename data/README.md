# Data directory

Place study inputs here per [../docs/DATA.md](../docs/DATA.md):

```
data/
└── raw/
    ├── drug_structure.npy          (n_drugs, 2048) fingerprints
    ├── drug_names.txt              one normalised drug name per line
    ├── lincs_profiles.h5           /profiles/<drug> -> (n_profiles, 978)
    ├── moa_labels.tsv              drug<TAB>moa
    ├── sider_hlt.parquet           drug, hlt, label (long format)
    ├── ptc/                        UniCure PTC matrices (Figshare 29604914)
    ├── organoids/organoids.h5      state, response, patient, drug
    └── clinical/
        ├── visits.parquet
        ├── prescriptions.parquet
        └── outcomes.parquet
```

Nothing in `data/` is committed. The demo pipeline (`scripts/run_demo.py`) does not need
this directory.
