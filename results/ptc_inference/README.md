# PTC organoid demo — inference outputs

Output of `python scripts/run_demo_inference.py` (CPU, about 20 s): the trained heads are
reloaded from `weights/ptc/split_XX.npz` (no training), used to predict all 313 rows for
each of the 20 splits × 3 arms, and scored with the identical protocol as the training
run in [`../ptc/`](../ptc/).

## Headline: patient-centred change (primary readout)

| Metric | Inference | Training run (`../ptc/`) |
|---|---:|---:|
| seed-noise floor | 0.0497 | 0.0497 |
| genes favouring the aligned token | 697 / 978 | 697 / 978 |
| significantly better | **187** | **187** |
| significantly worse | **31** | **31** |
| mean Δr | **+0.02216** | +0.02215 |
| median Δr | **+0.02410** | +0.02409 |
| median per-gene r, structure → aligned | **0.073 → 0.099** | 0.073 → 0.099 |

Raw-change readout: 515 / 978 favouring aligned, 31 / 17 significant, median r
0.281 → 0.281 — same counts as the training run.

Per gene, on the primary readout the two runs agree on every gene's call (which genes
favour aligned, which favour structure, which are not significant) and on Δr to 1.5e-4
max (mean 7e-6). On the raw readout the counts agree (31 / 17) and 10 of the 978 genes
sit on the discrete BH q ≈ 0.05 boundary and flip; Δr differs by at most 3.4e-5. The
small residual comes from storing the trained heads compactly (rank-64 low-rank updates
of the seeded initial weights, fp16 factors).

## Files

| File | Content |
|---|---|
| `organoid_summary.json` | primary and secondary headline metrics |
| `per_gene_patient_centred.json` | 978 genes, primary readout |
| `per_gene_raw.json` | 978 genes, secondary readout |
| `organoid_response.png` | 4-panel figure |
| `run_manifest.json` | mode (`inference`), weights directory and rank |

Re-run with `python scripts/run_demo_inference.py` (reads `weights/ptc/` by default).
