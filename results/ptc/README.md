# PTC organoid demo — outputs

Drug-perturbation transcriptomes of patient-derived tumour cells (PTC), measured before
and after treatment, are public data; the analysis of this part is included as the runnable
demo. These files are the output of `python scripts/run_demo.py` on the bundled PTC data
(`data/ptc/`), 20 splits × 3 arms (about 3 minutes on one NVIDIA A100). `run.log` is the
console output of that run; the JSON files are the same files the script writes to
`artifacts/ptc/`.

## Headline: patient-centred change (primary readout)

Replacing the structure representation by the aligned one, per-gene correlation r
(978 genes, averaged over the 20 splits):

| r | Genes |
|---|---:|
| increased | **697** |
| decreased | **271** |
| significantly increased | **187** |
| significantly decreased | **31** |

- 10 genes have r = 0 in both arms, so 697 + 271 + 10 = 978.
- "Significantly" = |Δr| above the seed-noise floor of 0.0497 (95th percentile of |Δr|
  between two seeds of the structure arm) and Benjamini–Hochberg q < 0.05.
- The full per-gene table (r per arm, Δr, permutation p, BH q, MSE) is in
  `per_gene_patient_centred.json`.

## Secondary: raw change

| Metric | Value |
|---|---:|
| seed-noise floor | 0.0224 |
| genes favouring the aligned token | 515 / 978 |
| significantly better / worse | 31 / 17 |
| mean / median Δr | +0.00081 / +0.00107 |
| median per-gene r, structure → aligned | 0.281 → 0.281 |

The raw readout is dominated by patient-level baseline effects; patient-centring removes
that shared component and asks whether the drug vector predicts which drug produces which
deviation.

## Top genes (patient-centred Δr)

EXT1, PLA2G15, DDX10, SQSTM1, STX4, SLC2A6, PMM2, CCNB1, TIAM1, WDR7, FOS, TXNRD1, JUN,
PIK3C3 (full 978-gene table in `per_gene_patient_centred.json`).

## Files

| File | Content |
|---|---|
| `organoid_summary.json` | primary and secondary headline metrics |
| `per_gene_patient_centred.json` | 978 genes: r per arm, Δr, permutation p, BH q, MSE, ΔMSE, noise floor, `favours` |
| `per_gene_raw.json` | same for the secondary readout |
| `training_log.json` | per split × arm: validation Pearson, epochs run, seconds |
| `run_manifest.json` | data summary, training protocol (arms, seeds, stopping rule), parameter counts |
| `organoid_response.png` | 4 panels: (a) per-gene parity scatter, (b) Δr vs mean r with the noise floor, (c) Δr distribution, (d) top genes favouring the aligned token |
| `run.log` | console output of the run |

## Protocol (as run)

- 313 (patient, drug) observations; 26 patients (3 LUAD, 3 BLCA, 20 TNBC); 39 drugs; 978 genes.
- 20 random 20% row hold-outs (225 train / 25 validation / 63 test), frozen in `data/ptc/splits.json`.
- Arms through the same `SlidingWindowPerturbationModel`: `structure` = structure-only drug
  vector (seed 1), `aligned` = aligned structure + perturbation drug token (seed 1),
  `structure_seed2` = structure-only vector, seed 2026 (noise floor).
- Loss `MSE(prediction, Y) + (1 − cos(Δpred, Δtrue))`, Adam lr 1e-4, batch 16, max 100
  epochs, patience 10 on validation mean per-row Pearson r; weights at the stopping epoch.
- Statistics: sign-flip permutation over the 20 splits (10,000 sign vectors), Benjamini–Hochberg
  FDR across 978 genes, seed-noise floor = 95th percentile of |Δr_noise|.
- Saved weights: `weights/ptc/split_XX.npz` (rank-64 low-rank updates of the seeded
  initial heads, fp16; ≈9.5 MB per split). `scripts/run_demo_inference.py` reloads them and
  reproduces these numbers without training; its outputs are in `results/ptc_inference/`.

## Re-running

```bash
python scripts/run_demo.py        # writes the same files to artifacts/ptc/
```

Training is seeded (seed → initialisation → per-epoch shuffle → validation draw); the run
above used PyTorch 2.4.1 with CUDA 12.1 on an A100. Exact bit-level equality with another
machine depends on the GPU library versions; the seeds fix the random stream, not the
floating-point reduction order of cuBLAS.
