# Method notes

Implementation-level details that the manuscript's Methods leave to the reference code.

## 1. Contrastive alignment of compound and target representations

**Views and encoders.** Four views are mapped into one 128-d space:

| View | Input | Encoder |
|---|---|---|
| Compound structure | 2,048-bit ECFP4 fingerprint | `StructureEncoder` (MLP →512→128) |
| Protein sequence | ESM-2 embedding (+ sequence-similarity GNN) | `ProteinEncoder` (optional `graph` → MLP →128) |
| Compound-perturbed profile | 978 landmark genes + cell-line indicator | `TranscriptomeEncoder` (→512→512→128) |
| Gene-perturbed profile | 978 landmark genes + cell-line indicator | separate `TranscriptomeEncoder` |

The dataset holds 8,523 compounds, 6,373 genes, 35,780 known compound–target pairs,
28,829 compound-perturbed and 24,092 gene-perturbed profiles across five cell lines (A375,
A549, HT29, MCF7, PC3). Replicate signatures are averaged to one profile per
(entity, cell line) and rank-gauss transformed per cell line before encoding.

**Three objectives** (`FourViewAlignmentModel.forward`):

```
L_compound_target   known compound–target pairs are positives among the structure × protein
                    similarities; unmatched combinations in the batch are negatives
L_structure_profile symmetric multi-positive InfoNCE between structure and the compound's
                    own profiles (all profiles of one compound are positives)
L_sequence_profile  symmetric multi-positive InfoNCE between protein sequence and the gene's
                    own gene-perturbed profiles
L = w1·L_compound_target + w2·L_structure_profile + w3·L_sequence_profile
```

No direct objective links the two profile views. Because compounds and genes live in
separate entity tables, a batch samples compounds (structure row + up to
`max_profiles_per_entity` profiles each) and genes (protein embedding + up to
`max_profiles_per_entity` profiles each), together with the known edges whose endpoints
fall in the batch.

**Evaluation splits.** Compounds are partitioned by scaffold and genes by family; known
compound–target edges are held out at the pair level (see `docs/DATA.md` for the input
tables). Model selection uses validation pairs; the Fig. 2 metrics are computed on the
evaluation pairs.

**Tokens.** Compound token = `L2(mean(z_structure, mean_i z_compound_profile(i)))`;
target token = `L2(mean(z_protein, mean_j z_gene_profile(j)))`. Entities without profiles
fall back to their molecular view. Both tokens use molecular and cellular measurements
only, never clinical outcomes — the property that lets the clinical models apply to
compounds with no clinical records.

## 2. Patient state

Each visit is encoded from `(values × observed_mask, observed_mask, time_features)`, so a
missing measurement contributes no value but is still distinguishable from a zero. Time is
encoded as Fourier features of days since baseline.

Two encoders:

- `CausalAttentionPatientEncoder` — a pre-norm Transformer encoder with a **2-D causal
  mask** (position *t* attends only to ≤ *t*) plus a key-padding mask for absent visits.
  The paper's MMC model uses causal attention. `tests/test_models.py` asserts that
  perturbing a future visit cannot change earlier outputs.
- `PatientStateEncoder` — a GRU over packed sequences, for cheap landmark models.

`StaticPatientEncoder` uses only the last observed visit; it is a deliberately simple
baseline so that the drug-token effect is not confounded with temporal modelling capacity.

## 3. The comparison contract

`PatientOnlyModel` and `DrugInformedPatientModel` differ **only** in the drug input. They
are built from independent encoder instances (`build_model_pair`) and trained by
`train_model_pair` with the same:

- training/validation split and batch order generator seed,
- loss (masked BCE or MSE), optimiser (`AdamW`), LR schedule and gradient clipping,
- epoch budget and early-stopping patience (selecting on validation loss).

Evaluation is always on the same held-out recipient set.

### Sign convention

`HoldoutResult.delta()` returns `drug_informed − patient_only`, negated for metrics where
lower is better (`mae`, `brier`), so **a positive Δ always favours the drug-informed
model**. This matches the manuscript's Fig. 10 annotations.

### Holdout semantics

```python
split = holdouts.drug_holdout(prescriptions, drug)      # one drug
split = holdouts.regimen_holdout(prescriptions, ["A","B"])  # a combination
```

Both reserve *all* recipients for testing. `regimen_holdout` requires every constituent to
be present, so a patient on `A` alone stays in training when `{A,B}` is held out — the
regimen, not the drug, is the unit. `assert_no_leakage` fails loudly on any overlap.

## 4. Target–indication clinical progression (Figure 4)

Outcome: progression from phase I to launch for 13,022 target–indication pairs (1,436
genes, 670 MeSH indications). Inputs are the aligned target representation, a semantic
indication representation (MeSH term embedding) and, in the second variant, a textual
representation of the available genetic-support evidence
(`TargetIndicationGeneticModel`).

Three held-out settings reserve an entity during model development, each with five
grouped cross-validation folds:

- `unseen_target` — every pair of a held-out gene is in the test fold;
- `unseen_indication` — every pair of a held-out indication is in the test fold;
- `unseen_pair` — whole target–indication pairs are held out.

Metrics (`evaluation/target_indication.py`):

- **AUROC** — progressed vs non-progressed, averaged over folds and seeds.
- **Relative success (RS)** — success rate of the top-k scored pairs divided by the
  remaining pairs, with k equal to the number of genetically supported pairs (so the
  model and the binary genetic-support predictor select the same number of pairs).
- **Stratified success rate** — within genetically supported and within unsupported
  pairs: overall success rate and among the top 20% by model score.
- **Genetic-support baseline** — genetic-support status alone as a binary predictor
  (AUROC and RS of supported vs unsupported).

## 5. Population-level ADR model

Multi-output MLP over drugs, ten-fold CV, out-of-fold probabilities. Labels are sparse
(NaN where SIDER/MedDRA has no record), so the loss is a masked BCE; positives are
weighted by the training-fold class ratio. An HLT is *evaluable* only if the representation
covers ≥ 10 positive drugs for it. Comparisons across the three representations use the
HLTs shared by all three; the Friedman test gives average ranks and the Nemenyi /
Bonferroni–Dunn critical differences are computed from the studentised range.

## 6. Organoid response model (PTC)

The model maps a patient's baseline state and one drug to that patient's expression of 978
landmark genes after exposure. Inputs are the frozen 1,280-d UCE-LoRA control embedding
(`Ec_unq`) and a frozen drug vector; the output is absolute log2 expression, and the
predicted change is `Δ = prediction − control`.

**Two arms, one head.** The same `SlidingWindowPerturbationModel` is trained twice per
split: with the structure-only drug vector and with the aligned structure + perturbation
drug token. Both are fixed inputs; the aligned token is projected to the head's working
width by one `Linear`, and the structure-only vector enters at that width directly.
Everything else is identical.

Interaction is windowed cross-attention: the cell state is unfolded into 79 overlapping
windows (window 32, stride 16) acting as queries; the drug vector is unfolded into 31
windows acting as keys and values; each cell window attends over the drug windows. The
attention map is 79 × 31; the attended values flatten to 5056 and decode to 978 outputs
(63.57 M parameters, of which the drug side holds ≈66 k; `evaluation.organoid.parameter_table`).

**Training.** Loss `MSE(prediction, target) + (1 − cos(Δpred, Δtrue))`; Adam lr 1e-4,
batch 16, max 100 epochs, early stopping patience 10 on validation mean per-row Pearson
correlation of `pred − control` vs `Y − control`. Training batches are drawn by a shuffled
`torch.utils.data.DataLoader` and validation by a second (unshuffled) `DataLoader` iterator,
so the random stream is seed → initialisation → per-epoch shuffle → validation draw, as in
the reference protocol. Prediction uses the weights at the stopping epoch. Arm seeds:
structure 1, aligned 1, and a second structure arm with seed 2026 that provides the noise
floor. Predictions are made on all 313 rows because the patient-centred readout needs each
model's own mean over the patient's training rows.

**Splits.** 20 random 20% row hold-outs (`train` 225 / `valid` 25 / `test` 63), drawn with
`RandomState(1000 + s)`; a draw is rejected if any drug loses all training rows or any
patient keeps fewer than two. The frozen splits ship in `data/ptc/splits.json` and
regenerate exactly (`ptc_bundle.regenerate_splits`).

**Readouts** (`evaluation/organoid.py`):

- *Primary — patient-centred drug-specific change.* For each held-out row, both
  `predicted_delta` and `observed_delta` have their patient's mean response over that
  patient's **training** rows subtracted; the predicted side uses the model's own
  predictions, so a drug-blind model scores zero.
- *Secondary — raw change.* Same per-gene Pearson r without centring.
- Per gene `r(g)` is the Pearson correlation over the 63 held-out rows, averaged over the
  20 splits; `Δr(g) = r_aligned(g) − r_structure(g)`.
- **Sign-flip permutation**: 10,000 random sign vectors over the 20 split-level
  differences; two-sided `p = (1 + #{|null| ≥ |Δr|}) / (1 + 10,000)`; Benjamini–Hochberg
  FDR across the 978 genes.
- **Seed-noise floor**: the same readout on `structure_seed2 − structure`; the floor is
  the 95th percentile of `|Δr_noise|`. A gene is significantly better under the aligned
  token only if `Δr > floor` and `q < 0.05` (and significantly worse if `Δr < −floor`).
- MSE is reported as an effect size (`delta_mse = MSE_structure − MSE_aligned`).

The random row holdout is a completion setting — the same patient and drug may appear in
training and test — so it measures interpolation within the observed patient and drug
panels, not extrapolation to new drugs or new patients.

**Saved weights and the inference path.** `scripts/run_demo.py` stores the trained head of
every split × arm as compact checkpoints (default `artifacts/ptc/weights/split_XX.npz`;
the shipped copy is `weights/ptc/`). A head has 63.5 M parameters but is fine-tuned from a
seeded initialisation by an update whose singular values decay quickly, so the large
weight matrices are stored as rank-64 factors of `W − W_init` (fp16) and the remaining
tensors directly (fp16/fp32); a checkpoint is ≈9.5 MB per split instead of ≈250 MB.
`W_init` is rebuilt on load from the arm's seed and checked against a SHA-256 fingerprint
recorded in the checkpoint. `scripts/run_demo_inference.py` decodes the checkpoints,
predicts all 313 rows and runs the identical scoring — no training. Relative to the fp32
trained heads, the compact storage leaves the primary-readout gene calls unchanged
(Δr differs by ≤1.5e-4); on the raw secondary readout the significant counts match
(31 / 17) with 10 borderline genes flipping at the BH q ≈ 0.05 boundary.

## 7. Statistics

| Test | Used for | Implementation |
|---|---|---|
| Friedman + Nemenyi / Bonferroni–Dunn | ADR representation ranks | `metrics.friedman_ranks`, `*_critical_difference` |
| Paired Wilcoxon + BH | per-SOC ADR differences | `metrics.wilcoxon_paired_pvalues`, `benjamini_hochberg` |
| Exact binomial sign test | MMC win rates | `metrics.binomial_sign_test` |
| Sign-flip permutation | organoid gene differences | `metrics.sign_flip_permutation` |
| Drug–HLT permutation | failure concordance | `evaluation.adverse_reactions.failure_concordance_enrichment` |
| Cox partial likelihood + log-rank | ΔPFS strata HRs | `evaluation.clinical_holdout.hazard_ratio_logrank` |

## 8. Determinism

`utils.set_seed` seeds Python, NumPy and PyTorch. Batch order uses a seeded
`torch.Generator` in alignment and a seeded `np.random.default_rng` in clinical training.
On CPU, a full demo run is bit-reproducible for a given seed; on CUDA/MPS, cuDNN/cuBLAS
non-determinism applies.
