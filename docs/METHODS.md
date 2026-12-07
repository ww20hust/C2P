# Method notes

Implementation-level details that the manuscript's Methods leave to the reference code.

## 1. Contrastive alignment

**Views.** Drug `d` (row `d` of every tensor) has one structure vector and
`n_d` transcriptomic profiles. Training batches are **drug-grouped**: a shuffled list of
drugs is drawn, and each drug contributes its structure row plus up to
`max_profiles_per_drug` random profiles. This keeps the multi-positive structure intact
without materialising a 52k × 52k similarity matrix.

**Loss.** Symmetric InfoNCE with a multi-positive mask:

```
S_ij = z_s[i] · z_t[j] / τ
pos_ij = 1[ drug(i) == drug(j) ]
L_ab  = mean_i [ -(Σ_j pos_ij · log_softmax_j(S_ij)) / Σ_j pos_ij ]
L     = (L_ab + L_ba) / 2
```

All views of a drug are positives; every other drug is a negative. This is the
"matched views together, distinct drugs apart" wording in the manuscript, and it
accommodates the paper's several RNA-seq profiles per drug.

**Encoders.** Structure: 2-layer MLP (→512→128). Transcriptome: 2-layer bottleneck
(→512→512→128) with dropout, since the input is ~978-d and highly correlated. Both
outputs are L2-normalised before the loss, so cosine similarity is the natural metric.

**Drug token.** `mean([z_structure(d)] + mean_i(z_tx(d, i)))`, L2-normalised. Constructed
from molecular and cellular measurements only, so it exists for drugs with zero clinical
records — the property that makes drug-holdout evaluation meaningful.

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
model**. This matches the manuscript's Fig. 9 annotations.

### Holdout semantics

```python
split = holdouts.drug_holdout(prescriptions, drug)      # one drug
split = holdouts.regimen_holdout(prescriptions, ["A","B"])  # a combination
```

Both reserve *all* recipients for testing. `regimen_holdout` requires every constituent to
be present, so a patient on `A` alone stays in training when `{A,B}` is held out — the
regimen, not the drug, is the unit. `assert_no_leakage` fails loudly on any overlap.

## 4. Population-level ADR model

Multi-output MLP over drugs, ten-fold CV, out-of-fold probabilities. Labels are sparse
(NaN where SIDER/MedDRA has no record), so the loss is a masked BCE; positives are
weighted by the training-fold class ratio. An HLT is *evaluable* only if the representation
covers ≥ 10 positive drugs for it. Comparisons across the three representations use the
HLTs shared by all three; the Friedman test gives average ranks and the Nemenyi /
Bonferroni–Dunn critical differences are computed from the studentised range.

## 5. Organoid response model

The model maps a patient's baseline state and one drug to that patient's expression of 978
landmark genes after exposure. Inputs are a frozen 1280-d cell state and a frozen 128-d
drug vector; the output is absolute log2 expression, and the predicted change is
`Δ = prediction − control`.

Interaction is windowed cross-attention rather than concatenation: the cell state is
unfolded into 79 overlapping windows (window 32, stride 16) that act as queries, the drug
vector is projected from 128 to 512 and unfolded into 31 windows that act as keys and
values, and each cell window attends over the drug windows. The attention map is 79 × 31;
the attended values flatten to 5056 and decode through the fusion block to 978 outputs.
Most capacity sits in fusion and decoding (≈63.5 M of 63.57 M parameters); the drug side
holds ≈66 k. A concatenation variant, `OrganoidPerturbationModel`, is kept as a compact
baseline.

Training minimises `MSE(prediction, target) + (1 − cos(Δpred, Δtrue))`, with Adam at
1e-4, batch 16, early stopping on validation mean per-row Pearson correlation of the
change, patience 10.

Holdouts are 20 random 20% row splits with 10% of the remainder for validation, subject to
at least one training row per drug and two per patient. Scoring is per gene: both the
predicted and observed changes have each patient's mean *training* response subtracted,
and the predicted side uses the model's own predictions, so a model that emits one profile
per patient scores zero. Per-gene correlations are averaged over splits and tested with a
sign-flip permutation over splits plus Benjamini–Hochberg control, against an empirical
seed-variation threshold (0.0497) measured by retraining the same representation with
different seeds. MSE is reported as an effect size.

The random row holdout is a completion setting — the same patient and drug may appear in
training and test — so it measures interpolation within the observed patient and drug
panels, not extrapolation to new drugs or new patients.

## 6. Statistics

| Test | Used for | Implementation |
|---|---|---|
| Friedman + Nemenyi / Bonferroni–Dunn | ADR representation ranks | `metrics.friedman_ranks`, `*_critical_difference` |
| Paired Wilcoxon + BH | per-SOC ADR differences | `metrics.wilcoxon_paired_pvalues`, `benjamini_hochberg` |
| Exact binomial sign test | MMC win rates | `metrics.binomial_sign_test` |
| Sign-flip permutation | organoid gene differences | `metrics.sign_flip_permutation` |
| Drug–HLT permutation | failure concordance | `evaluation.adverse_reactions.failure_concordance_enrichment` |
| Cox partial likelihood + log-rank | ΔPFS strata HRs | `evaluation.clinical_holdout.hazard_ratio_logrank` |

## 7. Determinism

`utils.set_seed` seeds Python, NumPy and PyTorch. Batch order uses a seeded
`torch.Generator` in alignment and a seeded `np.random.default_rng` in clinical training.
On CPU, a full demo run is bit-reproducible for a given seed; on CUDA/MPS, cuDNN/cuBLAS
non-determinism applies.
