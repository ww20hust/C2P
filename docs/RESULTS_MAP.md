# Methods → code map

Each subsection of the manuscript's Methods maps to a module, and each results figure to
an evaluation function. Numbers in the manuscript come from the restricted cohorts; the
functions here implement the same definitions and statistics so the analyses can be rerun
on the real data.

Figure numbers follow the current manuscript: Fig. 1 framework, Fig. 2 four-view
alignment, Fig. 3 clinical laboratory alignment and MOA, Fig. 4 target–indication
progression, Fig. 5 ADR prediction and clinical failure, Fig. 6 organoid response,
Fig. 7 cancer-treatment outcomes, Fig. 8 ADR toxicity categories (Supplementary Fig. 1 for
individual ADRs), Fig. 9 ΔPFS regimen stratification, Fig. 10 metabolic/cardiovascular
drug holdouts, Table 1 pan-cancer mortality.

## Methods

| Manuscript section | Code |
|---|---|
| Study design and data sources | `docs/DATA.md`, `configs/config.yaml` |
| Contrastive learning of drug and target representations (four views) | `models/contrastive.py`, `training/contrastive.py` |
| Evaluation using patient laboratory-profile changes | `evaluation/clinical_profile.py` |
| Drug-level adverse reactions and clinical failures | `models/adverse_reactions.py`, `evaluation/adverse_reactions.py` |
| Patient-derived tumour organoid perturbation prediction | `models/organoid.py`, `evaluation/organoid.py` |
| Individualized clinical drug response prediction | `models/clinical.py`, `evaluation/clinical_holdout.py` |
| Cancer treatment outcomes (PFS, OS, ADR windows) | `evaluation/clinical_holdout.py` (`landmark_curve`) |
| Metabolic and cardiovascular drug-holdout evaluation | `data/holdouts.py`, `evaluation/clinical_holdout.py` (`win_rate_summary`) |
| Pan-cancer held-out-drug mortality evaluation | `evaluation/clinical_holdout.py` (`evaluate_drug_holdout`, `summarise_deltas`) |
| Target–indication clinical progression (Methods: four-view alignment analysis) | `models/target_indication.py`, `evaluation/target_indication.py` |

## Results

| Figure / Table | Analysis | Function |
|---|---|---|
| Fig. 2a–b | dataset composition; PCA of the four views | input tables in `data/`; `docs/DATA.md` §8 |
| Fig. 2c | matched vs random cosine similarity (3 comparisons) | `evaluation.alignment.compare_four_views` |
| Fig. 2d, f | per-cell-line AUROC for the two profile comparisons | `compare_pair(..., cell_line_of_pair=)` |
| Fig. 2e | matched − random difference, bootstrap CI, Cohen's d | `PairComparison.diff_mean`, `.diff_ci_*`, `.cohens_d` |
| Fig. 2g | median percentile rank and mean reciprocal rank | `PairComparison.median_percentile_rank`, `.mean_reciprocal_rank` |
| Fig. 3a–c | clinical-profile alignment | `evaluation.clinical_profile.align_drug_and_clinical_profiles` |
| Fig. 3d | ATC direction groups | `evaluation.clinical_profile.atc_direction_summary` |
| Fig. 3e–o | MOA neighbourhood purity & enrichment (7,856-drug pool) | `evaluation.retrieval_purity.moa_neighbourhood_report` |
| Fig. 4a | relative success (RS) by strategy, three held-out settings | `evaluation.target_indication.relative_success`, `evaluate_target_indication` |
| Fig. 4b | AUROC, including genetic-support status alone | `genetic_support_baseline`, `evaluate_target_indication` |
| Fig. 4c–d | success rate within / without genetic support, top 20% | `stratified_success`, `top20_within_supported_vs_all_unsupported` |
| Fig. 5a | fraction of HLTs with AUROC > 0.6 | `evaluation.adverse_reactions.cross_validate_adr` |
| Fig. 5b | Friedman ranks + critical differences | `evaluation.adverse_reactions.compare_representations` |
| Fig. 5c–d | per-HLT AUROC / AUPR lift | `RepresentationResult.auroc`, `.aupr_lift` |
| Fig. 5e | per-SOC paired Wilcoxon, BH (21 SOCs) | `evaluation.adverse_reactions.soc_paired_tests` |
| Fig. 5f | signals per compound by percentile bin | `evaluation.adverse_reactions.percentile_bin_signals` |
| Fig. 5g | failure-item concordance enrichment (HLT, HLGT, SOC matching) | `evaluation.adverse_reactions.failure_concordance_enrichment` |
| Fig. 6a–d | per-gene organoid correlations | `scripts/run_demo.py` (train and test) or `scripts/run_demo_inference.py` (from `weights/ptc/`) on the bundled PTC data (`data.ptc_bundle`): `training.organoid.train_ptc_arm`, `models.organoid_checkpoint`, `evaluation.organoid.split_gene_metrics`, `gene_contrast`, `noise_floor_from`, `figures.figure_organoid`; outputs in `results/ptc/` and `results/ptc_inference/` (aligned vs structure: r increased 697, decreased 271, significantly increased 187, significantly decreased 31 of 978 genes) |
| Fig. 7a–b | 6/12-month PFS for held-out immunotherapy regimens; landmark curve | `evaluation.clinical_holdout.evaluate_drug_holdout`, `landmark_curve` |
| Fig. 7c | 6/12-month OS, pooled eligible held-out treatments | `evaluate_drug_holdout` with OS endpoints |
| Fig. 7d–h | ADR AUROC across 14/28/56/112-day windows; patient-random vs unseen-treatment | `evaluate_drug_holdout` with `task="binary"` |
| Fig. 8 | ADR toxicity categories, 13 categories (Supplementary Fig. 1: 39 ADRs) | category aggregation of per-ADR AUROCs |
| Fig. 9 | ΔPFS regimen stratification | `evaluation.clinical_holdout.regimen_delta_pfs`, `kaplan_meier`, `hazard_ratio_logrank` |
| Fig. 10 | MMC drug-holdout, 168 + 54 sub-tasks | `evaluate_drug_holdout`, `summarise_deltas`, `win_rate_summary` |
| Table 1 | pan-cancer mortality per held-out drug | `summarise_deltas` (`overall` row) |

## Statistical definitions implemented

- **Δ convention**: `drug_informed − patient_only`, sign-corrected per metric so positive
  favours the drug-informed model (`MAE` and `Brier` are negated). See `METRIC_DIRECTION`.
- **Matched vs random AUROC (Fig. 2)**: pool the cosine similarities of matched pairs
  (label 1) and random non-matched pairs (label 0); AUROC is the probability a matched
  pair scores higher.
- **Cohen's d (Fig. 2e)**: (mean matched − mean random) / pooled SD; bootstrap 95% CI on
  the difference.
- **Relative success (RS, Fig. 4)**: success rate of the top-k scored pairs divided by
  the remaining pairs; k equals the number of genetically supported pairs.
- **Friedman average rank**: rank methods per HLT (1 = best AUROC), average across the
  HLTs shared by all three representations; Nemenyi and Bonferroni-Dunn critical
  differences at α = 0.05 (`metrics.py`).
- **Evaluable HLT**: at least ten positive drugs within that representation's coverage.
- **Win rate**: fraction of sub-tasks where Δ > 0; two-sided exact binomial sign test vs
  50% (`binomial_sign_test`).
- **Organoid seed-noise floor**: 95th percentile of `|Δr|` between two seeds of the
  structure arm; genes count only if `|Δr|` exceeds it and `q < 0.05` (0.0497 in the
  manuscript for the patient-centred readout).
- **Permutation nulls**: sign-flip for paired gene differences; drug–HLT reassignment for
  failure concordance; both seeded and reproducible.

## Notes on fidelity

- The manuscript reports PFS/OS AUROCs; `compute_metrics` implements the same for binary
  milestones (`task="binary"`), while `SurvivalHead` is provided for discrete-time hazard
  modelling at multiple horizons.
- Alignment encoders are the reference MLP/sequence-profile heads; the protein-side
  sequence-similarity graph is an optional `graph` module on `ProteinEncoder` because it
  depends on the protein–protein similarity graph built from the data.
- Organoid state in the paper is a frozen 1,280-d pretrained cell representation (UCE-LoRA
  of the control profile) and the drug side a frozen 128-d vector; both are passed in as
  tensors, so any pretrained embedding can be substituted. The model is
  `models.organoid.SlidingWindowPerturbationModel`: cell windows as queries, drug windows as
  keys/values, 5056-d fusion, 978 outputs, 63.57 M parameters of which the drug side is
  ~0.1%. The structure-only arm is a fixed structure embedding presented at the same
  input width (`PerturbationDims.structure_only()`).
- Organoid evaluation is patient-centred with offsets taken from each patient's training
  rows, on both the predicted and observed side, so a drug-blind model scores zero. The
  bundled PTC inputs (`data/ptc/ptc_inputs.npz`: control and perturbed expression, control
  UCE-LoRA embeddings, structure-only and aligned drug vectors) and the 20 frozen splits
  ship with the repository, so `scripts/run_demo.py` runs the full organoid protocol without
  a download.
