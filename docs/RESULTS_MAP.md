# Methods → code map

Each subsection of the manuscript's Methods maps to a module, and each results figure to
an evaluation function. Numbers in the manuscript come from the restricted cohorts; the
functions here implement the same definitions and statistics so the analyses can be rerun
on the real data.

## Methods

| Manuscript section | Code |
|---|---|
| Study design and data sources | `docs/DATA.md`, `configs/config.yaml` |
| Contrastive learning of drug representations | `models/contrastive.py`, `training/contrastive.py` |
| Evaluation using patient laboratory-profile changes | `evaluation/clinical_profile.py` |
| Drug-level adverse reactions and clinical failures | `models/adverse_reactions.py`, `evaluation/adverse_reactions.py` |
| Patient-derived tumour organoid perturbation prediction | `models/organoid.py`, `evaluation/organoid.py` |
| Individualized clinical drug response prediction | `models/clinical.py`, `evaluation/clinical_holdout.py` |
| Immunotherapy outcomes | `evaluation/clinical_holdout.py` (`landmark_curve`) |
| Metabolic and cardiovascular drug-holdout evaluation | `data/holdouts.py`, `evaluation/clinical_holdout.py` (`win_rate_summary`) |
| Pan-cancer held-out-drug mortality evaluation | `evaluation/clinical_holdout.py` (`evaluate_drug_holdout`, `summarise_deltas`) |

## Results

| Figure / Table | Analysis | Function |
|---|---|---|
| Fig. 2C | matched vs cross-drug cosine similarity | `evaluation.alignment.compare_modalities` |
| Fig. 2D | cumulative matched vs cross similarity | `evaluation.alignment.cumulative_matched_vs_cross` |
| Fig. 2E | same drug / same MOA / different MOA similarity | `compare_modalities(..., moa_labels=)` |
| Fig. 2F | cross-modal retrieval recall@k | `evaluation.retrieval_purity.cross_modal_retrieval_report` |
| Fig. 3A–C | clinical-profile alignment | `evaluation.clinical_profile.align_drug_and_clinical_profiles` |
| Fig. 3D | ATC direction groups | `evaluation.clinical_profile.atc_direction_summary` |
| Fig. 3E–O | MOA neighbourhood purity & enrichment | `evaluation.retrieval_purity.moa_neighbourhood_report` |
| Fig. 4A | fraction of HLTs with AUROC > 0.6 | `evaluation.adverse_reactions.cross_validate_adr` |
| Fig. 4B | Friedman ranks + critical differences | `evaluation.adverse_reactions.compare_representations` |
| Fig. 4C–D | per-HLT AUROC / AUPR lift | `RepresentationResult.auroc`, `.aupr_lift` |
| Fig. 4E | per-SOC paired Wilcoxon, BH | `evaluation.adverse_reactions.soc_paired_tests` |
| Fig. 4F | signals per compound by percentile bin | `evaluation.adverse_reactions.percentile_bin_signals` |
| Fig. 4G | failure-item concordance enrichment | `evaluation.adverse_reactions.failure_concordance_enrichment` |
| Fig. 5a–d | per-gene organoid correlations | `evaluation.organoid.evaluate_splits`, `sign_flip_gene_tests`, `top_genes`; data via `data.organoid_ptc` |
| Fig. 6a–c | PFS/OS for held-out combinations | `evaluation.clinical_holdout.evaluate_drug_holdout`, `landmark_curve` |
| Fig. 7 | ADR AUROC in held-out combinations | `evaluate_drug_holdout` with `task="binary"` |
| Fig. 8 | ΔPFS regimen stratification | `evaluation.clinical_holdout.regimen_delta_pfs`, `kaplan_meier`, `hazard_ratio_logrank` |
| Fig. 9 | MMC drug-holdout, 168 + 54 sub-tasks | `evaluate_drug_holdout`, `summarise_deltas`, `win_rate_summary` |
| Table 1 | pan-cancer mortality per held-out drug | `summarise_deltas` (`overall` row) |

## Statistical definitions implemented

- **Δ convention**: `drug_informed − patient_only`, sign-corrected per metric so positive
  favours the drug-informed model (`MAE` and `Brier` are negated). See `METRIC_DIRECTION`.
- **Friedman average rank**: rank methods per HLT (1 = best AUROC), average across the
  HLTs shared by all three representations; Nemenyi and Bonferroni-Dunn critical
  differences at α = 0.05 (`metrics.py`).
- **Evaluable HLT**: at least ten positive drugs within that representation's coverage.
- **Win rate**: fraction of sub-tasks where Δ > 0; two-sided exact binomial sign test vs
  50% (`binomial_sign_test`).
- **Organoid seed-variation threshold**: genes count only if `|Δ|` exceeds the
  95th-percentile same-representation, different-seed variation (0.0497 in the paper).
- **Permutation nulls**: sign-flip for paired gene differences; drug–HLT reassignment for
  failure concordance; both seeded and reproducible.

## Notes on fidelity

- The manuscript reports PFS/OS AUROCs; `compute_metrics` implements the same for binary
  milestones (`task="binary"`), while `SurvivalHead` is provided for discrete-time hazard
  modelling at multiple horizons.
- Transcriptomic view aggregation is a mean over available profiles, matching the Methods
  wording ("aggregating the resulting embeddings"); the encoders themselves are
  MLP-based references, and the exact choice of encoder architecture is not specified in
  the manuscript.
- Organoid state in the paper is a frozen 1,280-d pretrained cell representation (UCE-LoRA
  of the control profile) and the drug side a frozen 128-d vector; both are passed in as
  tensors, so any pretrained embedding can be substituted. The model itself is
  `models.organoid.SlidingWindowPerturbationModel`: cell windows as queries, drug windows as
  keys/values, 5056-d fusion, 978 outputs, 63.6 M parameters of which the drug side is ~0.1%.
- Organoid evaluation is patient-centred with offsets taken from each patient's training
  rows, on both the predicted and observed side, so a drug-blind model scores zero.
