"""Population-level adverse-reaction prediction and clinical-failure analysis
(Figure 4).

Pipeline
--------
1. Ten-fold CV of a multi-output MLP over drugs; out-of-fold AUROC per HLT.
2. Evaluable HLTs need >= 10 positive drugs *within that representation's
   coverage* (848 for integrated/structure, 834 for transcriptome).
3. Friedman average ranks over shared HLTs, with Nemenyi and Bonferroni-Dunn
   critical differences at alpha = 0.05.
4. Paired Wilcoxon signed-rank tests across HLTs within each system organ
   class, BH-corrected across classes.
5. Failure-compound signal counting and permutation-null enrichment at the
   90th, 95th and 99th percentile thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..metrics import (
    aupr_lift,
    benjamini_hochberg,
    bonferroni_dunn_critical_difference,
    friedman_ranks,
    nemenyi_critical_difference,
    roc_auc,
    wilcoxon_paired_pvalues,
)
from ..models.adverse_reactions import MultiOutputMLP, evaluable_terms, masked_bce_loss, predict_proba


@dataclass
class ADRConfig:
    hidden: int = 256
    n_layers: int = 2
    dropout: float = 0.3
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    n_folds: int = 10
    min_positives: int = 10
    device: str = "cpu"
    seed: int = 0


@dataclass
class RepresentationResult:
    name: str
    auroc: np.ndarray  # per HLT, NaN where not evaluable
    aupr_lift: np.ndarray
    evaluable: np.ndarray  # bool mask over HLTs
    n_evaluable: int
    fraction_auroc_above: float  # fraction of evaluable HLTs with AUROC > threshold


def cross_validate_adr(
    features: np.ndarray,
    labels: np.ndarray,
    observed: np.ndarray,
    coverage: np.ndarray,
    name: str,
    cfg: ADRConfig | None = None,
    auroc_threshold: float = 0.6,
) -> RepresentationResult:
    """Ten-fold CV returning out-of-fold AUROC and AUPR lift per HLT."""
    cfg = cfg or ADRConfig()
    rng = np.random.default_rng(cfg.seed)
    n_drugs, n_terms = labels.shape

    x = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(np.nan_to_num(labels), dtype=torch.float32)
    m = torch.as_tensor(observed, dtype=torch.float32)

    oof = np.full((n_drugs, n_terms), np.nan)
    folds = np.array_split(rng.permutation(n_drugs), cfg.n_folds)
    for i, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(np.arange(n_drugs), test_idx)
        model = MultiOutputMLP(features.shape[1], n_terms, cfg.hidden, cfg.n_layers, cfg.dropout)
        model.to(cfg.device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        for _ in range(cfg.epochs):
            model.train()
            order = rng.permutation(train_idx)
            for s in range(0, len(order), cfg.batch_size):
                idx = order[s : s + cfg.batch_size]
                opt.zero_grad()
                logits = model(x[idx].to(cfg.device))
                loss = masked_bce_loss(logits, y[idx].to(cfg.device), m[idx].to(cfg.device))
                loss.backward()
                opt.step()
        preds = predict_proba(model, x[torch.as_tensor(test_idx)], cfg.batch_size)
        oof[test_idx] = preds

    auroc = np.full(n_terms, np.nan)
    lift = np.full(n_terms, np.nan)
    for j in range(n_terms):
        col = labels[coverage, j]
        mask = observed[coverage, j] > 0
        pred = oof[coverage, j][mask]
        tgt = col[mask]
        if np.isfinite(tgt).all() and 0 < tgt.sum() < len(tgt):
            auroc[j] = roc_auc(tgt, pred)
            lift[j] = aupr_lift(tgt, pred)

    evaluable = evaluable_terms(labels, coverage, cfg.min_positives)
    evoked = auroc[evaluable]
    return RepresentationResult(
        name=name,
        auroc=auroc,
        aupr_lift=lift,
        evaluable=evaluable,
        n_evaluable=int(len(evaluable)),
        fraction_auroc_above=float(np.mean(evoked > auroc_threshold)),
    )


@dataclass
class FriedmanReport:
    average_ranks: dict[str, float]
    q: float
    p: float
    n_terms: int
    nemenyi_cd: float
    bonferroni_dunn_cd: float


def compare_representations(results: list[RepresentationResult]) -> FriedmanReport:
    """Friedman ranks across HLTs shared by all representations (Figure 4B)."""
    names = [r.name for r in results]
    shared = np.ones(len(results[0].auroc), dtype=bool)
    for r in results:
        shared &= np.isfinite(r.auroc)
    scores = np.column_stack([r.auroc[shared] for r in results])
    avg, q, p = friedman_ranks(scores)
    k, n = scores.shape[1], scores.shape[0]
    return FriedmanReport(
        average_ranks={name: float(a) for name, a in zip(names, avg)},
        q=q,
        p=p,
        n_terms=int(n),
        nemenyi_cd=nemenyi_critical_difference(k, n),
        bonferroni_dunn_cd=bonferroni_dunn_critical_difference(k, n),
    )


def soc_paired_tests(
    integrated: RepresentationResult,
    comparator: RepresentationResult,
    term_to_soc: np.ndarray,
) -> dict[str, dict]:
    """Figure 4E: BH-corrected paired Wilcoxon per system organ class."""
    valid = np.isfinite(integrated.auroc) & np.isfinite(comparator.auroc)
    socs = [s for s in np.unique(term_to_soc) if s is not None]
    pvals, stats = [], {}
    for soc in socs:
        mask = valid & (term_to_soc == soc)
        if mask.sum() < 10:
            stats[soc] = {"n": int(mask.sum()), "median_diff": float("nan"), "p": float("nan")}
            pvals.append(float("nan"))
            continue
        diff = integrated.auroc[mask] - comparator.auroc[mask]
        p = wilcoxon_paired_pvalues(
            integrated.auroc[mask][:, None], comparator.auroc[mask][:, None]
        )[0]
        stats[soc] = {"n": int(mask.sum()), "median_diff": float(np.median(diff)), "p": p}
        pvals.append(p)
    qvals = benjamini_hochberg(np.array([p if np.isfinite(p) else 1.0 for p in pvals]))
    for soc, qv in zip(socs, qvals):
        stats[soc]["q"] = float(qv)
    n_sig = sum(1 for s in stats.values() if s.get("q", 1.0) < 0.05 and s["median_diff"] > 0)
    n_positive = sum(1 for s in stats.values() if np.isfinite(s["median_diff"]) and s["median_diff"] > 0)
    return {"per_soc": stats, "n_positive_median": n_positive, "n_significant_positive": n_sig}


def percentile_bin_signals(
    oof_probabilities: np.ndarray,
    hlt_names: list[str],
    score_thresholds: np.ndarray,
    edges: np.ndarray,
) -> np.ndarray:
    """Mean predicted signals per compound within percentile bins.

    A "signal" for a drug is an HLT whose predicted probability exceeds the
    given percentile threshold over the screened drug space.
    """
    signal_counts = (oof_probabilities[:, :, None] > score_thresholds[None, None, :]).sum(axis=1)
    # signal_counts: (n_drugs, n_thresholds)
    binned = []
    for j in range(signal_counts.shape[1]):
        binned.append(signal_counts[:, j])
    return np.stack(binned, axis=1)


def failure_concordance_enrichment(
    predicted_signals: np.ndarray,
    failure_items: list[tuple[int, int]],
    matching_matrix: np.ndarray,
    threshold_masks: np.ndarray,
    n_permutations: int = 5000,
    seed: int = 0,
) -> dict:
    """Figure 4G: enrichment of documented failure items among top predictions.

    ``predicted_signals``: (n_drugs, n_hlts) binary/scores.
    ``failure_items``: list of (drug_index, hlt_index) documented items.
    ``matching_matrix``: (n_hlts, n_hlts) bool, True where two HLTs "match" at
    the chosen terminology level (same/associated HLT, same HLGT, same SOC).
    ``threshold_masks``: (n_drugs, n_hlts, n_thresholds) bool, whether the
    predicted probability for (drug, hlt) passes each percentile threshold.
    """
    rng = np.random.default_rng(seed)
    n_drugs = threshold_masks.shape[0]
    n_levels = threshold_masks.shape[2]
    observed = np.zeros(n_levels)
    for drug_i, hlt_j in failure_items:
        for t in range(n_levels):
            hits = matching_matrix[hlt_j] & threshold_masks[drug_i, :, t]
            observed[t] += bool(hits.any())

    null = np.zeros((n_permutations, n_levels))
    drugs = [d for d, _ in failure_items]
    hlts = [h for _, h in failure_items]
    for p in range(n_permutations):
        perm_drugs = rng.permutation(drugs)
        perm_hlts = rng.permutation(hlts)
        for drug_i, hlt_j in zip(perm_drugs, perm_hlts):
            for t in range(n_levels):
                if (matching_matrix[hlt_j] & threshold_masks[drug_i, :, t]).any():
                    null[p, t] += 1

    expected = null.mean(axis=0)
    enrichment = observed / np.clip(expected, 1e-9, None)
    pvals = (np.sum(null >= observed) + 1) / (n_permutations + 1)
    return {
        "observed": observed.tolist(),
        "expected": expected.tolist(),
        "enrichment": enrichment.tolist(),
        "pvalue": pvals.tolist(),
        "n_items": len(failure_items),
    }
