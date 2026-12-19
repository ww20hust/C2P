"""Target-indication clinical progression evaluation (Figure 4).

Outcome: progression from phase I to launch for 13,022 target-indication pairs
(1,436 genes, 670 MeSH indications). Three held-out settings reserve the
entity during model development:

``unseen_target``       every pair of a held-out gene is in test
``unseen_indication``   every pair of a held-out indication is in test
``unseen_pair``         individual target-indication pairs are held out

Each setting is evaluated with five grouped cross-validation folds; metrics are
averaged over folds and model seeds.

Metrics
-------
AUROC
    Discrimination of progressed vs non-progressed pairs.
Relative success (RS)
    Success rate of the top-k pairs by model score divided by the success rate
    of the remaining pairs. For model comparisons, k equals the number of
    genetically supported pairs (so the model and the binary genetic-support
    predictor select the same number of pairs).
Stratified success rate
    Within genetically supported pairs (and, separately, within unsupported
    pairs): the success rate overall and among the top 20% by model score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..metrics import roc_auc


SETTINGS = ("unseen_target", "unseen_indication", "unseen_pair")


@dataclass
class ProgressionConfig:
    n_folds: int = 5
    n_seeds: int = 3
    epochs: int = 60
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 256
    dropout: float = 0.2
    top_fraction: float = 0.2
    device: str = "cpu"
    seed: int = 0


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def relative_success(y_true: np.ndarray, score: np.ndarray, k: int | None = None) -> float:
    """Success rate of the top-k scored pairs divided by the rest.

    ``k`` defaults to the number of positive (progressed) pairs, which is the
    prevalence-matched choice; the paper sets k to the number of genetically
    supported pairs when comparing with the genetic-support predictor.
    """
    y_true = np.asarray(y_true).astype(float)
    score = np.asarray(score, dtype=float)
    k = int(y_true.sum()) if k is None else int(k)
    k = max(1, min(k, len(y_true) - 1))
    order = np.argsort(-score, kind="mergesort")
    top, rest = y_true[order[:k]], y_true[order[k:]]
    rest_rate = rest.mean() if len(rest) else 0.0
    return float(top.mean() / rest_rate) if rest_rate > 0 else float("nan")


def stratified_success(
    y_true: np.ndarray, score: np.ndarray, supported: np.ndarray, top_fraction: float = 0.2
) -> dict:
    """Success rates within genetic-support strata (Figure 4c-d)."""
    y_true = np.asarray(y_true).astype(float)
    score = np.asarray(score, dtype=float)
    supported = np.asarray(supported).astype(bool)
    out = {}
    for name, mask in (("supported", supported), ("unsupported", ~supported)):
        y, s = y_true[mask], score[mask]
        if len(y) == 0:
            out[name] = {"n": 0, "overall": float("nan"), "top_fraction": top_fraction, "top": float("nan")}
            continue
        k = max(1, int(round(len(y) * top_fraction)))
        top = np.argsort(-s, kind="mergesort")[:k]
        out[name] = {
            "n": int(len(y)),
            "overall": float(y.mean()),
            "top_fraction": top_fraction,
            "top": float(y[top].mean()),
        }
    return out


def genetic_support_baseline(y_true: np.ndarray, supported: np.ndarray) -> dict:
    """Binary genetic-support status used alone as a predictor (Figure 4a-b)."""
    y_true = np.asarray(y_true).astype(float)
    supported = np.asarray(supported).astype(bool)
    score = supported.astype(float)
    rate_sup = y_true[supported].mean() if supported.any() else float("nan")
    rate_unsup = y_true[~supported].mean() if (~supported).any() else float("nan")
    return {
        "auroc": roc_auc(y_true, score),
        "rs_supported_vs_unsupported": float(rate_sup / rate_unsup) if rate_unsup > 0 else float("nan"),
    }


def top20_within_supported_vs_all_unsupported(
    y_true: np.ndarray, score: np.ndarray, supported: np.ndarray, top_fraction: float = 0.2
) -> float:
    """RS of the top 20% of supported pairs against all unsupported pairs."""
    y_true = np.asarray(y_true).astype(float)
    supported = np.asarray(supported).astype(bool)
    score = np.asarray(score, dtype=float)
    y_sup, s_sup = y_true[supported], score[supported]
    k = max(1, int(round(len(y_sup) * top_fraction)))
    top = np.argsort(-s_sup, kind="mergesort")[:k]
    unsup_rate = y_true[~supported].mean() if (~supported).any() else float("nan")
    return float(y_sup[top].mean() / unsup_rate) if unsup_rate > 0 else float("nan")


# --------------------------------------------------------------------------- #
# Grouped folds
# --------------------------------------------------------------------------- #
def grouped_folds(groups: np.ndarray, n_folds: int = 5, seed: int = 0) -> list[np.ndarray]:
    """Assign whole groups to folds; returns the test index array per fold."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    perm = rng.permutation(unique)
    fold_of_group = {g: i % n_folds for i, g in enumerate(perm)}
    fold_ids = np.array([fold_of_group[g] for g in groups])
    return [np.where(fold_ids == f)[0] for f in range(n_folds)]


def setting_groups(targets: np.ndarray, indications: np.ndarray, setting: str) -> np.ndarray:
    if setting == "unseen_target":
        return targets
    if setting == "unseen_indication":
        return indications
    if setting == "unseen_pair":
        return np.array([f"{t}||{i}" for t, i in zip(targets, indications)])
    raise ValueError(f"Unknown setting {setting!r}; expected one of {SETTINGS}")


# --------------------------------------------------------------------------- #
# Model fitting
# --------------------------------------------------------------------------- #
def _fit_predict(
    x_target: np.ndarray,
    x_indication: np.ndarray,
    x_extra: np.ndarray | None,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: ProgressionConfig,
    seed: int,
) -> np.ndarray:
    from ..models.target_indication import TargetIndicationModel

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = cfg.device
    extra_dim = 0 if x_extra is None else x_extra.shape[1]
    model = TargetIndicationModel(
        target_dim=x_target.shape[1], indication_dim=x_indication.shape[1],
        hidden=cfg.hidden, dropout=cfg.dropout, extra_dim=extra_dim,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    pos_weight = torch.tensor(float((len(train_idx) - y[train_idx].sum()) / max(y[train_idx].sum(), 1)), device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    xt = torch.as_tensor(x_target, dtype=torch.float32)
    xi = torch.as_tensor(x_indication, dtype=torch.float32)
    xe = None if x_extra is None else torch.as_tensor(x_extra, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)

    for _ in range(cfg.epochs):
        model.train()
        order = rng.permutation(train_idx)
        for s in range(0, len(order), cfg.batch_size):
            idx = order[s : s + cfg.batch_size]
            opt.zero_grad()
            logits = model(xt[idx].to(dev), xi[idx].to(dev), None if xe is None else xe[idx].to(dev))
            loss_fn(logits, yt[idx].to(dev)).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(xt[test_idx].to(dev), xi[test_idx].to(dev), None if xe is None else xe[test_idx].to(dev))
    return torch.sigmoid(logits).cpu().numpy()


@dataclass
class ProgressionResult:
    model: str
    setting: str
    auroc_mean: float
    auroc_sd: float
    rs_mean: float
    rs_sd: float
    stratified: dict
    rs_top20_supported_vs_unsupported: float
    fold_auroc: list[float]

    def as_dict(self) -> dict:
        return {
            "model": self.model, "setting": self.setting,
            "auroc": self.auroc_mean, "auroc_sd": self.auroc_sd,
            "rs": self.rs_mean, "rs_sd": self.rs_sd,
            "rs_top20_supported_vs_unsupported": self.rs_top20_supported_vs_unsupported,
            "stratified": self.stratified,
            "fold_auroc": self.fold_auroc,
        }


def evaluate_target_indication(
    target_repr: np.ndarray,
    indication_repr: np.ndarray,
    y: np.ndarray,
    target_ids: np.ndarray,
    indication_ids: np.ndarray,
    supported: np.ndarray,
    genetic_text_repr: np.ndarray | None = None,
    cfg: ProgressionConfig | None = None,
    model_name: str = "target_indication",
) -> list[ProgressionResult]:
    """Five-fold grouped CV in each held-out setting, averaged over seeds.

    ``target_repr`` is the (n_targets, d) aligned target representation indexed
    by ``target_ids`` per pair; ``indication_repr`` likewise per indication.
    ``genetic_text_repr`` (n_pairs, d) switches on the genetic-support-input
    model.
    """
    cfg = cfg or ProgressionConfig()
    y = np.asarray(y).astype(float)
    supported = np.asarray(supported).astype(bool)
    x_target = np.asarray(target_repr, dtype=np.float32)[target_ids]
    x_indication = np.asarray(indication_repr, dtype=np.float32)[indication_ids]
    k_supported = int(supported.sum())
    use_extra = genetic_text_repr is not None
    results: list[ProgressionResult] = []

    for setting in SETTINGS:
        groups = setting_groups(np.asarray(target_ids), np.asarray(indication_ids), setting)
        folds = grouped_folds(groups, cfg.n_folds, seed=cfg.seed)
        fold_aurocs, fold_rs = [], []
        strat_acc: dict[str, list[dict]] = {}
        rs20 = []
        for f, test_idx in enumerate(folds):
            train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
            seed_scores = []
            for seed in range(cfg.n_seeds):
                seed_scores.append(
                    _fit_predict(x_target, x_indication, genetic_text_repr if use_extra else None,
                                 y, train_idx, test_idx, cfg, seed=1000 * seed + f)
                )
            score = np.mean(seed_scores, axis=0)
            fold_aurocs.append(roc_auc(y[test_idx], score))
            # k equals the number of genetically supported pairs in the evaluation
            # set; cap at half the fold so the "remaining pairs" group is non-empty
            k_fold = min(k_supported, max(1, len(test_idx) // 2))
            fold_rs.append(relative_success(y[test_idx], score, k=k_fold))
            rs20.append(top20_within_supported_vs_all_unsupported(y[test_idx], score, supported[test_idx]))
            st = stratified_success(y[test_idx], score, supported[test_idx], cfg.top_fraction)
            for key in ("supported", "unsupported"):
                strat_acc.setdefault(key, []).append(st[key])
        results.append(
            ProgressionResult(
                model=model_name, setting=setting,
                auroc_mean=float(np.mean(fold_aurocs)), auroc_sd=float(np.std(fold_aurocs)),
                rs_mean=float(np.nanmean(fold_rs)), rs_sd=float(np.nanstd(fold_rs)),
                stratified={k: {
                    "overall": float(np.mean([d["overall"] for d in v])),
                    "top_fraction": cfg.top_fraction,
                    "top": float(np.mean([d["top"] for d in v])),
                } for k, v in strat_acc.items()},
                rs_top20_supported_vs_unsupported=float(np.nanmean(rs20)),
                fold_auroc=[float(a) for a in fold_aurocs],
            )
        )
    return results
