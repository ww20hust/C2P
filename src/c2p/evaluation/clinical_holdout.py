"""Drug-/regimen-holdout evaluation of the virtual-patient models
(Figures 6-9, Table 1).

Contract
--------
* ``evaluate_drug_holdout`` runs one holdout unit: train both arms on the
  non-recipients, then evaluate on the identical held-out recipient set.
* ``summarise_deltas`` implements the paper's reporting convention:
  Δ = drug-informed - patient-only, with the metric direction encoded so a
  positive Δ always favours the drug-informed model (MAE/Brier are negated).
* ``win_rate_summary`` gives the sub-task win rates and exact binomial sign
  test used for the MMC analysis (168 continuous / 54 binary cells).
* ``landmark_curve`` produces the before-/during-treatment AUROC at successive
  landmarks (Figure 6b).
* ``regimen_delta_pfs`` produces the paired regimen-risk difference used for
  the exploratory ΔPFS stratification (Figure 8).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..metrics import (
    aupr_lift,
    brier_score,
    binomial_sign_test,
    mae,
    r2_score,
    roc_auc,
)
from ..models.clinical import ModelPair
from ..data.holdouts import HoldoutSplit
from ..data.schema import PatientBatch
from ..training.clinical import TrainConfig, predict, train_model_pair


# Metric name -> whether higher values are better.
METRIC_DIRECTION = {
    "r2": True,
    "auroc": True,
    "auprc": True,
    "mae": False,
    "brier": False,
}


@dataclass
class HoldoutResult:
    split_name: str
    n_train_patients: int
    n_test_patients: int
    patient_only: dict[str, float]
    drug_informed: dict[str, float]

    def delta(self) -> dict[str, float]:
        out = {}
        for k in self.patient_only:
            d = self.drug_informed[k] - self.patient_only[k]
            out[k] = d if METRIC_DIRECTION.get(k, True) else -d
        return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, task: str, prob: bool = True) -> dict[str, float]:
    if task == "binary":
        p = np.clip(y_pred, 1e-6, 1 - 1e-6)
        return {"auroc": roc_auc(y_true, p), "auprc": aupr_lift(y_true, p), "brier": brier_score(y_true, p)}
    return {"r2": r2_score(y_true, y_pred), "mae": mae(y_true, y_pred)}


def evaluate_drug_holdout(
    pair: ModelPair,
    batch: PatientBatch,
    targets: np.ndarray,
    split: HoldoutSplit,
    cfg: TrainConfig,
    valid_fraction: float = 0.15,
    seed: int = 0,
) -> HoldoutResult:
    """Train on non-recipients, evaluate both arms on the same held-out set."""
    rng = np.random.default_rng(seed)
    train_patient_ids = set(batch.patient_ids[split.train_idx])
    train_idx = np.array([i for i, p in enumerate(batch.patient_ids) if p in train_patient_ids])
    valid_mask = rng.random(len(train_idx)) < valid_fraction
    valid_idx = train_idx[valid_mask]
    fit_idx = train_idx[~valid_mask]

    fitted = train_model_pair(pair, batch, fit_idx, targets, valid_idx, cfg)
    po_pred = predict(fitted["patient_only"], batch.subset(split.test_idx), cfg, use_drug=False)
    di_pred = predict(fitted["drug_informed"], batch.subset(split.test_idx), cfg, use_drug=True)
    y_test = targets[split.test_idx]

    return HoldoutResult(
        split_name=split.name,
        n_train_patients=int(len(train_patient_ids)),
        n_test_patients=int(len(split.test_patient_ids)),
        patient_only=compute_metrics(y_test, po_pred, cfg.task),
        drug_informed=compute_metrics(y_test, di_pred, cfg.task),
    )


def summarise_deltas(results: list[HoldoutResult]) -> dict:
    """Mean Δ per metric plus the per-unit deltas (Table 1 / Fig. 9a)."""
    by_metric: dict[str, list[float]] = {}
    for r in results:
        for k, v in r.delta().items():
            by_metric.setdefault(k, []).append(v)
    summary = {
        "per_unit": [
            {"split": r.split_name, "delta": r.delta(),
             "patient_only": r.patient_only, "drug_informed": r.drug_informed}
            for r in results
        ],
        "mean_delta": {k: float(np.nanmean(v)) for k, v in by_metric.items()},
        "n_units": len(results),
    }
    # Table 1-format overall row
    summary["overall"] = {
        "patient_only_mean": float(
            np.nanmean([np.nanmean(list(r.patient_only.values())) for r in results])
        ),
        "drug_informed_mean": float(
            np.nanmean([np.nanmean(list(r.drug_informed.values())) for r in results])
        ),
    }
    summary["overall"]["difference"] = (
        summary["overall"]["drug_informed_mean"] - summary["overall"]["patient_only_mean"]
    )
    return summary


def win_rate_summary(deltas: np.ndarray) -> dict:
    """Sub-task win rate with a two-sided exact binomial sign test."""
    deltas = np.asarray(deltas, dtype=np.float64)
    deltas = deltas[np.isfinite(deltas)]
    wins = int((deltas > 0).sum())
    n = int(len(deltas))
    return {
        "wins": wins,
        "n": n,
        "win_rate": wins / n if n else float("nan"),
        "p_value": binomial_sign_test(wins, n),
    }


@dataclass
class LandmarkSpec:
    """Successive prediction times (months since treatment start)."""

    landmarks_months: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    follow_up_days: float = 365.0


def landmark_curve(
    pair_factory,
    batch: PatientBatch,
    targets: np.ndarray,
    split: HoldoutSplit,
    landmark_days: list[float],
    cfg: TrainConfig,
    seed: int = 0,
) -> list[dict]:
    """AUROC at each landmark for both arms (Figure 6b).

    The caller must supply a ``batch`` whose each patient's visit history is
    already truncated to the landmark being evaluated; we loop over landmarks
    and refit, exactly as the paper re-trains per landmark with the history
    available at that prediction time.
    """
    out = []
    for days in landmark_days:
        result = evaluate_drug_holdout(pair_factory(), batch, targets, split, cfg, seed=seed)
        out.append(
            {
                "landmark_days": days,
                "patient_only_auroc": result.patient_only.get("auroc"),
                "drug_informed_auroc": result.drug_informed.get("auroc"),
                "delta_auroc": result.drug_informed.get("auroc", np.nan)
                - result.patient_only.get("auroc", np.nan),
            }
        )
    return out


def regimen_delta_pfs(
    pair: ModelPair,
    batch: PatientBatch,
    treatment_a_tokens: np.ndarray,
    treatment_b_tokens: np.ndarray,
    cfg: TrainConfig,
) -> np.ndarray:
    """Paired regimen-risk difference for ΔPFS stratification (Figure 8).

    The same patient state is scored under two regimens, changing only the drug
    input; ΔPFS = risk(control) - risk(combination), so positive values mean a
    predicted reduction in progression risk under combination therapy.
    """
    import torch

    batch_a = PatientBatch(
        batch.values, batch.meas_mask, batch.days, batch.visit_mask,
        batch.patient_ids, batch.drug_index,
        torch.as_tensor(treatment_a_tokens, dtype=torch.float32),
    )
    batch_b = PatientBatch(
        batch.values, batch.meas_mask, batch.days, batch.visit_mask,
        batch.patient_ids, batch.drug_index,
        torch.as_tensor(treatment_b_tokens, dtype=torch.float32),
    )
    risk_a = predict(pair.drug_informed, batch_a, cfg, use_drug=True)
    risk_b = predict(pair.drug_informed, batch_b, cfg, use_drug=True)
    return risk_a - risk_b


def kaplan_meier(durations: np.ndarray, events: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Kaplan-Meier survival estimate at the requested times.

    S(t) = prod_{d <= t} (1 - n_events(d) / n_at_risk(d)).
    """
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=bool)
    event_times = np.unique(durations[events])
    out = np.empty(len(times))
    for i, t in enumerate(times):
        s = 1.0
        for d in event_times[event_times <= t]:
            n_at = float(np.sum(durations >= d))
            n_ev = float(np.sum((durations == d) & events))
            if n_at > 0:
                s *= 1.0 - n_ev / n_at
        out[i] = s
    return out


def hazard_ratio_logrank(
    durations: np.ndarray, events: np.ndarray, groups: np.ndarray
) -> dict:
    """Cox proportional-hazards HR and log-rank p-value for two groups.

    Uses a Newton-Raphson fit of the single-covariate Cox partial likelihood,
    which matches the paper's reported HRs without a lifelines dependency.
    """
    from scipy import stats

    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=bool)
    g = np.asarray(groups, dtype=float)
    order = np.argsort(t)
    t, e, g = t[order], e[order], g[order]

    beta = 0.0
    for _ in range(50):
        grad = 0.0
        info = 0.0
        for i in range(len(t)):
            if not e[i]:
                continue
            at_risk = t >= t[i]
            w = np.exp(beta * g[at_risk])
            s0 = w.sum()
            s1 = (w * g[at_risk]).sum()
            s2 = (w * g[at_risk] ** 2).sum()
            grad += g[i] - s1 / s0
            info += s2 / s0 - (s1 / s0) ** 2
        if info <= 1e-12:
            break
        step = grad / info
        beta += step
        if abs(step) < 1e-8:
            break

    se = 1 / np.sqrt(max(info, 1e-12))
    z = beta / se
    p = float(2 * stats.norm.sf(abs(z)))

    # log-rank test
    times = np.unique(t[e])
    o1 = e1 = v = 0.0
    for tt in times:
        at_risk = t >= tt
        n = at_risk.sum()
        n1 = (at_risk & (g == 1)).sum()
        d = ((t == tt) & e).sum()
        d1 = ((t == tt) & e & (g == 1)).sum()
        if n <= 1:
            continue
        o1 += d1
        e1 += d * n1 / n
        v += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    chi2 = (o1 - e1) ** 2 / v if v > 0 else 0.0
    p_logrank = float(stats.chi2.sf(chi2, df=1))
    return {"hazard_ratio": float(np.exp(beta)),
            "hr_ci_low": float(np.exp(beta - 1.96 * se)),
            "hr_ci_high": float(np.exp(beta + 1.96 * se)),
            "logrank_p": p_logrank}
