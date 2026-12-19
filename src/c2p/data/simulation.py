"""Synthetic cohort simulator with the same shape as the study data.

Why this exists: the study's clinical cohorts (CHAI, MMC, pan-cancer) are
governed by data-use agreements and the CHAI accession is not public, so the
repository cannot ship patient-level records. Every script in ``scripts/``
therefore runs against a simulator that reproduces the *structure* — sizes,
missingness, label sparsity, holdout semantics, effect direction — so that the
code paths, statistics and figures can be executed and reviewed end-to-end.

The simulator encodes a known qualitative effect (drug-conditioned outcomes are
more predictable for some drugs, less for others) so the evaluation harness can
be sanity-checked: the drug-informed model should win on average, but not
universally, mirroring the paper's dapagliflozin-before-treatment exception.

None of this is real patient data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SimulationConfig:
    n_patients: int = 2000
    n_drugs: int = 10
    n_features: int = 12
    n_visits_mean: float = 4.0
    seed: int = 0
    # fraction of visits with each measurement observed
    observation_rate: float = 0.85
    # per-drug efficacy coefficient in the outcome generator
    drug_effect_scale: float = 1.0


@dataclass
class ToyDrugTable:
    drugs: list[str]
    structure: np.ndarray  # (n_drugs, n_bits)
    transcriptome: np.ndarray  # (n_drugs, n_genes)
    # Per-drug latent efficacy code. The simulator ties clinical effects to this
    # code so that a token built from the structure/transcriptome views can in
    # principle recover it — mirroring the paper's premise that drug
    # representations carry outcome-relevant information.
    effect_code: np.ndarray | None = None


def make_drug_table(cfg: SimulationConfig, n_bits: int = 256, n_genes: int = 128) -> ToyDrugTable:
    """Latent-factor drug table: each drug has a shared latent code that both
    views observe with noise, plus a unique component. This gives the
    contrastive aligner something real to recover (matched views are more
    similar than mismatched ones by construction)."""
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_drugs
    latent = rng.normal(size=(n, 16))
    # One shared signal per drug is projected into each view; the views differ
    # in width, so each gets its own projection of the same latent code.
    s_proj = rng.normal(size=(16, n_bits))
    t_proj = rng.normal(size=(16, n_genes))
    s_noise = rng.normal(scale=0.6, size=(n, n_bits))
    t_noise = rng.normal(scale=0.6, size=(n, n_genes))
    structure = (latent @ s_proj) * 0.5 + s_noise
    transcriptome = (latent @ t_proj) * 0.5 + t_noise
    names = [f"drug_{i:02d}" for i in range(n)]
    # Clinical effect is a scalar read-out of the same latent drug code.
    effect_dir = rng.normal(size=16)
    effect = np.tanh(latent @ effect_dir / np.sqrt(16))
    return ToyDrugTable(
        names,
        structure.astype(np.float32),
        transcriptome.astype(np.float32),
        effect.astype(np.float32),
    )


def simulate_longitudinal(
    cfg: SimulationConfig | None = None,
    drug_table: ToyDrugTable | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(prescriptions, visits, outcomes)``.

    ``prescriptions``: patient_id, drug, start_day
    ``visits``: patient_id, day, drug (current), <n_features measurements>, <n_features>_mask
    ``outcomes``: patient_id, drug, event (binary), y_continuous, follow_up_days, event_observed
    """
    cfg = cfg or SimulationConfig()
    rng = np.random.default_rng(cfg.seed)
    table = drug_table or make_drug_table(cfg)
    drugs = table.drugs

    # Latent patient severity drives both measurements and outcomes, so the
    # patient-only model has genuine signal and the drug token must add more.
    severity = rng.normal(size=cfg.n_patients)
    baseline = rng.normal(size=(cfg.n_patients, cfg.n_features))

    presc_rows, visit_rows, outcome_rows = [], [], []
    for pid in range(cfg.n_patients):
        drug = drugs[rng.integers(len(drugs))]
        d_idx = drugs.index(drug)
        start = int(rng.integers(0, 400))
        presc_rows.append((pid, drug, start))

        effect = cfg.drug_effect_scale * float(table.effect_code[d_idx])
        n_visits = max(1, int(rng.poisson(cfg.n_visits_mean)))
        for v in range(n_visits):
            day = start + 90 * v + int(rng.integers(0, 20))
            trend = 0.15 * v * effect + severity[pid] * 0.4
            vals = baseline[pid] + trend + rng.normal(scale=0.3, size=cfg.n_features)
            mask = rng.random(cfg.n_features) < cfg.observation_rate
            if v == 0:
                mask[:] = True  # baseline visit is complete
            row = {"patient_id": pid, "day": day, "drug": drug}
            for j in range(cfg.n_features):
                row[f"x{j}"] = float(vals[j])
                row[f"x{j}_mask"] = bool(mask[j])
            visit_rows.append(row)

        # outcome depends on severity + drug identity, with drug-specific sign
        logit = 1.1 * severity[pid] + 1.8 * effect + rng.normal(scale=0.5)
        prob = 1 / (1 + np.exp(-logit))
        event = int(rng.random() < prob)
        y_cont = 2.5 * effect - 0.9 * severity[pid] + rng.normal(scale=0.6)
        fu = float(rng.integers(30, 800))
        observed = int(rng.random() < 0.85)
        outcome_rows.append((pid, drug, event, y_cont, fu, observed))

    prescriptions = pd.DataFrame(presc_rows, columns=["patient_id", "drug", "start_day"])
    visits = pd.DataFrame(visit_rows).sort_values(["patient_id", "day"]).reset_index(drop=True)
    outcomes = pd.DataFrame(
        outcome_rows,
        columns=["patient_id", "drug", "event", "y_continuous", "follow_up_days", "event_observed"],
    )
    return prescriptions, visits, outcomes


def simulate_adr_labels(
    drug_table: ToyDrugTable, n_hlt: int = 60, positives_per_hlt: int = 12, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Sparse binary drug x HLT matrix in the paper's SIDER/MedDRA shape.

    Each HLT is driven by a random direction in drug space, so a good drug
    representation is predictive; roughly half the entries are unlabelled (NaN),
    mirroring the masked BCE used in training.
    """
    rng = np.random.default_rng(seed)
    n = len(drug_table.drugs)
    lat = np.concatenate([drug_table.structure, drug_table.transcriptome], axis=1)
    labels = np.full((n, n_hlt), np.nan, dtype=np.float32)
    for j in range(n_hlt):
        direction = rng.normal(size=lat.shape[1])
        score = lat @ direction
        thresh = np.quantile(score, 1 - min(positives_per_hlt, max(n // 3, 5)) / n)
        binary = (score >= thresh).astype(np.float32)
        # Positives are always observed (an ADR that happened is recorded);
        # about half of the negatives are observed, which keeps the label matrix
        # sparse and the evaluable-positive count predictable.
        keep = (rng.random(n) < 0.5) | (binary == 1)
        labels[keep, j] = binary[keep]
    return labels, np.isfinite(labels).astype(np.float32)


def simulate_organoids(
    drug_table: ToyDrugTable,
    n_patients: int = 26,
    n_genes: int = 978,
    observations_per_patient: int = 12,
    seed: int = 0,
) -> pd.DataFrame:
    """Pre-perturbation state + post-treatment expression for 313 observations."""
    rng = np.random.default_rng(seed)
    state_dim = n_genes
    n_drugs = len(drug_table.drugs)
    rows = []
    for pid in range(n_patients):
        state = rng.normal(size=state_dim)
        for _ in range(observations_per_patient):
            d = int(rng.integers(n_drugs))
            drug_vec = np.concatenate(
                [drug_table.structure[d], drug_table.transcriptome[d]]
            )[:state_dim]
            # response = drug-specific program gated by the patient state
            response = 0.35 * np.tanh(drug_vec) * (1 + 0.5 * np.tanh(state)) + rng.normal(
                scale=0.1, size=state_dim
            )
            row = {
                "patient_id": pid,
                "drug": drug_table.drugs[d],
                "state": state.copy(),
                "response": response,
            }
            rows.append(row)
    return pd.DataFrame(rows)


def simulate_target_indication(
    n_targets: int = 60,
    n_indications: int = 25,
    n_pairs: int = 600,
    n_supported_frac: float = 0.35,
    seed: int = 0,
) -> dict:
    """Synthetic phase I→launch progression data with the study's structure.

    Each pair is (target, indication) with a binary progression label. Genetic
    support raises the progression probability, and a latent target-indication
    compatibility signal lets a model beat the binary genetic-support predictor.
    Returns embeddings for targets and indications plus a hashed genetic-support
    text embedding, keyed per pair.
    """
    rng = np.random.default_rng(seed)
    target_repr = rng.normal(size=(n_targets, 16))
    indication_repr = rng.normal(size=(n_indications, 16))
    target_ids = rng.integers(0, n_targets, n_pairs)
    indication_ids = rng.integers(0, n_indications, n_pairs)
    # target-indication compatibility drives progression
    compat = np.sum(target_repr[target_ids] * indication_repr[indication_ids], axis=1)
    compat = (compat - compat.mean()) / (compat.std() + 1e-8)
    supported = rng.random(n_pairs) < n_supported_frac
    # target and indication main effects let the unseen-target and
    # unseen-indication settings carry signal; compatibility drives the pair setting
    target_eff = rng.normal(scale=1.0, size=n_targets)[target_ids]
    indication_eff = rng.normal(scale=1.0, size=n_indications)[indication_ids]
    logit = -2.0 + 1.0 * supported + 1.2 * compat + target_eff + indication_eff
    y = (rng.random(n_pairs) < 1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
    genetic_text = np.stack(
        [
            (target_repr[t] + indication_repr[i] + rng.normal(scale=0.1, size=16)) * (1.0 if s else 0.0)
            for t, i, s in zip(target_ids, indication_ids, supported)
        ]
    ).astype(np.float32)
    return {
        "target_repr": target_repr.astype(np.float32),
        "indication_repr": indication_repr.astype(np.float32),
        "target_ids": target_ids,
        "indication_ids": indication_ids,
        "y": y,
        "supported": supported,
        "genetic_text": genetic_text,
    }
