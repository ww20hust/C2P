"""PTC loader and organoid statistics, on files shaped like the UniCure deposit."""

import numpy as np
import pandas as pd
import pytest

from c2p.data.organoid_ptc import (
    PTCConfig,
    PTC_N_DRUGS,
    PTC_N_PATIENTS,
    PTC_TOTAL_OBSERVATIONS,
    canonical_drug_name,
    condition_split,
    discover_ptc_files,
    load_ptc_observations,
)
from c2p.evaluation.organoid import (
    GeneTestResult,
    SplitSpec,
    make_splits,
    patient_centred_scores,
    sign_flip_gene_tests,
    top_genes,
)


@pytest.fixture
def ptc_dir(tmp_path):
    """Two cohorts, genes-as-columns, with a DMSO control per patient."""
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(40)]
    for cohort, n_pat in (("LUAD", 4), ("BLCA", 3)):
        rows = []
        for p in range(n_pat):
            base = rng.normal(5, 1, len(genes))
            rows.append({"sample": f"{cohort}_P{p}_DMSO", "patient": f"P{p}", "drug": "DMSO",
                         **dict(zip(genes, base))})
            for drug in ("paclitaxel", "osimertinib"):
                rows.append({"sample": f"{cohort}_P{p}_{drug}", "patient": f"P{p}", "drug": drug,
                             **dict(zip(genes, base + rng.normal(0.5, 0.2, len(genes))))})
        pd.DataFrame(rows).to_csv(tmp_path / f"{cohort}_expression.csv", index=False)
    return tmp_path


def test_discovers_both_cohorts(ptc_dir):
    files = discover_ptc_files(ptc_dir)
    assert "LUAD" in files and "BLCA" in files


def test_pairs_every_drug_with_its_own_control(ptc_dir):
    obs = load_ptc_observations(ptc_dir)
    # 7 patients x 2 drugs
    assert len(obs.frame) == 14
    assert obs.n_patients == 7
    assert obs.n_drugs == 2
    for _, row in obs.frame.iterrows():
        assert np.allclose(row["response"], row["treated"] - row["control"])
        # drug-perturbed profiles differ from their control
        assert not np.allclose(row["response"], 0)


def test_summary_reports_per_cohort(ptc_dir):
    s = load_ptc_observations(ptc_dir).summary()
    assert s["per_cohort"] == {"BLCA": 6, "LUAD": 8}


def test_control_labels_are_configurable(ptc_dir):
    obs = load_ptc_observations(ptc_dir, PTCConfig(control_labels={"dmso"}))
    assert len(obs.frame) == 14
    with pytest.raises(ValueError):
        load_ptc_observations(ptc_dir, PTCConfig(control_labels={"nothing-matches"}))


def test_splits_respect_per_patient_minimums():
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(8), 6)
    drugs = np.tile(np.arange(12), 4)
    splits = make_splits(patients, drugs, SplitSpec(n_splits=3, seed=1))
    for split in splits:
        assert set(split["train"]) & set(split["test"]) == set()
        assert set(split["valid"]) & set(split["test"]) == set()
        assert len(split["train"]) + len(split["valid"]) + len(split["test"]) == len(patients)
        for p in np.unique(patients):
            assert (patients[split["train"]] == p).sum() >= 2


def test_patient_centring_zeroes_a_drug_blind_model():
    # every drug of a patient gets the same prediction -> centred score is 0
    patients = np.array([0, 0, 0, 1, 1, 1])
    blind = np.ones((6, 3))
    obs = np.random.default_rng(0).normal(size=(6, 3))
    p, _ = patient_centred_scores(blind, obs, patients, train_idx=np.array([0, 1, 3, 4]))
    assert np.allclose(p, 0.0)


def test_patient_centring_uses_training_rows_only():
    patients = np.array([0, 0, 0])
    pred = np.array([[1.0], [3.0], [100.0]])
    obs = np.zeros((3, 1))
    train = np.array([0, 1])
    p, t = patient_centred_scores(pred, obs, patients, train_idx=train)
    # offset is mean of the two training rows (2.0), not all three
    assert np.allclose(p[:, 0], [-1.0, 1.0, 98.0])
    assert np.allclose(t[:, 0], 0.0)


def test_sign_flip_tests_flag_the_gene_that_changed():
    rng = np.random.default_rng(2)
    n_splits, n_genes = 20, 50
    sd = rng.normal(0, 0.02, size=(n_splits, n_genes))
    sd[:, 0] += 0.30
    result = GeneTestResult(
        gene_names=[f"G{i}" for i in range(n_genes)],
        corr_aligned=sd.mean(0) + 0.1,
        corr_structure=np.full(n_genes, 0.1),
        split_differences=sd,
        mse_aligned=np.zeros(n_genes),
        mse_structure=np.ones(n_genes),
    )
    summary = sign_flip_gene_tests(result, seed_threshold=0.05, n_perm=2000)
    assert summary["favours_aligned"][0]
    assert summary["n_favours_structure"] == 0
    assert top_genes(result, n=1)[0]["gene"] == "G0"


def test_condition_split_is_disjoint_and_level_based(ptc_dir):
    obs = load_ptc_observations(ptc_dir)
    split = condition_split(obs.frame, seed=0)
    all_idx = np.concatenate([split["train"], split["valid"], split["test"]])
    assert len(all_idx) == len(np.unique(all_idx)) == len(obs.frame)


def test_dataset_constants_match_the_release():
    assert (PTC_TOTAL_OBSERVATIONS, PTC_N_PATIENTS, PTC_N_DRUGS) == (313, 26, 39)


def test_drug_name_aliases_join_the_vector_vocabulary():
    assert canonical_drug_name("PTX") == "paclitaxel"
    assert canonical_drug_name("5-Fluorouracil") == "fluorouracil"
    assert canonical_drug_name("Actinomycm D") == "dactinomycin"
    assert canonical_drug_name("Ribcociclib") == "ribociclib"
    assert canonical_drug_name("  Paclitaxel ") == "paclitaxel"


def test_excluded_compound_is_dropped(tmp_path):
    genes = [f"G{i}" for i in range(10)]
    rows = [
        {"sample": "P0_control", "patient": "P0", "drug": "DMSO", **dict(zip(genes, np.ones(10)))},
        {"sample": "P0_pac", "patient": "P0", "drug": "PTX", **dict(zip(genes, np.ones(10) * 2))},
        {"sample": "P1_control", "patient": "P1", "drug": "DMSO", **dict(zip(genes, np.ones(10)))},
        {"sample": "P1_utd", "patient": "P1", "drug": "UTD1Utidelone", **dict(zip(genes, np.ones(10) * 2))},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "LUAD_expression.csv", index=False)
    obs = load_ptc_observations(tmp_path)
    assert list(obs.frame["drug"]) == ["paclitaxel"]


def test_targets_are_log2(tmp_path):
    genes = ["G0", "G1"]
    rows = [
        {"sample": "P0_control", "patient": "P0", "drug": "DMSO", "G0": 0.0, "G1": 0.0},
        {"sample": "P0_d", "patient": "P0", "drug": "drugA", "G0": 3.0, "G1": 0.0},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "LUAD_expression.csv", index=False)
    obs = load_ptc_observations(tmp_path)
    assert np.isclose(obs.frame.iloc[0]["treated"][0], np.log2(4.0))


# --------------------------------------------------------------------------- #
# Windowed cross-attention model
# --------------------------------------------------------------------------- #
def test_window_geometry_matches_the_reported_layout():
    from c2p.models.organoid import PerturbationDims

    dims = PerturbationDims()
    assert (dims.cell_windows, dims.drug_windows, dims.fusion_dim) == (79, 31, 5056)


def test_parameter_budget_sits_in_fusion_and_decoder():
    from c2p.evaluation.organoid import parameter_table
    from c2p.models.organoid import PerturbationDims

    table = parameter_table(PerturbationDims())
    assert table["total"] == 63_569_426
    drug_side = table["drug_projection"] + table["qkv_projection"]
    assert drug_side / table["total"] < 0.002


def test_model_outputs_978_genes_and_a_windowed_attention_map():
    import torch
    from c2p.models.organoid import PerturbationDims, SlidingWindowPerturbationModel

    dims = PerturbationDims.reduced()
    model = SlidingWindowPerturbationModel(dims)
    cell, drug = torch.randn(3, dims.cell_dim), torch.randn(3, dims.drug_dim)
    out, attn = model(cell, drug, return_attention=True)
    assert out.shape == (3, dims.n_genes)
    assert attn.shape == (3, dims.cell_windows, dims.drug_windows)
    assert torch.allclose(attn.sum(-1), torch.ones(3, dims.cell_windows), atol=1e-5)


def test_drug_input_changes_the_prediction():
    import torch
    from c2p.models.organoid import PerturbationDims, SlidingWindowPerturbationModel

    dims = PerturbationDims.reduced()
    model = SlidingWindowPerturbationModel(dims).eval()
    cell = torch.randn(2, dims.cell_dim)
    with torch.no_grad():
        a = model(cell, torch.zeros(2, dims.drug_dim))
        b = model(cell, torch.ones(2, dims.drug_dim))
    assert not torch.allclose(a, b)


def test_loss_is_zero_for_a_perfect_prediction():
    import torch
    from c2p.models.organoid import perturbation_loss

    target = torch.randn(4, 10)
    control = torch.randn(4, 10)
    assert float(perturbation_loss(target.clone(), target, control)) < 1e-6
