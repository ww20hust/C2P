"""Compact checkpoint storage for the PTC perturbation heads."""

import numpy as np
import pytest
import torch

from c2p.models.organoid import PerturbationDims, SlidingWindowPerturbationModel
from c2p.models.organoid_checkpoint import (
    check_init_fingerprint,
    decode_state,
    load_checkpoint,
    save_checkpoint,
    state_fingerprint,
)
from c2p.training.organoid import OrganoidTrainConfig, predict_expression
from c2p.utils import set_seed


def _small_dims(drug_dim):
    return PerturbationDims(cell_dim=160, drug_dim=drug_dim, work_dim=96, window=16, stride=8,
                            attn_dim=32, hidden=128, n_genes=40, dropout=0.0, attn_dropout=0.0)


def _trained_and_init(drug_dim, seed=1):
    set_seed(seed)
    init = {k: v.detach().float().clone() for k, v in SlidingWindowPerturbationModel(_small_dims(drug_dim)).state_dict().items()}
    torch.manual_seed(seed)
    model = SlidingWindowPerturbationModel(_small_dims(drug_dim))
    # simulate fine-tuning: an update of the large matrices that is approximately low-rank
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and min(p.shape) >= 32:
                a = torch.randn(p.shape[0], 4) @ torch.randn(4, p.shape[1])
                p.add_(0.01 * a)
            elif p.ndim == 1:
                p.add_(0.05 * torch.randn_like(p))
    trained = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    return trained, init, model


def test_checkpoint_roundtrip_recovers_the_trained_head(tmp_path):
    trained, init, _ = _trained_and_init(drug_dim=96)
    path = save_checkpoint(tmp_path / "split_00.npz", {"structure": (trained, init)}, rank=4, device="cpu")
    arrays, meta = load_checkpoint(path)
    assert meta["rank"] == 4 and meta["arms"] == ["structure"]
    check_init_fingerprint(meta, "structure", init)
    rebuilt = decode_state(arrays, init, "structure")
    assert set(rebuilt) == set(trained)
    for k in trained:
        assert rebuilt[k].shape == trained[k].shape
        assert torch.allclose(rebuilt[k], trained[k], atol=5e-3, rtol=5e-2), k


def test_checkpoint_is_much_smaller_than_the_full_state(tmp_path):
    trained, init, _ = _trained_and_init(drug_dim=96)
    full_bytes = sum(v.numel() * 4 for v in trained.values())
    path = save_checkpoint(tmp_path / "c.npz", {"aligned": (trained, init)}, rank=4, device="cpu")
    assert path.stat().st_size < 0.35 * full_bytes


def test_aligned_arm_also_stores_the_drug_projection_low_rank(tmp_path):
    trained, init, _ = _trained_and_init(drug_dim=32)
    path = save_checkpoint(tmp_path / "c.npz", {"aligned": (trained, init)}, rank=4, device="cpu")
    arrays, _ = load_checkpoint(path)
    assert "aligned/drug_proj.weight/u" in arrays
    assert "aligned/fusion.0.weight/u" in arrays


def test_init_fingerprint_guard_fires_on_a_different_initialisation(tmp_path):
    trained, init, _ = _trained_and_init(drug_dim=96)
    path = save_checkpoint(tmp_path / "c.npz", {"structure": (trained, init)}, rank=4, device="cpu")
    _, meta = load_checkpoint(path)
    other = {k: v + 1e-3 for k, v in init.items()}
    with pytest.raises(RuntimeError):
        check_init_fingerprint(meta, "structure", other)
    assert state_fingerprint(init) == state_fingerprint({k: v.clone() for k, v in init.items()})


def test_decoded_head_predicts_like_the_trained_head(tmp_path):
    trained, init, model = _trained_and_init(drug_dim=96)
    set_seed(0)
    cell, drug = torch.randn(5, 160), torch.randn(5, 96)
    ref = predict_expression(model, cell, drug, OrganoidTrainConfig(device="cpu"))
    path = save_checkpoint(tmp_path / "c.npz", {"structure": (trained, init)}, rank=6, device="cpu")
    arrays, _ = load_checkpoint(path)
    rebuilt = decode_state(arrays, init, "structure")
    m2 = SlidingWindowPerturbationModel(_small_dims(96))
    m2.load_state_dict(rebuilt)
    out = predict_expression(m2, cell, drug, OrganoidTrainConfig(device="cpu"))
    assert np.allclose(out, ref, atol=5e-2)


def test_inference_path_matches_training_path_on_a_saved_split(tmp_path):
    """A fine-tuned head (init + low-rank update) survives save -> decode -> predict."""
    set_seed(2)
    dims = _small_dims(96)
    init = {k: v.detach().float().clone() for k, v in SlidingWindowPerturbationModel(dims).state_dict().items()}
    model = SlidingWindowPerturbationModel(dims)
    model.load_state_dict(init)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and min(p.shape) >= 32:
                p.add_(0.01 * (torch.randn(p.shape[0], 4) @ torch.randn(4, p.shape[1])))
            elif p.ndim == 1:
                p.add_(0.05 * torch.randn_like(p))
    trained = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    path = save_checkpoint(tmp_path / "s.npz", {"structure": (trained, init)}, rank=8, device="cpu")
    arrays, meta = load_checkpoint(path)
    check_init_fingerprint(meta, "structure", init)
    rebuilt = decode_state(arrays, init, "structure")
    m = SlidingWindowPerturbationModel(dims)
    m.load_state_dict(rebuilt)
    cell, drug = torch.randn(4, 160), torch.randn(4, 96)
    a = predict_expression(model, cell, drug, OrganoidTrainConfig(device="cpu"))
    b = predict_expression(m, cell, drug, OrganoidTrainConfig(device="cpu"))
    assert np.allclose(a, b, atol=5e-2)
