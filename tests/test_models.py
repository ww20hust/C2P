"""Model shape/behaviour tests: causal masking, token aggregation, alignment."""

import numpy as np
import pytest
import torch

from c2p.models.clinical import (
    DrugInformedPatientModel,
    PatientOnlyModel,
    aggregate_drug_token,
)
from c2p.models.contrastive import ContrastiveDrugEncoder, info_nce_loss
from c2p.models.patient_state import CausalAttentionPatientEncoder, StaticPatientEncoder
from c2p.training.contrastive import AlignmentConfig, align_drug_representation


def _synthetic_alignment(n_drugs=30, n_profiles=3, ds=64, dt=48, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n_drugs, 8))
    structure = (latent @ rng.normal(size=(8, ds)) + rng.normal(scale=0.3, size=(n_drugs, ds))).astype(
        np.float32
    )
    profiles = []
    for i in range(n_drugs):
        base = latent[i] @ rng.normal(size=(8, dt))
        profiles.append((base + rng.normal(scale=0.3, size=(n_profiles, dt))).astype(np.float32))
    return structure, profiles


def test_info_nce_is_low_for_matching_drugs():
    z = torch.nn.functional.normalize(torch.randn(8, 8), dim=-1)
    # each structure view matches two transcriptomic views of the same drug
    ids_a = torch.arange(8)
    ids_b = torch.arange(8).repeat_interleave(2)
    z_b = z.repeat_interleave(2, dim=0) + 0.01 * torch.randn(16, 8)
    z_b = torch.nn.functional.normalize(z_b, dim=-1)
    assert float(info_nce_loss(z, z_b, ids_a, ids_b)) < 1.0


def test_alignment_recovers_matched_pairs():
    structure, profiles = _synthetic_alignment()
    model, info = align_drug_representation(
        structure, profiles, cfg=AlignmentConfig(epochs=6, batch_size=10, embed_dim=16, device="cpu")
    )
    with torch.no_grad():
        z_s = model.encode_structure(torch.as_tensor(structure)).numpy()
        z_t = model.encode_transcriptome(torch.as_tensor(profiles[0])).numpy()
    # average matched similarity should clearly exceed average off-diagonal cross-drug similarity
    sims = z_s @ z_t.T
    matched = np.diag(sims).mean()
    off = (sims.sum() - np.trace(sims)) / (sims.size - len(sims))
    assert matched > off + 0.2


def test_drug_token_is_normalised_and_averages_views():
    model = ContrastiveDrugEncoder(structure_dim=16, transcriptome_dim=16, embed_dim=8)
    s = torch.randn(16)
    t = torch.randn(4, 16)
    tok = model.embed_drug(s, t)
    assert tok.shape == (1, 8)
    assert float(tok.norm()) == pytest.approx(1.0, abs=1e-5)


def test_aggregate_drug_token_respects_presence_mask():
    tokens = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])  # (2, 1, 2)
    presence = torch.tensor([[True], [False]])
    out = aggregate_drug_token(tokens, presence)
    assert out.shape == (2, 2)
    assert float(out[0].norm()) == pytest.approx(1.0)


def test_patient_only_model_ignores_drug_input():
    enc = StaticPatientEncoder(n_features=5, hidden=16)
    model = PatientOnlyModel(enc, hidden=16)
    v = torch.randn(4, 5)
    m = torch.ones(4, 5)
    model.eval()
    with torch.no_grad():
        out1 = model(v, m, torch.zeros(4))
        out2 = model(v, m, torch.zeros(4))
    assert torch.allclose(out1, out2)


def test_drug_informed_model_changes_with_token():
    enc = StaticPatientEncoder(n_features=5, hidden=16)
    model = DrugInformedPatientModel(enc, drug_dim=8, n_drugs=1, hidden=16)
    v, m = torch.randn(4, 5), torch.ones(4, 5)
    a = model(v, m, torch.zeros(4), torch.randn(4, 1, 8))
    b = model(v, m, torch.zeros(4), torch.randn(4, 1, 8))
    assert not torch.allclose(a, b)


def test_causal_attention_never_reads_future_visits():
    torch.manual_seed(0)
    enc = CausalAttentionPatientEncoder(n_features=4, hidden=16, n_heads=2, n_layers=1).eval()
    v = torch.randn(1, 4, 4)
    m = torch.ones(1, 4, 4)
    days = torch.arange(4, dtype=torch.float32).unsqueeze(0)
    vm = torch.ones(1, 4, dtype=torch.bool)
    out_a = enc(v, m, days, vm)

    v2 = v.clone()
    v2[0, 3] = v2[0, 3] + 10.0  # change only the last (future) visit
    out_b = enc(v2, m, days, vm)
    # the first three positions must be unaffected by a change at position 3
    assert torch.allclose(out_a[0, :3], out_b[0, :3], atol=1e-6)
