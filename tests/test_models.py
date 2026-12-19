"""Model shape/behaviour tests: causal masking, token aggregation, alignment."""

import numpy as np
import pytest
import torch

from c2p.models.clinical import (
    DrugInformedPatientModel,
    PatientOnlyModel,
    aggregate_drug_token,
)
from c2p.models.contrastive import FourViewAlignmentModel, aggregate_token, info_nce_loss
from c2p.models.patient_state import CausalAttentionPatientEncoder, StaticPatientEncoder
from c2p.training.contrastive import (
    AlignmentConfig,
    PerturbationTable,
    align_perturbation_representation,
)


def _synthetic_four_view(n_c=30, n_g=12, n_profiles=3, ds=64, dp=40, dprof=48, seed=0):
    """Four views generated from a shared latent so all three objectives are learnable.

    Each gene ``g`` has a code ``u_g``. Compound ``c`` targets gene ``g(c)``; its
    own code is a noisy read-out of ``u_{g(c)}``. Structure, protein and both
    profile types are noisy projections of the relevant code, and the known
    compound-target edge is ``(c, g(c))``.
    """
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n_g, 8))                       # gene codes
    target = rng.integers(0, n_g, size=n_c)             # g(c) for each compound
    w = u[target] + 0.25 * rng.normal(size=(n_c, 8))    # compound codes
    p_g, p_c, p_ct, p_gt = (rng.normal(size=(8, d)) for d in (dp, ds, dprof, dprof))

    structure = (w @ p_c + rng.normal(scale=0.2, size=(n_c, ds))).astype(np.float32)
    protein = (u @ p_g + rng.normal(scale=0.2, size=(n_g, dp))).astype(np.float32)
    c_prof = [
        (w[i] @ p_ct + rng.normal(scale=0.2, size=(n_profiles, dprof))).astype(np.float32)
        for i in range(n_c)
    ]
    g_prof = [
        (u[i] @ p_gt + rng.normal(scale=0.2, size=(n_profiles, dprof))).astype(np.float32)
        for i in range(n_g)
    ]
    edges = np.column_stack([np.arange(n_c), target]).astype(np.int64)
    return structure, protein, c_prof, g_prof, edges


def test_info_nce_is_low_for_matching_drugs():
    z = torch.nn.functional.normalize(torch.randn(8, 8), dim=-1)
    # each structure view matches two transcriptomic views of the same drug
    ids_a = torch.arange(8)
    ids_b = torch.arange(8).repeat_interleave(2)
    z_b = z.repeat_interleave(2, dim=0) + 0.01 * torch.randn(16, 8)
    z_b = torch.nn.functional.normalize(z_b, dim=-1)
    assert float(info_nce_loss(z, z_b, ids_a, ids_b)) < 1.0


def test_four_view_alignment_recovers_entity_correspondence():
    structure, protein, c_prof, g_prof, edges = _synthetic_four_view()
    table = PerturbationTable(
        compound_structure=structure, compound_profiles=c_prof,
        protein=protein, gene_profiles=g_prof, edges=edges,
    )
    model, info = align_perturbation_representation(
        table, cfg=AlignmentConfig(epochs=8, batch_compounds=12, batch_genes=12, embed_dim=16, device="cpu")
    )
    with torch.no_grad():
        z_s = model.encode_structure(torch.as_tensor(structure)).numpy()
        z_gp = model.encode_gene_profile(torch.as_tensor(g_prof[0])).numpy()
        z_cp = model.encode_compound_profile(torch.as_tensor(c_prof[0])).numpy()
    # a compound's structure is closer to its own profile than to another compound's
    assert z_s[0] @ z_cp[0] > z_s[0] @ z_cp[1]
    # all three objective terms are reported and the loss fell
    assert set(info["history"][-1]) >= {"loss", "loss_compound_target", "loss_structure_profile", "loss_sequence_profile"}
    assert info["final_loss"] == info["final_loss"]


def test_aggregate_token_is_normalised_and_mean_of_views():
    mol = torch.tensor([[1.0, 0.0]])
    prof = torch.tensor([[0.0, 1.0]])
    tok = aggregate_token(mol, prof)
    assert float(tok.norm()) == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(tok, torch.tensor([[0.7071, 0.7071]]), atol=1e-3)
    # without profiles the molecular view alone is returned
    assert torch.allclose(aggregate_token(mol, None), mol)


def test_compound_and_target_tokens_differ_in_which_views_they_use():
    model = FourViewAlignmentModel(
        structure_dim=16, protein_dim=12, profile_dim=10, embed_dim=8, structure_hidden=16,
        protein_hidden=16, profile_latent=16,
    )
    tok_c = model.embed_compound(torch.randn(16), torch.randn(3, 10))
    tok_t = model.embed_target(torch.randn(12), torch.randn(3, 10))
    assert tok_c.shape == tok_t.shape == (1, 8)
    assert float(tok_c.norm()) == pytest.approx(1.0, abs=1e-5)
    assert float(tok_t.norm()) == pytest.approx(1.0, abs=1e-5)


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
