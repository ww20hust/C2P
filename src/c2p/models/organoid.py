"""Organoid / PTC perturbation-response models (Figure 6).

The task is transcriptome-level: given one patient's baseline state and one drug,
predict that patient's expression of 978 L1000 landmark genes after exposure.

    inputs   cell state (1280-d, frozen) + drug vector (128-d, frozen)
    output   978-d absolute expression on the log2 scale
    delta    Δ = predicted expression − that patient's own control expression

Two architectures are provided so the manuscript's ablation — structure-only
drug input versus the aligned structure⊕perturbation token — can be run on the
same state encoder and training budget:

``SlidingWindowPerturbationModel``
    The primary model. The cell state is unfolded into overlapping windows that
    act as queries; the drug vector is projected to a common working width and
    unfolded into windows that act as keys/values. Each cell window attends over
    the drug windows, so drug information modulates the cell representation
    instead of being concatenated to it.

``OrganoidPerturbationModel``
    A compact concatenation baseline, used when a small head is preferable.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Windowed cross-attention
# --------------------------------------------------------------------------- #
@dataclass
class PerturbationDims:
    """Dimensions of the windowed model.

    Defaults follow the published configuration: a 1280-d cell state, a 128-d
    drug vector projected to 512, window 32 with stride 16, 64-d attention, and
    a 978-gene output. ``PerturbationDims.reduced()`` gives a small preset for
    tests, CI and CPU demos.
    """

    cell_dim: int = 1280
    drug_dim: int = 128
    work_dim: int = 512
    window: int = 32
    stride: int = 16
    attn_dim: int = 64
    hidden: int = 2048
    n_genes: int = 978
    dropout: float = 0.2
    # dropout applied to Q/K/V after projection, as in the UniCure reference
    attn_dropout: float = 0.0

    def n_windows(self, dim: int) -> int:
        if dim < self.window:
            raise ValueError(f"dimension {dim} is smaller than the window {self.window}")
        return (dim - self.window) // self.stride + 1

    @property
    def cell_windows(self) -> int:
        return self.n_windows(self.cell_dim)

    @property
    def drug_windows(self) -> int:
        return self.n_windows(self.work_dim)

    @property
    def fusion_dim(self) -> int:
        return self.cell_windows * self.attn_dim

    def structure_only(self) -> "PerturbationDims":
        """Same head for the structure-only arm: a 512-d drug input.

        The aligned token is 128-d and projected to the working width; the
        structure-only arm is a 512-d embedding supplied at that width, so the
        two arms share the same head and differ only in the drug input.
        """
        from dataclasses import replace

        return replace(self, drug_dim=self.work_dim)

    @classmethod
    def reduced(cls, **overrides) -> "PerturbationDims":
        base = dict(
            cell_dim=160, drug_dim=32, work_dim=96, window=16, stride=8,
            attn_dim=32, hidden=128, n_genes=40, dropout=0.1,
        )
        base.update(overrides)
        return cls(**base)


def unfold_windows(x: torch.Tensor, window: int, stride: int) -> torch.Tensor:
    """(B, D) -> (B, n_windows, window) with overlapping windows."""
    return x.unfold(dimension=1, size=window, step=stride)


class SlidingWindowPerturbationModel(nn.Module):
    """Predict gene expression from a cell state conditioned on a drug vector.

    The drug input width is set by ``PerturbationDims.drug_dim``: the aligned
    token is 128-d (projected to the 512-d working width) and the structure-only
    arm is a 512-d embedding passed in at that width, so the two arms share the
    same head and differ only in the drug input, as in the ablation.

    Shapes for the default configuration:

    ================  ==========================
    cell input        (B, 1280)
    drug input        (B, 128) or (B, 512) for structure-only
    drug projection   (B, 512)
    cell windows      (B, 79, 32)
    drug windows      (B, 31, 32)
    Q / K / V         (B, 79, 64) / (B, 31, 64) / (B, 31, 64)
    attention         (B, 79, 31)
    fused             (B, 5056)
    output            (B, 978)
    ================  ==========================
    """

    def __init__(self, dims: PerturbationDims | None = None):
        super().__init__()
        self.dims = dims = dims or PerturbationDims()
        # The aligned 128-d token is projected to the 512-d working width; the
        # structure-only 512-d embedding already has that width and enters as is.
        self.drug_proj = (
            nn.Identity() if dims.drug_dim == dims.work_dim
            else nn.Linear(dims.drug_dim, dims.work_dim)
        )
        self.query = nn.Linear(dims.window, dims.attn_dim)
        self.key = nn.Linear(dims.window, dims.attn_dim)
        self.value = nn.Linear(dims.window, dims.attn_dim)
        self.attn_dropout = nn.Dropout(dims.attn_dropout)
        self.fusion = nn.Sequential(
            nn.Linear(dims.fusion_dim, dims.fusion_dim),
            nn.ReLU(),
            nn.Dropout(dims.dropout),
            nn.Linear(dims.fusion_dim, dims.fusion_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(dims.fusion_dim, dims.hidden),
            nn.ReLU(),
            nn.Dropout(dims.dropout),
            nn.Linear(dims.hidden, dims.n_genes),
        )

    def attention(self, cell: torch.Tensor, drug: torch.Tensor) -> torch.Tensor:
        """Return the (B, cell_windows, drug_windows) attention map."""
        dims = self.dims
        cell_w = unfold_windows(cell, dims.window, dims.stride)
        drug_w = unfold_windows(self.drug_proj(drug), dims.window, dims.stride)
        q = self.attn_dropout(self.query(cell_w))
        k = self.attn_dropout(self.key(drug_w))
        logits = q @ k.transpose(-1, -2) / (dims.attn_dim ** 0.5)
        return torch.softmax(logits, dim=-1)

    def forward(
        self, cell: torch.Tensor, drug: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dims = self.dims
        cell_w = unfold_windows(cell, dims.window, dims.stride)
        drug_w = unfold_windows(self.drug_proj(drug), dims.window, dims.stride)
        q = self.attn_dropout(self.query(cell_w))
        k = self.attn_dropout(self.key(drug_w))
        v = self.attn_dropout(self.value(drug_w))
        attn = torch.softmax(q @ k.transpose(-1, -2) / (dims.attn_dim ** 0.5), dim=-1)
        fused = (attn @ v).flatten(start_dim=1)
        out = self.decoder(self.fusion(fused))
        return (out, attn) if return_attention else out


class OrganoidPerturbationModel(nn.Module):
    """Concatenation baseline: state and drug vector projected to one width."""

    def __init__(
        self,
        state_dim: int = 1280,
        drug_dim: int = 128,
        n_genes: int = 978,
        hidden: int = 512,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.drug_proj = nn.Sequential(
            nn.Linear(drug_dim, hidden), nn.GELU(), nn.Dropout(dropout)
        )
        self.head = nn.Sequential(
            nn.Linear(state_dim + hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_genes),
        )

    def forward(self, state: torch.Tensor, drug: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([state, self.drug_proj(drug)], dim=-1))


# --------------------------------------------------------------------------- #
# Objectives and helpers
# --------------------------------------------------------------------------- #
def perturbation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    control: torch.Tensor,
    w_mse: float = 1.0,
    w_cos: float = 1.0,
) -> torch.Tensor:
    """Fit absolute expression and the drug-induced change together.

    ``MSE(pred, target)`` anchors the absolute profile; ``1 − cos(pred − control,
    target − control)`` requires the predicted change to point in the same
    direction as the observed change. The two terms act at different scales, so
    the weighting is exposed rather than assumed.
    """
    mse = F.mse_loss(pred, target)
    cos = F.cosine_similarity(pred - control, target - control, dim=-1).mean()
    return w_mse * mse + w_cos * (1.0 - cos)


def patient_centred(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Subtract a per-row offset — usually the patient's mean training response."""
    return values - offsets


def per_row_pearson(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Pearson correlation per row (used as the early-stopping criterion)."""
    pc = pred - pred.mean(dim=-1, keepdim=True)
    tc = target - target.mean(dim=-1, keepdim=True)
    num = (pc * tc).sum(dim=-1)
    den = pc.norm(dim=-1) * tc.norm(dim=-1) + eps
    return num / den


def project_drug_vector(
    drug: torch.Tensor, in_dim: int, out_dim: int
) -> torch.Tensor:
    """Project a fixed-width drug embedding to another fixed width.

    Used by the structure-only arm, whose 512-d embedding is projected to the
    width the aligned token occupies so both arms present the same input size.
    """
    if in_dim == out_dim:
        return drug
    proj = nn.Linear(in_dim, out_dim, bias=False).to(drug.device, drug.dtype)
    with torch.no_grad():
        eye = torch.eye(min(in_dim, out_dim), device=drug.device, dtype=drug.dtype)
        w = torch.zeros(out_dim, in_dim, device=drug.device, dtype=drug.dtype)
        w[: eye.shape[0], : eye.shape[1]] = eye
        proj.weight.copy_(w)
    return proj(drug)
