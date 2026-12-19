"""Compact storage of the trained PTC perturbation heads.

A perturbation head has about 63.5 M parameters.  Only a small part of the
parameter space is used by the fine-tuning from the seeded initialisation: the
trained weights differ from the initial weights by an update whose singular
values decay fast, so the five large weight matrices of each head
(``fusion.0``, ``fusion.3``, ``decoder.0``, ``decoder.3`` and ``drug_proj``)
are stored as low-rank factors of the update ``W − W_init``:

    W − W_init ≈ U diag(s) Vᵀ,   U: (m, r) fp16, V: (r, n) fp16, s: (r,) fp32

The remaining tensors (biases and the small attention projections) are stored
directly in fp16 (matrices) or fp32 (vectors).  The shipped checkpoints use rank
64 (≈9.5 MB per split, 20 files ≈190 MB); rank 16 (≈2.5 MB) gives the same
primary-readout gene calls but a few borderline raw-readout calls flip.  The seeded initialisation
``W_init`` is rebuilt on load from the arm's seed, which is identical across
PyTorch versions, so a checkpoint is ~1 MB instead of ~250 MB.

A checkpoint file is an ``.npz`` holding, for each arm, the arrays above under
``<arm>/<parameter>/<part>`` keys, plus a ``meta`` JSON string with the rank, the
arms it contains and the SHA-256 fingerprint of the initial weights.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

#: parameter names stored as low-rank updates of the initial weights
LOW_RANK_PARAMS = ("fusion.0.weight", "fusion.3.weight", "decoder.0.weight", "decoder.3.weight")
#: parameter of the aligned arm that is also stored as a low-rank update
LOW_RANK_PARAMS_ALIGNED = LOW_RANK_PARAMS + ("drug_proj.weight",)
DEFAULT_RANK = 64
DEFAULT_OVERSAMPLE = 8


def _svd_lowrank_deterministic(delta: torch.Tensor, q: int, niter: int = 4):
    """``torch.svd_lowrank`` with a fixed start so stored factors are reproducible.

    ``svd_lowrank`` draws its random start from the default generator of the
    tensor's device; the device RNG state is saved, seeded, and restored.
    """
    device = delta.device
    if device.type == "cuda":
        state = torch.cuda.get_rng_state(device)
        torch.cuda.manual_seed(0)
    else:
        state = torch.get_rng_state()
        torch.manual_seed(0)
    try:
        return torch.svd_lowrank(delta, q=q, niter=niter)
    finally:
        if device.type == "cuda":
            torch.cuda.set_rng_state(state, device)
        else:
            torch.set_rng_state(state)


def _low_rank_params(arm: str) -> tuple[str, ...]:
    return LOW_RANK_PARAMS_ALIGNED if arm == "aligned" else LOW_RANK_PARAMS


def state_fingerprint(state: dict[str, torch.Tensor]) -> str:
    """SHA-256 over the tensor names, shapes and float32 bytes of a state dict."""
    h = hashlib.sha256()
    for key in sorted(state):
        arr = state[key].detach().float().cpu().contiguous().numpy()
        h.update(key.encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def encode_state(
    trained: dict[str, torch.Tensor],
    init: dict[str, torch.Tensor],
    arm: str,
    rank: int = DEFAULT_RANK,
    oversample: int = DEFAULT_OVERSAMPLE,
    device: str | torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Encode one trained head relative to its seeded initialisation.

    ``device`` is where the (randomised) low-rank SVD is computed; it defaults
    to CUDA when available because the 5056 x 5056 matrices are slow on CPU.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # svd_lowrank starts from a random Gaussian matrix; fix its seed so the
    # stored factors are reproducible.
    low_rank = set(_low_rank_params(arm))
    out: dict[str, np.ndarray] = {}
    for key in sorted(trained):
        w = trained[key].detach().float().cpu()
        base = init[key].detach().float().cpu()
        if key in low_rank and w.ndim == 2:
            delta = (w - base).to(device)
            q = min(rank + oversample, min(w.shape))
            u, s, v = _svd_lowrank_deterministic(delta, q)
            u, s, v = u[:, :rank].cpu(), s[:rank].cpu(), v[:, :rank].cpu()
            out[f"{arm}/{key}/u"] = u.half().numpy()
            out[f"{arm}/{key}/s"] = s.float().numpy()
            out[f"{arm}/{key}/v"] = v.T.contiguous().half().numpy()   # stored as (rank, n)
        elif w.ndim == 2:
            out[f"{arm}/{key}/full"] = w.half().numpy()
        else:
            out[f"{arm}/{key}/full"] = w.float().numpy()
    return out


def decode_state(
    arrays: dict[str, np.ndarray],
    init: dict[str, torch.Tensor],
    arm: str,
) -> dict[str, torch.Tensor]:
    """Rebuild the trained state dict from its checkpoint arrays."""
    prefix = f"{arm}/"
    state: dict[str, torch.Tensor] = {}
    keys = {k[len(prefix):].rsplit("/", 1)[0] for k in arrays if k.startswith(prefix)}
    for key in sorted(keys):
        base = init[key].detach().float().cpu()
        if f"{prefix}{key}/full" in arrays:
            arr = arrays[f"{prefix}{key}/full"]
            state[key] = torch.from_numpy(np.asarray(arr)).float().reshape(base.shape)
        else:
            u = torch.from_numpy(np.asarray(arrays[f"{prefix}{key}/u"])).float()
            s = torch.from_numpy(np.asarray(arrays[f"{prefix}{key}/s"])).float()
            v = torch.from_numpy(np.asarray(arrays[f"{prefix}{key}/v"])).float()   # (rank, n)
            state[key] = base + (u * s) @ v
    return state


def save_checkpoint(
    path: str | Path,
    arms: dict[str, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]],
    rank: int = DEFAULT_RANK,
    device: str | torch.device | None = None,
) -> Path:
    """Write a split checkpoint.

    ``arms`` maps arm name -> (trained state dict, initial state dict).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    init_hash = {}
    for arm, (trained, init) in arms.items():
        arrays.update(encode_state(trained, init, arm, rank=rank, device=device))
        init_hash[arm] = state_fingerprint(init)
    arrays["meta"] = np.array(json.dumps(
        {"rank": rank, "arms": sorted(arms), "init_fingerprint": init_hash}, sort_keys=True
    ))
    with open(path, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    return path


def load_checkpoint(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """Read a checkpoint written by :func:`save_checkpoint`."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("meta")))
    return arrays, meta


def check_init_fingerprint(meta: dict, arm: str, init: dict[str, torch.Tensor]) -> None:
    """Raise if the rebuilt initial weights differ from the ones used to train.

    The seeder is deterministic across PyTorch versions, but a silent change in
    default initialisation would corrupt the stored low-rank updates; this guard
    turns that into a clear error.
    """
    expected = meta.get("init_fingerprint", {}).get(arm)
    if expected is None:
        return
    got = state_fingerprint(init)
    if got != expected:
        raise RuntimeError(
            f"Initial-weight fingerprint mismatch for arm {arm!r}: checkpoint {expected[:12]}, "
            f"rebuilt {got[:12]}. The checkpoint was trained with a different torch initialisation."
        )
