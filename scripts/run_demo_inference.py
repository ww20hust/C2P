#!/usr/bin/env python
"""PTC organoid demo, inference-only path: rerun the evaluation from saved weights.

This is the second way to reproduce the organoid results. Instead of training,
it reloads the trained perturbation heads shipped with the repository
(``weights/ptc/split_XX.npz``, produced by ``scripts/run_demo.py``) and runs
the same scoring:

  for each of the 20 splits and each arm (structure, aligned, structure_seed2):
      predict all 313 rows with the saved head
      score per-gene Pearson r on the held-out rows (patient-centred, raw)
  then the aligned-vs-structure contrast, sign-flip permutation test,
  Benjamini-Hochberg FDR and seed-noise floor, exactly as in run_demo.py.

No training happens here; on CPU this takes about a minute.

Usage
-----
    python scripts/run_demo_inference.py                      # use weights/ptc/
    python scripts/run_demo_inference.py --weights weights/ptc --out artifacts/ptc_inference
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c2p import ptc_report  # noqa: E402
from c2p.data.ptc_bundle import (  # noqa: E402
    PTC_N_DRUGS,
    PTC_N_GENES,
    PTC_N_PATIENTS,
    PTC_N_ROWS,
    load_ptc_bundle,
    load_splits,
)
from c2p.evaluation import organoid as organoid_eval  # noqa: E402
from c2p.models.organoid_checkpoint import (  # noqa: E402
    check_init_fingerprint,
    decode_state,
    load_checkpoint,
)
from c2p.training.organoid import (  # noqa: E402
    OrganoidTrainConfig,
    predict_ptc_with_state,
    ptc_initial_state,
)
from c2p.utils import ensure_dir  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", default=None, help="path to ptc_inputs.npz (default: data/ptc/)")
    p.add_argument("--weights", default=str(ROOT / "weights" / "ptc"),
                   help="directory with split_XX.npz checkpoints (default: weights/ptc)")
    p.add_argument("--splits", type=int, default=20, help="number of splits to score (max 20)")
    p.add_argument("--device", default=None, help="cpu | mps | cuda (default: best available)")
    p.add_argument("--out", default="artifacts/ptc_inference")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)

    out = ensure_dir(args.out)
    weights_dir = Path(args.weights)
    bundle = load_ptc_bundle(args.bundle)
    splits = load_splits(n_splits=args.splits, bundle=bundle)
    info = bundle.summary()
    assert (info["n_rows"], info["n_patients"], info["n_drugs"], info["n_genes"]) == (
        PTC_N_ROWS, PTC_N_PATIENTS, PTC_N_DRUGS, PTC_N_GENES,
    )
    files = [weights_dir / f"split_{s:02d}.npz" for s in range(len(splits))]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} checkpoint(s) not found under {weights_dir}, e.g. {missing[0]}. "
            "Run scripts/run_demo.py once to produce them, or point --weights at the shipped set."
        )
    print(f"[c2p] PTC bundle: {info['n_rows']} observations, {info['n_patients']} patients "
          f"({info['patients_per_cohort']}), {info['n_drugs']} drugs, {info['n_genes']} genes")
    print(f"[c2p] inference from {len(files)} checkpoints in {weights_dir}; out = {out}")

    cfg = OrganoidTrainConfig(device=args.device)
    init_states = {arm: ptc_initial_state(bundle, arm) for arm in ptc_report.ARMS}
    t_start = time.time()
    per_arm: dict[str, list[dict[str, np.ndarray]]] = {arm: [] for arm in ptc_report.ARMS}
    logs: list[dict] = []
    meta_seen = None
    for s, split in enumerate(splits):
        arrays, meta = load_checkpoint(files[s])
        meta_seen = meta_seen or meta
        if arrays is None:
            raise RuntimeError(f"empty checkpoint {files[s]}")
        t0 = time.time()
        for arm in ptc_report.ARMS:
            check_init_fingerprint(meta, arm, init_states[arm])
            state = decode_state(arrays, init_states[arm], arm)
            pred = predict_ptc_with_state(bundle, arm, state, cfg)
            per_arm[arm].append(organoid_eval.split_gene_metrics(pred, bundle, split))
        logs.append({"split": s, "checkpoint": files[s].name, "seconds": round(time.time() - t0, 1)})
        print(f"[split {s:2d}] scored 3 arms from {files[s].name} ({logs[-1]['seconds']}s)", flush=True)

    summary, primary, raw = ptc_report.build_report(per_arm, bundle)
    manifest = {
        "data": info,
        "mode": "inference",
        "weights": {"dir": str(weights_dir), "files": len(files), "rank": meta_seen.get("rank")},
        "training": "none (weights loaded from checkpoints)",
    }
    ptc_report.write_report(out, summary, primary, raw, logs=logs, manifest=manifest)
    ptc_report.print_summary(summary)
    print(f"\n[c2p] wrote {out} in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
