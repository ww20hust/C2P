#!/usr/bin/env python
"""PTC organoid demo: drug-induced transcriptional responses in patient-derived tumour cells.

Drug-perturbation transcriptomes of PTC, measured before and after treatment, are
public data, so this analysis is included as the runnable demo. It runs end-to-end
on the bundled PTC data (``data/ptc/ptc_inputs.npz``): 313 (patient, drug)
observations from 26 patients and 39 drugs over 978 L1000 landmark genes.

For each of 20 random 20% (patient, drug) hold-outs (225 train / 25 validation /
63 test rows), two arms are trained through the same sliding-window
cross-attention perturbation head:

  structure   structure-only drug vector
  aligned     aligned structure + perturbation drug token

Both drug inputs are projected to the same working width inside the head. A third
arm re-trains the structure arm with a second seed to measure the empirical
seed-noise floor.

For each gene, Pearson r is computed over the held-out rows between predicted
and observed drug-induced changes.  The primary readout is patient-centred
(each side has its patient's mean training response subtracted); raw change is
reported as the secondary readout.  Genes are tested with a sign-flip
permutation test over splits and Benjamini-Hochberg FDR, and compared with the
seed-noise floor.

Usage
-----
    python scripts/run_demo.py                       # all 20 splits, 3 arms
    python scripts/run_demo.py --splits 3 --epochs 15   # quick trial run
    python scripts/run_demo.py --device mps          # use the Apple GPU
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c2p import figures  # noqa: E402
from c2p.data.ptc_bundle import (  # noqa: E402
    PTC_N_DRUGS,
    PTC_N_GENES,
    PTC_N_PATIENTS,
    PTC_N_ROWS,
    load_ptc_bundle,
    load_splits,
)
from c2p.evaluation import organoid as organoid_eval  # noqa: E402
from c2p.models.organoid import PerturbationDims  # noqa: E402
from c2p.training.organoid import PTC_ARMS, OrganoidTrainConfig, train_ptc_arm  # noqa: E402
from c2p.utils import ensure_dir, save_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", default=None, help="path to ptc_inputs.npz (default: data/ptc/)")
    p.add_argument("--splits", type=int, default=20, help="number of splits to run (max 20)")
    p.add_argument("--epochs", type=int, default=100, help="max epochs per arm")
    p.add_argument("--patience", type=int, default=10, help="early-stopping patience")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default=None, help="cpu | mps | cuda (default: best available)")
    p.add_argument("--out", default="artifacts/ptc")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)

    out = ensure_dir(args.out)
    bundle = load_ptc_bundle(args.bundle)
    splits = load_splits(n_splits=args.splits, bundle=bundle)
    info = bundle.summary()
    assert (info["n_rows"], info["n_patients"], info["n_drugs"], info["n_genes"]) == (
        PTC_N_ROWS, PTC_N_PATIENTS, PTC_N_DRUGS, PTC_N_GENES,
    )
    print(f"[c2p] PTC bundle: {info['n_rows']} observations, {info['n_patients']} patients "
          f"({info['patients_per_cohort']}), {info['n_drugs']} drugs, {info['n_genes']} genes")
    print(f"[c2p] {len(splits)} splits x 3 arms; out = {out}")

    cfg = OrganoidTrainConfig(
        epochs=args.epochs, patience=args.patience, batch_size=args.batch_size, lr=args.lr,
        device=args.device,
    )
    t_start = time.time()
    per_arm: dict[str, list[dict[str, np.ndarray]]] = {"structure": [], "aligned": [], "structure_seed2": []}
    logs: list[dict] = []
    for s, split in enumerate(splits):
        for arm_key in ("structure", "aligned", "structure_seed2"):
            t0 = time.time()
            pred, run_info = train_ptc_arm(bundle, arm_key, split, cfg)
            per_arm[arm_key].append(organoid_eval.split_gene_metrics(pred, bundle, split))
            run_info.update({"split": s, "seconds": round(time.time() - t0, 1)})
            logs.append(run_info)
            print(f"[split {s:2d}] {arm_key:16s} valid_pearson={run_info['best_valid_pearson']:.4f} "
                  f"epochs={run_info['epochs_run']:3d} ({run_info['seconds']}s)", flush=True)

    arms = {k: organoid_eval.stack_arm_metrics(v) for k, v in per_arm.items()}
    genes = list(bundle.genes)
    primary = organoid_eval.gene_contrast(
        arms["aligned"], arms["structure"], genes, readout="ctr",
        noise_arm=arms["structure_seed2"],
    )
    raw = organoid_eval.gene_contrast(
        arms["aligned"], arms["structure"], genes, readout="raw",
        noise_arm=arms["structure_seed2"],
    )

    summary = {"primary": {"readout": "patient-centred", **primary.summary()},
               "secondary": {"readout": "raw", **raw.summary()},
               "n_splits": len(splits)}
    save_json(summary, out / "organoid_summary.json")
    save_json(primary.per_gene_table(), out / "per_gene_patient_centred.json")
    save_json(raw.per_gene_table(), out / "per_gene_raw.json")
    save_json(logs, out / "training_log.json")
    save_json({"data": info,
               "training": {**cfg.__dict__, "arms": {k: {"seed": v[1], "drug_input": v[0]}
                                                      for k, v in PTC_ARMS.items()},
                            "stopping_rule": "weights at the stopping epoch (validation Pearson, patience)"},
               "parameters_aligned_arm": organoid_eval.parameter_table(
                   PerturbationDims(n_genes=PTC_N_GENES, drug_dim=128)),
               "parameters_structure_arm": organoid_eval.parameter_table(
                   PerturbationDims(n_genes=PTC_N_GENES, drug_dim=512))},
              out / "run_manifest.json")

    figures.figure_organoid(
        {
            "corr_structure": primary.corr_structure,
            "corr_aligned": primary.corr_aligned,
            "diff": primary.diff,
            "gene_names": primary.gene_names,
            "favours_aligned": primary.favours_aligned,
            "favours_structure": primary.favours_structure,
            "noise_floor": primary.noise_floor,
        },
        str(out / "organoid_response.png"),
    )

    p, sec = summary["primary"], summary["secondary"]
    print("\n=== patient-centred change (primary) ===")
    print(f"  noise floor |Δr| 95th pct : {p['noise_floor']:.4f}")
    print(f"  genes favouring aligned   : {p['n_genes_favouring_aligned']}/{p['n_genes']}")
    print(f"  significantly better/worse: {p['n_favours_aligned']} / {p['n_favours_structure']}")
    print(f"  mean / median Δr          : {p['mean_paired_diff']:+.5f} / {p['median_paired_diff']:+.5f}")
    print(f"  median r structure→aligned: {p['median_corr_structure']:.3f} → {p['median_corr_aligned']:.3f}")
    print("\n=== raw change (secondary) ===")
    print(f"  noise floor |Δr| 95th pct : {sec['noise_floor']:.4f}")
    print(f"  genes favouring aligned   : {sec['n_genes_favouring_aligned']}/{sec['n_genes']}; "
          f"significant better/worse: {sec['n_favours_aligned']} / {sec['n_favours_structure']}")
    print(f"  median r structure→aligned: {sec['median_corr_structure']:.3f} → {sec['median_corr_aligned']:.3f}")
    print(f"\n[c2p] wrote {out} in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
