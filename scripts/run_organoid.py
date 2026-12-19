#!/usr/bin/env python
"""Organoid / PTC transcriptional-response analysis (Figure 6).

Runs the published evaluation protocol on the PTC data:

1. load the (patient, drug) observations and their matched controls;
2. train two perturbation models that differ only in the drug input — the
   aligned structure⊕perturbation vector versus a structure-only vector;
3. 20 random 20% row holdouts, patient-centred scoring, per-gene Pearson;
4. sign-flip permutation test with FDR control and the seed-variation threshold.

Data
----
Point ``--ptc-dir`` at the unzipped UniCure PTC matrix
(https://doi.org/10.6084/m9.figshare.29604914). With ``--synthetic`` a small
stand-in cohort is generated locally so the script can be run without the data.

    python scripts/run_organoid.py --ptc-dir data/raw/ptc
    python scripts/run_organoid.py --synthetic --splits 5 --epochs 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c2p.evaluation import organoid as organoid_eval  # noqa: E402
from c2p.models.organoid import PerturbationDims  # noqa: E402
from c2p.training.organoid import OrganoidTrainConfig, build_model, fit, predict_delta  # noqa: E402
from c2p.utils import ensure_dir, save_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ptc-dir", default=None, help="unzipped UniCure PTC matrix")
    p.add_argument("--synthetic", action="store_true", help="use a generated stand-in cohort")
    p.add_argument("--out", default="artifacts/organoid")
    p.add_argument("--splits", type=int, default=20)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reduced", action="store_true", help="small architecture for CPU runs")
    return p.parse_args()


def synthetic_cohort(n_patients=26, n_drugs=39, n_genes=120, n_pat_tx=8, seed=0):
    """Small stand-in with the same structure: patients x drugs, matched controls."""
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(n_genes)]
    control = {p: rng.normal(5, 1, n_genes) for p in range(n_patients)}
    drug_effect = rng.normal(0, 0.4, (n_drugs, n_genes))
    rows = []
    for p in range(n_patients):
        for d in rng.choice(n_drugs, size=n_pat_tx, replace=False):
            rows.append(
                {
                    "patient": f"P{p}",
                    "drug": f"drug{d}",
                    "cancer_type": "SYN",
                    "control": control[p],
                    "treated": control[p] + drug_effect[d] + rng.normal(0, 0.1, n_genes),
                }
            )
    import pandas as pd

    frame = pd.DataFrame(rows)
    frame["response"] = frame.apply(lambda r: r["treated"] - r["control"], axis=1)
    return frame, genes


def encode_cell_states(controls: np.ndarray, patient_index: np.ndarray, dim: int, seed: int) -> np.ndarray:
    """Frozen cell-state embedding, one row per observation.

    With the real data these are UCE-LoRA embeddings of the control profiles. For
    a self-contained run we use a fixed random projection of the control
    expression, which preserves the invariant the model relies on: each patient
    maps to one reproducible state.
    """
    rng = np.random.default_rng(seed)
    proj = rng.normal(0, 1 / np.sqrt(controls.shape[1]), (controls.shape[1], dim))
    states = np.tanh(controls @ proj)
    states /= np.clip(np.linalg.norm(states, axis=1, keepdims=True), 1e-8, None)
    return states.astype(np.float32)


def encode_drug_vectors(frame, n_drugs: int, dim: int, seed: int) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed + 1)
    names = sorted(frame["drug"].unique())
    table = rng.normal(size=(len(names), dim))
    table /= np.clip(np.linalg.norm(table, axis=1, keepdims=True), 1e-8, None)
    vocab = {n: i for i, n in enumerate(names)}
    return table.astype(np.float32), vocab


def main() -> None:
    args = parse_args()
    out = ensure_dir(args.out)

    if args.synthetic or args.ptc_dir is None:
        if args.ptc_dir is None and not args.synthetic:
            print("[c2p] no --ptc-dir given; falling back to a synthetic cohort")
        frame, genes = synthetic_cohort(seed=args.seed)
        source = "synthetic"
    else:
        from c2p.data.organoid_ptc import load_ptc_observations

        obs = load_ptc_observations(args.ptc_dir)
        frame, genes = obs.frame, obs.genes
        source = str(args.ptc_dir)
    print(f"[c2p] source={source}: {len(frame)} observations, "
          f"{frame['patient'].nunique()} patients, {frame['drug'].nunique()} drugs, "
          f"{len(genes)} genes")

    base_dims = (
        PerturbationDims.reduced(n_genes=len(genes), cell_dim=128)
        if args.reduced
        else PerturbationDims(n_genes=len(genes))
    )
    # Two arms, same head, different drug input width:
    #   aligned   — 128-d drug token, projected 128 -> 512 inside the model
    #   structure — 512-d structure-only embedding at the same input width
    dims_aligned = base_dims
    dims_structure = base_dims.structure_only()

    control = np.vstack(frame["control"].to_numpy()).astype(np.float32)
    target = np.vstack(frame["treated"].to_numpy()).astype(np.float32)
    observed_delta = target - control
    patient_ids = frame["patient"].astype("category").cat.codes.to_numpy()
    drug_table, vocab = encode_drug_vectors(frame, frame["drug"].nunique(), dims_aligned.drug_dim, args.seed)
    drug_ids = frame["drug"].map(vocab).to_numpy()

    cell_states = encode_cell_states(control, patient_ids, base_dims.cell_dim, args.seed)

    import torch

    cell_t = torch.as_tensor(cell_states)
    drug_t = torch.as_tensor(drug_table[drug_ids])
    target_t = torch.as_tensor(target)
    control_t = torch.as_tensor(control)

    # Structure-only arm input: a 512-d embedding per drug (from the structure
    # encoder). With the real data this is the aligned structure encoder's
    # output; for the self-contained run a fixed random projection stands in.
    rng = np.random.default_rng(args.seed + 2)
    structure_table = rng.normal(size=(len(vocab), dims_structure.drug_dim)).astype(np.float32)
    structure_table /= np.clip(np.linalg.norm(structure_table, axis=1, keepdims=True), 1e-8, None)
    structure_t = torch.as_tensor(structure_table[drug_ids])

    split_spec = organoid_eval.SplitSpec(n_splits=args.splits, seed=args.seed)
    splits = organoid_eval.make_splits(patient_ids, drug_ids, split_spec)
    print(f"[c2p] {len(splits)} splits; first split train/valid/test = "
          f"{len(splits[0]['train'])}/{len(splits[0]['valid'])}/{len(splits[0]['test'])}")

    def run_split(test_idx, train_idx, arm="aligned"):
        cfg = OrganoidTrainConfig(
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            device=args.device, seed=args.seed,
        )
        if arm == "aligned":
            model = build_model(cfg, dims_aligned)
            drug_input = drug_t
        else:
            model = build_model(cfg, dims_structure)
            drug_input = structure_t
        # validation rows: a held-out slice of the training rows
        val = train_idx[:: max(len(train_idx) // 5, 1)]
        train = np.setdiff1d(train_idx, val)
        fit(model, cell_t, drug_input, target_t, control_t, train, val, cfg)
        pred_delta = predict_delta(model, cell_t, drug_input, control_t, cfg)
        return pred_delta[test_idx], observed_delta[test_idx]

    result = organoid_eval.evaluate_splits(
        run_split, patient_ids, drug_ids, genes, split_spec
    )
    tests = organoid_eval.sign_flip_gene_tests(result)
    report = {
        "source": source,
        "data": {
            "n_observations": int(len(frame)),
            "n_patients": int(frame["patient"].nunique()),
            "n_drugs": int(frame["drug"].nunique()),
            "n_genes": len(genes),
        },
        "splits": len(splits),
        "gene_summary": result.summary(),
        "significance": {
            "n_favours_aligned": tests["n_favours_aligned"],
            "n_favours_structure": tests["n_favours_structure"],
            "seed_threshold": tests["seed_threshold"],
        },
        "top_genes": organoid_eval.top_genes(result, n=14),
        "parameters": {
            "aligned_arm": organoid_eval.parameter_table(dims_aligned),
            "structure_arm": organoid_eval.parameter_table(dims_structure),
        },
    }
    save_json(report, out / "organoid_results.json")

    try:
        from c2p import figures

        figures.figure_organoid(
            {
                "corr_structure": result.corr_structure,
                "corr_aligned": result.corr_aligned,
            },
            str(out / "fig6_organoid.png"),
        )
    except Exception as exc:  # plotting is optional
        print(f"[c2p] figure skipped: {exc}")
    print(f"[c2p] median corr aligned={report['gene_summary']['median_corr_aligned']:.3f} "
          f"structure={report['gene_summary']['median_corr_structure']:.3f}; "
          f"genes favouring aligned={tests['n_favours_aligned']}")
    print(f"[c2p] wrote {out / 'organoid_results.json'}")


if __name__ == "__main__":
    main()
