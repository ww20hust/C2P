#!/usr/bin/env python
"""Synthetic-cohort walkthrough of the alignment, target–indication, ADR and clinical stages.

The PTC / organoid analysis (Fig. 6) runs on the bundled real PTC data through
``scripts/run_demo.py``.  This script covers the remaining stages on a synthetic
cohort with the study's shape and writes figures + JSON results to the output directory:

1. four-view contrastive alignment of compound structures, protein sequences,
   compound-perturbed and gene-perturbed profiles (Fig. 2)
2. cross-view correspondence, retrieval and MOA neighbourhood purity (Figs 2, 3)
3. target-indication clinical progression, with and without genetic support (Fig. 4)
4. population-level ADR prediction across three representations (Fig. 5A-B)
5. drug-holdout clinical prediction, patient-only vs drug-informed (Figs 7/10)

Usage
-----
    python scripts/run_synthetic.py --config configs/config.yaml
    python scripts/run_synthetic.py --out artifacts/demo --patients 800 --epochs 8

This is a *smoke/illustration* run: numbers come from synthetic data and are
not the paper's results. See docs/RESULTS_MAP.md for the mapping.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c2p import figures  # noqa: E402
from c2p.data import holdouts, schema, simulation  # noqa: E402
from c2p.evaluation import adverse_reactions as adr_eval  # noqa: E402
from c2p.evaluation import alignment as align_eval  # noqa: E402
from c2p.evaluation import clinical_holdout as clin_eval  # noqa: E402
from c2p.evaluation import retrieval_purity as rp_eval  # noqa: E402
from c2p.models.clinical import build_model_pair  # noqa: E402
from c2p.models.patient_state import StaticPatientEncoder  # noqa: E402
from c2p.training.clinical import TrainConfig  # noqa: E402
from c2p.training.contrastive import (  # noqa: E402
    AlignmentConfig,
    PerturbationTable,
    align_perturbation_representation,
)
from c2p.evaluation import target_indication as ti_eval  # noqa: E402
from c2p.utils import ensure_dir, save_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    p.add_argument("--out", default=None, help="output directory (overrides config)")
    p.add_argument("--patients", type=int, default=None)
    p.add_argument("--drugs", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None, help="alignment epochs")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from c2p.config import load_config

    cfg = load_config(args.config)
    demo = cfg["demo"]
    if args.patients:
        demo["n_patients"] = args.patients
    if args.drugs:
        demo["n_drugs"] = args.drugs
    if args.seed is not None:
        demo["seed"] = args.seed
    out = ensure_dir(args.out or demo["out_dir"])
    print(f"[c2p] writing results to {out}")

    sim_cfg = simulation.SimulationConfig(
        n_patients=demo["n_patients"],
        n_drugs=demo["n_drugs"],
        n_features=demo["n_features"],
        seed=demo["seed"],
    )
    table = simulation.make_drug_table(sim_cfg, n_bits=256, n_genes=128)
    rng = np.random.default_rng(demo["seed"])
    n_compounds = len(table.drugs)
    n_genes = 24
    n_profiles = 3

    # ---------------- 1. four-view contrastive alignment (Fig. 2) ----------------
    # Synthetic four-view table. Compounds and genes share a latent code; a
    # compound's structure and profiles are noisy views of it, a gene's protein
    # embedding and gene-perturbed profiles are noisy views of the gene latent.
    latent_c = rng.normal(size=(n_compounds, 16))
    latent_g = rng.normal(size=(n_genes, 16))
    structure = (latent_c @ rng.normal(size=(16, table.structure.shape[1])) * 0.5
                 + rng.normal(scale=0.6, size=(n_compounds, table.structure.shape[1]))).astype(np.float32)
    protein = (latent_g @ rng.normal(size=(16, 96)) * 0.5 + rng.normal(scale=0.6, size=(n_genes, 96))).astype(np.float32)
    compound_profiles = [
        (np.tile(latent_c[i] @ rng.normal(size=(16, 128)) * 0.5, (n_profiles, 1))
         + rng.normal(scale=0.3, size=(n_profiles, 128))).astype(np.float32)
        for i in range(n_compounds)
    ]
    gene_profiles = [
        (np.tile(latent_g[g] @ rng.normal(size=(16, 128)) * 0.5, (n_profiles, 1))
         + rng.normal(scale=0.3, size=(n_profiles, 128))).astype(np.float32)
        for g in range(n_genes)
    ]
    # known compound-target pairs: nearest gene latent for each compound
    sim = latent_c @ latent_g.T
    edges = np.column_stack([np.arange(n_compounds), np.argmax(sim, axis=1)]).astype(np.int64)
    ptable = PerturbationTable(
        compound_structure=structure, compound_profiles=compound_profiles,
        protein=protein, gene_profiles=gene_profiles, edges=edges,
    )
    a_cfg = AlignmentConfig(**{**cfg["alignment"], "device": args.device})
    if args.epochs:
        a_cfg.epochs = args.epochs
    a_cfg.epochs = min(a_cfg.epochs, 20)
    model, align_info = align_perturbation_representation(
        ptable, cfg=a_cfg, out_dir=out / "alignment"
    )
    import torch

    with torch.no_grad():
        z_s = model.encode_structure(torch.as_tensor(structure)).numpy()
        z_p = model.encode_protein(torch.as_tensor(protein)).numpy()
        # one embedding per compound / gene: mean over its profiles, re-normalised
        z_cp = torch.stack([
            torch.nn.functional.normalize(
                model.encode_compound_profile(torch.as_tensor(p)).mean(dim=0), dim=0
            ) for p in compound_profiles
        ]).numpy()
        z_gp = torch.stack([
            torch.nn.functional.normalize(
                model.encode_gene_profile(torch.as_tensor(p)).mean(dim=0), dim=0
            ) for p in gene_profiles
        ]).numpy()

    # evaluation pairs: structure-to-own-profile for every compound; sequence-to-own-profile
    # for every gene; compound-target edges from the known pairs
    struct_prof_pairs = np.column_stack([np.arange(n_compounds), np.arange(n_compounds)])
    seq_prof_pairs = np.column_stack([np.arange(n_genes), np.arange(n_genes)])
    four = align_eval.compare_four_views(
        z_s, z_p, z_cp, z_gp, edges, struct_prof_pairs, seq_prof_pairs,
        n_random=20_000, seed=demo["seed"],
    )
    four_dict = {k: v.as_dict() for k, v in four.items()}
    save_json(four_dict, out / "fig2_four_view.json")
    figures.figure_four_view(four_dict, str(out / "fig2_four_view.png"))
    print("[c2p] four-view alignment: " + ", ".join(
        f"{k} AUROC={v['auroc']:.3f} matched={v['matched_mean']:.3f}" for k, v in four_dict.items()
    ))

    # retrieval in both directions (kept for the two-view metrics)
    retrieval = rp_eval.cross_modal_retrieval_report(z_s, z_cp, ks=tuple(cfg["retrieval"]["ks"]))
    save_json(retrieval.as_dict(), out / "fig2_retrieval.json")

    # ---------------- 2. MOA neighbourhood purity (Fig. 3E) ----------------
    moa = np.array([f"moa_{i % 5}" for i in range(len(table.drugs))])
    z_compound_token = np.concatenate([z_s, z_cp], axis=1)
    moa_report = rp_eval.moa_neighbourhood_report(
        z_compound_token, moa, classes=sorted(set(moa))
    )
    save_json(moa_report, out / "fig3_moa_purity.json")

    # ---------------- 3. target-indication progression (Fig. 4) ----------------
    ti = simulation.simulate_target_indication(n_targets=60, n_indications=25, n_pairs=2400, seed=demo["seed"])
    ti_cfg = ti_eval.ProgressionConfig(n_folds=3, n_seeds=1, epochs=40, hidden=64, batch_size=128)
    ti_res = ti_eval.evaluate_target_indication(
        ti["target_repr"], ti["indication_repr"], ti["y"], ti["target_ids"], ti["indication_ids"],
        ti["supported"], cfg=ti_cfg, model_name="target_indication",
    )
    ti_gen = ti_eval.evaluate_target_indication(
        ti["target_repr"], ti["indication_repr"], ti["y"], ti["target_ids"], ti["indication_ids"],
        ti["supported"], genetic_text_repr=ti["genetic_text"], cfg=ti_cfg,
        model_name="target_indication_genetic",
    )
    baseline = ti_eval.genetic_support_baseline(ti["y"], ti["supported"])
    ti_summary = {
        "genetic_support_baseline": baseline,
        "target_indication": [r.as_dict() for r in ti_res],
        "target_indication_genetic": [r.as_dict() for r in ti_gen],
    }
    save_json(ti_summary, out / "fig4_target_indication.json")
    figures.figure_target_indication(ti_summary, str(out / "fig4_target_indication.png"))
    print("[c2p] target-indication AUROC: " + ", ".join(
        f"{r.setting}={r.auroc_mean:.3f}" for r in ti_res
    ) + f"; genetic-only={baseline['auroc']:.3f}")

    # ---------------- 4. ADR prediction (Fig. 5A-B) ----------------
    # Each HLT needs >=10 positive drugs to be evaluable, so the demo needs a
    # drug pool large enough to satisfy that threshold (the paper's 848 HLTs
    # rest on a ~12k-drug pool).
    labels, observed = simulation.simulate_adr_labels(
        table, n_hlt=40, positives_per_hlt=max(10, len(table.drugs) // 3), seed=demo["seed"]
    )
    coverage = np.ones(len(table.drugs), dtype=bool)
    adr_args = {k: v for k, v in cfg["adr"].items() if k != "auroc_threshold"}
    adr_cfg = adr_eval.ADRConfig(**adr_args)
    adr_cfg.epochs = min(adr_cfg.epochs, 60)
    features = {
        "integrated": np.concatenate([z_s, z_cp], axis=1),
        "structure": z_s,
        "transcriptome": z_cp,
    }
    results = [
        adr_eval.cross_validate_adr(
            f, labels, observed, coverage, name, adr_cfg,
            auroc_threshold=cfg["adr"]["auroc_threshold"],
        )
        for name, f in features.items()
    ]
    fried = adr_eval.compare_representations(results)
    adr_summary = {
        "representations": [
            {
                "name": r.name,
                "n_evaluable": r.n_evaluable,
                "fraction_auroc_above": r.fraction_auroc_above,
            }
            for r in results
        ],
        "friedman": {
            "average_ranks": fried.average_ranks,
            "q": fried.q,
            "p": fried.p,
            "n_terms": fried.n_terms,
            "nemenyi_cd": fried.nemenyi_cd,
            "bonferroni_dunn_cd": fried.bonferroni_dunn_cd,
        },
    }
    save_json(adr_summary, out / "fig5_adr.json")
    figures.figure_adr(adr_summary, str(out / "fig5_adr.png"))
    print(f"[c2p] ADR mean ranks: {adr_summary['friedman']['average_ranks']}")

    # ---------------- 5. drug-holdout clinical prediction (Figs 7/10) ----------------
    presc, visits, outcomes = simulation.simulate_longitudinal(sim_cfg, table)
    # Drug tokens come from the *aligned* encoders (structure ⊕ perturbed-cell
    # profile), never from clinical outcomes — this is the paper's construction.
    drug_tokens = np.concatenate([z_s, z_cp], axis=1)
    drug_tokens = drug_tokens / np.linalg.norm(drug_tokens, axis=1, keepdims=True)
    vocab = {d: i for i, d in enumerate(table.drugs)}
    pids = np.array(sorted(presc.patient_id.unique()))
    batch = schema.build_patient_batch(
        visits, pids, presc.set_index("patient_id")["drug"], drug_tokens, vocab,
        max_visits=cfg["clinical"]["max_visits"],
    )
    targets = outcomes.set_index("patient_id").loc[pids, "event"].to_numpy(dtype=np.float32)
    n_feat = batch.values.shape[-1]

    train_keys = {"epochs", "batch_size", "lr", "weight_decay", "patience", "task", "seed"}
    t_cfg = TrainConfig(**{k: v for k, v in cfg["clinical"].items() if k in train_keys}, device=args.device)
    holdout_results = []
    for drug in table.drugs:
        split = holdouts.drug_holdout(presc, drug)
        holdouts.assert_no_leakage(split, presc)
        pair = build_model_pair(
            lambda: StaticPatientEncoder(n_feat, hidden=cfg["clinical"]["hidden"]),
            drug_dim=drug_tokens.shape[1],
            out_dim=1,
            hidden=cfg["clinical"]["hidden"],
        )
        holdout_results.append(clin_eval.evaluate_drug_holdout(pair, batch, targets, split, t_cfg))
    summary = clin_eval.summarise_deltas(holdout_results)
    save_json(summary, out / "fig10_holdout.json")
    figures.figure_holdout(summary, str(out / "fig10_holdout.png"))
    print(f"[c2p] holdout mean Δauroc={summary['mean_delta'].get('auroc', float('nan')):+.3f} "
          f"over {len(holdout_results)} drugs")

    save_json(
        {"config": {"demo": demo, "alignment_epochs": a_cfg.epochs}, "alignment": align_info},
        out / "run_manifest.json",
    )
    print("[c2p] done.")


if __name__ == "__main__":
    main()
