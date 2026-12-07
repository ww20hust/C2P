#!/usr/bin/env python
"""End-to-end demo on the synthetic cohort.

Runs every analysis stage in the paper's order on the simulator and writes
figures + JSON results into the configured output directory:

1. contrastive alignment of structure and transcriptome views (Fig. 2)
2. cross-modal retrieval and MOA neighbourhood purity (Figs 2F, 3E)
3. population-level ADR prediction across three representations (Fig. 4A-B)
4. drug-holdout clinical prediction, patient-only vs drug-informed (Figs 6/9)

Usage
-----
    python scripts/run_demo.py --config configs/config.yaml
    python scripts/run_demo.py --out artifacts/demo --patients 800 --epochs 8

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
from c2p.training.contrastive import AlignmentConfig, align_drug_representation  # noqa: E402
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

    # ---------------- 1. contrastive alignment (Fig. 2) ----------------
    profiles = [
        np.tile(table.transcriptome[i], (3, 1)) + rng.normal(scale=0.05, size=(3, table.transcriptome.shape[1]))
        for i in range(len(table.drugs))
    ]
    a_cfg = AlignmentConfig(**{**cfg["alignment"], "device": args.device})
    if args.epochs:
        a_cfg.epochs = args.epochs
    a_cfg.epochs = min(a_cfg.epochs, 20)  # demo-sized
    model, align_info = align_drug_representation(
        table.structure, profiles, cfg=a_cfg, out_dir=out / "alignment"
    )
    import torch

    with torch.no_grad():
        z_s = model.encode_structure(torch.as_tensor(table.structure)).numpy()
        z_t = model.encode_transcriptome(torch.as_tensor(table.transcriptome)).numpy()

    similarity = align_eval.compare_modalities(
        table.structure, table.transcriptome, z_s, z_t, n_random=20_000, seed=demo["seed"]
    )
    retrieval = rp_eval.cross_modal_retrieval_report(z_s, z_t, ks=tuple(cfg["retrieval"]["ks"]))
    save_json(similarity.as_dict(), out / "fig2_similarity.json")
    save_json(retrieval.as_dict(), out / "fig2_retrieval.json")
    figures.figure_similarity(similarity.as_dict(), retrieval.as_dict(), str(out / "fig2_similarity.png"))
    print(f"[c2p] alignment: matched={similarity.matched_mean:.3f} "
          f"recall@1={retrieval.structure_to_transcriptome[1]:.2f}")

    # ---------------- 2. MOA neighbourhood purity (Fig. 3E) ----------------
    moa = np.array([f"moa_{i % 5}" for i in range(len(table.drugs))])
    moa_report = rp_eval.moa_neighbourhood_report(
        np.concatenate([z_s, z_t], axis=1), moa, classes=sorted(set(moa))
    )
    save_json(moa_report, out / "fig3_moa_purity.json")

    # ---------------- 3. ADR prediction (Fig. 4A-B) ----------------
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
        "integrated": np.concatenate([z_s, z_t], axis=1),
        "structure": z_s,
        "transcriptome": z_t,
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
    save_json(adr_summary, out / "fig4_adr.json")
    figures.figure_adr(adr_summary, str(out / "fig4_adr.png"))
    print(f"[c2p] ADR mean ranks: {adr_summary['friedman']['average_ranks']}")

    # ---------------- 4. drug-holdout clinical prediction (Figs 6/9) ----------------
    presc, visits, outcomes = simulation.simulate_longitudinal(sim_cfg, table)
    # Drug tokens come from the *aligned* encoders (structure ⊕ perturbed-cell
    # profile), never from clinical outcomes — this is the paper's construction.
    drug_tokens = np.concatenate([z_s, z_t], axis=1)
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
    save_json(summary, out / "fig9_holdout.json")
    figures.figure_holdout(summary, str(out / "fig9_holdout.png"))
    print(f"[c2p] holdout mean Δauroc={summary['mean_delta'].get('auroc', float('nan')):+.3f} "
          f"over {len(holdout_results)} drugs")

    save_json(
        {"config": {"demo": demo, "alignment_epochs": a_cfg.epochs}, "alignment": align_info},
        out / "run_manifest.json",
    )
    print("[c2p] done.")


if __name__ == "__main__":
    main()
