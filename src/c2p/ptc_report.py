"""Shared reporting for the PTC organoid demo (training and inference paths).

Both ``scripts/run_demo.py`` (train and test) and ``scripts/run_demo_inference.py``
(inference from saved weights) call :func:`build_report` on per-split, per-arm
gene metrics and :func:`write_report` to produce the JSON outputs and the figure,
so the two paths are scored and reported identically.
"""

from __future__ import annotations

from pathlib import Path

from .evaluation import organoid as organoid_eval
from .utils import ensure_dir, save_json

ARMS = ("structure", "aligned", "structure_seed2")


def build_report(
    per_arm: dict[str, list[dict]],
    bundle,
    n_perm: int = 10_000,
    seed: int = 0,
) -> tuple[dict, organoid_eval.GeneTestResult, organoid_eval.GeneTestResult]:
    """Gene-level contrast of the aligned vs structure arms.

    ``per_arm`` maps each arm in :data:`ARMS` to its per-split gene metrics
    (as returned by :func:`c2p.evaluation.organoid.split_gene_metrics`).
    Returns ``(summary, primary, raw)``.
    """
    for arm in ARMS:
        if arm not in per_arm or not per_arm[arm]:
            raise ValueError(f"missing metrics for arm {arm!r}")
    arms = {k: organoid_eval.stack_arm_metrics(v) for k, v in per_arm.items()}
    genes = list(bundle.genes)
    primary = organoid_eval.gene_contrast(
        arms["aligned"], arms["structure"], genes, readout="ctr",
        noise_arm=arms["structure_seed2"], n_perm=n_perm, seed=seed,
    )
    raw = organoid_eval.gene_contrast(
        arms["aligned"], arms["structure"], genes, readout="raw",
        noise_arm=arms["structure_seed2"], n_perm=n_perm, seed=seed,
    )
    summary = {
        "primary": {"readout": "patient-centred", **primary.summary()},
        "secondary": {"readout": "raw", **raw.summary()},
        "n_splits": int(primary.split_differences.shape[0]),
    }
    return summary, primary, raw


def write_report(
    out_dir: str | Path,
    summary: dict,
    primary: organoid_eval.GeneTestResult,
    raw: organoid_eval.GeneTestResult,
    logs: list[dict] | None = None,
    manifest: dict | None = None,
    figure: bool = True,
    figure_name: str = "organoid_response.png",
) -> Path:
    """Write summary / per-gene JSON tables, the training log, the manifest and the figure."""
    from . import figures

    out = ensure_dir(out_dir)
    save_json(summary, out / "organoid_summary.json")
    save_json(primary.per_gene_table(), out / "per_gene_patient_centred.json")
    save_json(raw.per_gene_table(), out / "per_gene_raw.json")
    if logs is not None:
        save_json(logs, out / "training_log.json")
    if manifest is not None:
        save_json(manifest, out / "run_manifest.json")
    if figure:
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
            str(out / figure_name),
        )
    return out


def print_summary(summary: dict) -> None:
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
