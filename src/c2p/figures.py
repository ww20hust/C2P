"""Figure rendering. Every panel is generated from analysis output, never
hand-drawn, so the figures can be regenerated from a fresh run.
"""

from __future__ import annotations

import numpy as np


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    return plt


C_BLUE = "#2f6f9f"
C_RED = "#c0392b"
C_GREY = "#8a8a8a"
C_TEAL = "#1a7f7a"
C_ORANGE = "#d98429"


def figure_similarity(similarity: dict, retrieval: dict, out_path: str) -> None:
    """Figure 2c and 2g: cross-view correspondence and retrieval."""
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))

    ax = axes[0]
    labels = ["matched", "S-S", "T-T", "S-T"]
    vals = [
        similarity["matched_mean"],
        similarity["cross_means"]["structure_structure"],
        similarity["cross_means"]["transcriptome_transcriptome"],
        similarity["cross_means"]["structure_transcriptome"],
    ]
    colors = [C_TEAL, C_GREY, C_GREY, C_GREY]
    ax.bar(labels, vals, color=colors, width=0.65)
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(similarity["chance_baseline"], color=C_TEAL, ls="--", lw=0.8)
    ax.axhline(-similarity["chance_baseline"], color=C_TEAL, ls="--", lw=0.8)
    ax.set_ylabel("mean cosine similarity")
    ax.set_title("Cross-view correspondence (Fig. 2c)")

    ax = axes[1]
    for key, color, name in (
        ("structure_to_transcriptome", C_BLUE, "structure → RNA-seq"),
        ("transcriptome_to_structure", C_ORANGE, "RNA-seq → structure"),
    ):
        ks = sorted(int(k) for k in retrieval[key])
        ax.plot(ks, [retrieval[key][str(k)] for k in ks], marker="o", ms=2.5, color=color, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("top-k retrieved")
    ax.set_ylabel("recall")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=6)
    ax.set_title("Cross-view retrieval (Fig. 2g)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def figure_adr(adr_summary: dict, out_path: str) -> None:
    """Figure 5A-B summary across the three representations."""
    plt = _mpl()
    reps = adr_summary["representations"]
    names = [r["name"] for r in reps]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))

    ax = axes[0]
    ax.bar(names, [r["fraction_auroc_above"] for r in reps], color=[C_TEAL, C_GREY, C_ORANGE], width=0.6)
    ax.set_ylabel("fraction of evaluable HLTs\nwith AUROC > 0.6")
    ax.set_ylim(0, 1)
    ax.set_title("HLT coverage (Fig. 5a)")

    ax = axes[1]
    ranks = adr_summary["friedman"]["average_ranks"]
    ax.bar(list(ranks), list(ranks.values()), color=[C_TEAL, C_GREY, C_ORANGE], width=0.6)
    ax.invert_yaxis()
    ax.set_ylabel("average rank (lower = better)")
    ax.set_title("Friedman ranks (Fig. 5b)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def figure_organoid(organoid_summary: dict, out_path: str) -> None:
    """Figure 6a-d: per-gene organoid correlations for the aligned vs structure arms.

    ``organoid_summary`` needs ``corr_structure`` and ``corr_aligned`` (per-gene
    mean Pearson r), ``diff`` (aligned − structure), ``gene_names``, and
    optionally ``favours_aligned`` / ``favours_structure`` masks and
    ``noise_floor``.
    """
    plt = _mpl()
    corr_s = np.asarray(organoid_summary["corr_structure"], dtype=float)
    corr_a = np.asarray(organoid_summary["corr_aligned"], dtype=float)
    diff = np.asarray(organoid_summary.get("diff", corr_a - corr_s), dtype=float)
    genes = organoid_summary.get("gene_names") or [f"G{i}" for i in range(len(diff))]
    floor = organoid_summary.get("noise_floor")
    fav_a = np.asarray(organoid_summary.get("favours_aligned", np.zeros(len(diff), dtype=bool)), dtype=bool)
    fav_s = np.asarray(organoid_summary.get("favours_structure", np.zeros(len(diff), dtype=bool)), dtype=bool)

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.4))

    # a: parity scatter of per-gene correlations
    ax = axes[0, 0]
    lim = float(max(np.nanmax(corr_s), np.nanmax(corr_a))) * 1.05
    lo = float(min(0.0, np.nanmin(corr_s), np.nanmin(corr_a)))
    ax.scatter(corr_s[~(fav_a | fav_s)], corr_a[~(fav_a | fav_s)], s=5, alpha=0.35, color=C_GREY, linewidths=0)
    ax.scatter(corr_s[fav_a], corr_a[fav_a], s=7, alpha=0.8, color=C_RED, linewidths=0, label="aligned better")
    ax.scatter(corr_s[fav_s], corr_a[fav_s], s=7, alpha=0.8, color=C_BLUE, linewidths=0, label="structure better")
    ax.plot([lo, lim], [lo, lim], color="k", lw=0.6, ls="--")
    ax.set_xlabel("structure-only r")
    ax.set_ylabel("aligned token r")
    ax.set_title("a  per-gene correlation (patient-centred)", fontsize=8)
    ax.legend(fontsize=5.5, loc="upper left")

    # b: difference vs mean correlation, with the noise-floor band
    ax = axes[0, 1]
    mean_r = 0.5 * (corr_s + corr_a)
    ax.scatter(mean_r, diff, s=5, alpha=0.5, color=C_BLUE, linewidths=0)
    ax.axhline(0, color="k", lw=0.6)
    if floor is not None:
        ax.axhline(floor, color=C_RED, ls="--", lw=0.8)
        ax.axhline(-floor, color=C_RED, ls="--", lw=0.8)
        ax.text(0.01, floor, f" noise floor {floor:.4f}", color=C_RED, fontsize=5.5, va="bottom")
    ax.set_xlabel("mean r of the two arms")
    ax.set_ylabel("Δr (aligned − structure)")
    ax.set_title("b  Δr versus predictive correlation", fontsize=8)

    # c: distribution of gene-wise differences
    ax = axes[1, 0]
    ax.hist(diff[np.isfinite(diff)], bins=40, color=C_TEAL, alpha=0.85)
    ax.axvline(0, color="k", lw=0.6)
    ax.axvline(float(np.nanmedian(diff)), color=C_RED, lw=0.9,
               label=f"median {np.nanmedian(diff):+.4f}")
    ax.set_xlabel("Δr (aligned − structure)")
    ax.set_ylabel("genes")
    ax.set_title("c  distribution of gene-wise differences", fontsize=8)
    ax.legend(fontsize=6)

    # d: genes with the largest positive differences
    ax = axes[1, 1]
    order = np.argsort(-np.nan_to_num(diff, nan=-np.inf))[:14]
    labels = [genes[i] for i in order][::-1]
    vals = diff[order][::-1]
    colors = [C_RED if fav_a[i] else C_GREY for i in order][::-1]
    ax.barh(range(len(vals)), vals, color=colors, height=0.7)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels, fontsize=6)
    if floor is not None:
        ax.axvline(floor, color=C_RED, ls="--", lw=0.8)
    ax.set_xlabel("Δr")
    ax.set_title("d  top genes favouring the aligned token", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def figure_holdout(summary: dict, out_path: str, metric: str = "auroc") -> None:
    """Patient-only vs drug-informed parity per held-out drug (Fig. 10a style)."""
    plt = _mpl()
    units = summary["per_unit"]
    po = [u["patient_only"].get(metric, np.nan) for u in units]
    di = [u["drug_informed"].get(metric, np.nan) for u in units]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    lo, hi = np.nanmin(po + di), np.nanmax(po + di)
    pad = (hi - lo) * 0.08
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", color="k", lw=0.6)
    for x, y in zip(po, di):
        ax.scatter(x, y, s=22, color=C_RED if y > x else C_GREY, zorder=3)
    ax.set_xlabel(f"patient-only {metric}")
    ax.set_ylabel(f"drug-informed {metric}")
    ax.set_title(f"Held-out drugs (Fig. 10a; n={len(units)})", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def figure_km(curves: list[dict], out_path: str) -> None:
    """Kaplan-Meier plot for the ΔPFS strata (Fig. 9 style)."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for c in curves:
        ax.step(c["times"], c["survival"], where="post", label=c["label"], lw=1.2)
    ax.set_xlabel("days")
    ax.set_ylabel("progression-free survival")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def figure_four_view(four: dict, out_path: str) -> None:
    """Figure 2c, e: matched vs random cosine similarity and AUROC per comparison."""
    plt = _mpl()
    names = ["structure–protein", "structure–compound profile", "protein–gene profile"]
    keys = ["structure_protein", "structure_compound_profile", "protein_gene_profile"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))

    ax = axes[0]
    x = np.arange(len(keys))
    ax.bar(x - 0.18, [four[k]["matched_mean"] for k in keys], width=0.36, color=C_TEAL, label="matched")
    ax.bar(x + 0.18, [four[k]["random_mean"] for k in keys], width=0.36, color=C_GREY, label="random")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6, rotation=12)
    ax.set_ylabel("mean cosine similarity")
    ax.set_title("Matched vs random pairs (Fig. 2c)", fontsize=8)
    ax.legend(fontsize=6)

    ax = axes[1]
    ax.bar(x, [four[k]["auroc"] for k in keys], width=0.55, color=[C_TEAL, C_BLUE, C_ORANGE])
    ax.axhline(0.5, color="k", lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6, rotation=12)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("AUROC (matched vs random)")
    ax.set_title("Pair discrimination (Fig. 2d)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def figure_target_indication(ti_summary: dict, out_path: str) -> None:
    """Figure 4a-b: AUROC across held-out settings for the progression models."""
    plt = _mpl()
    settings = ["unseen_target", "unseen_indication", "unseen_pair"]
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    x = np.arange(len(settings))
    ti = {r["setting"]: r for r in ti_summary["target_indication"]}
    tg = {r["setting"]: r for r in ti_summary["target_indication_genetic"]}
    ax.bar(x - 0.25, [ti[s]["auroc"] for s in settings], width=0.25, color=C_BLUE, label="target–indication")
    ax.bar(x, [tg[s]["auroc"] for s in settings], width=0.25, color=C_TEAL, label="+ genetic-support input")
    ax.axhline(ti_summary["genetic_support_baseline"]["auroc"], color=C_GREY, ls="--", lw=0.8,
               label="genetic support alone")
    ax.set_xticks(x)
    ax.set_xticklabels(["unseen target", "unseen indication", "unseen pair"], fontsize=6, rotation=10)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AUROC (phase I → launch)")
    ax.set_title("Target–indication progression (Fig. 4b)", fontsize=8)
    ax.legend(fontsize=5.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
