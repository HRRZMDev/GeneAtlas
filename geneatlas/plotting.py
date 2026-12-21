"""Publication-grade Cartopy maps and matplotlib charts for GeneAtlas."""

from __future__ import annotations

import base64
import io
import warnings
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from .ancestry import AncestryResults
from .references import CHR_LEN, PRETTY_NAME, REGION_COLORS, REGION_MAP

warnings.filterwarnings("ignore")

HALO = [pe.withStroke(linewidth=2.3, foreground="white", alpha=0.92)]
plt.rcParams["font.family"] = "DejaVu Sans"


def _fig_to_b64(fig, save_path: Path | None = None) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    raw = buf.getvalue()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(raw)
    return base64.b64encode(raw).decode("ascii")


def _blend_hex(hex_a: str, hex_b: str) -> str:
    ra, ga, ba = to_rgb(hex_a)
    rb, gb, bb = to_rgb(hex_b)
    r, g, b = (ra + rb) * 0.5, (ga + gb) * 0.5, (ba + bb) * 0.5
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def render_world_closeness_map(anc: AncestryResults, save_dir: Path | None = None) -> str:
    proj = ccrs.EqualEarth(central_longitude=20)
    fig = plt.figure(figsize=(12.2, 6.4), dpi=220, facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_global()

    ax.set_facecolor("#EAF2F8")
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2EFE9", edgecolor="none", zorder=1)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#D0CCC3", linewidth=0.4, zorder=2)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#8F9DA8", linewidth=0.55, zorder=3)
    ax.gridlines(draw_labels=False, linewidth=0.3, color="#B8C4CC", alpha=0.5, linestyle=":")

    cmap = LinearSegmentedColormap.from_list(
        "closeness",
        ["#3B528B", "#4A90A4", "#95C78F", "#F2C14E", "#E06D3B", "#B31B2C"],
    )

    ordered = sorted(anc.pop_results, key=lambda x: x["closeness_score"])
    lons = [r["lon"] for r in ordered]
    lats = [r["lat"] for r in ordered]
    scores = [r["closeness_score"] for r in ordered]

    sc = ax.scatter(
        lons,
        lats,
        c=scores,
        cmap=cmap,
        vmin=0,
        vmax=100,
        s=68,
        edgecolor="#222222",
        linewidth=0.65,
        alpha=0.94,
        transform=ccrs.PlateCarree(),
        zorder=6,
    )

    label_specs = [
        ("French", (-12, 50), "right"),
        ("Orcadian", (-14, 62), "right"),
        ("Russian", (40, 67), "center"),
        ("Palestinian", (25, 25), "right"),
        ("Pathan", (69, 41), "center"),
        ("Balochi", (56, 20), "right"),
        ("Uygur", (85, 48), "left"),
        ("Yakut", (132, 69), "center"),
        ("Han", (124, 30), "left"),
        ("Japanese", (146, 37), "left"),
        ("Cambodian", (112, 8), "left"),
        ("Mozabite", (-9, 31), "right"),
        ("Yoruba", (-5, 3), "right"),
        ("BantuKenya", (45, -4), "left"),
        ("San", (30, -28), "left"),
        ("Papuan", (145, -13), "center"),
        ("Maya", (-96, 11), "center"),
        ("Pima", (-118, 29), "right"),
        ("Karitiana", (-72, -14), "right"),
    ]
    by_name = {r["pop"]: r for r in anc.pop_results}
    for name, (tlon, tlat), ha in label_specs:
        r = by_name.get(name)
        if r is None:
            continue
        px, py = ax.projection.transform_point(r["lon"], r["lat"], ccrs.PlateCarree())
        tx, ty = ax.projection.transform_point(tlon, tlat, ccrs.PlateCarree())
        ax.annotate(
            f"{r['pretty']} ({r['closeness_score']:.0f})",
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=7.3,
            fontweight="bold" if r["closeness_score"] >= 95 else "medium",
            color="#1E1E1E",
            ha=ha,
            va="center",
            path_effects=HALO,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, shrinkA=1, shrinkB=3),
            zorder=8,
        )

    cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.042, pad=0.04, aspect=38)
    cbar.set_label(
        f"Relative genetic closeness across {anc.n_snps:,} autosomal SNPs (100 = closest HGDP group, 0 = most distant)",
        fontsize=8.6,
        color="#222222",
    )
    cbar.ax.tick_params(labelsize=8)

    ax.set_title(
        f"Global genetic closeness across 53 ethnic populations (HGDP reference, {anc.n_snps:,} SNPs)",
        fontsize=13,
        fontweight="bold",
        color="#222222",
        pad=12,
        loc="left",
    )

    top_pop = anc.pop_results[0]["pretty"]
    ax.text(
        0.5,
        -0.22,
        f"Cartography: Natural Earth 1:50m (Equal Earth projection). Closest single HGDP reference: {top_pop}. "
        "Note: admixed genomes can score highly on geographically intermediate populations — see Section 3 for the 2-way mixture oracle.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        color="#666666",
    )

    out = save_dir / "map_global_closeness.png" if save_dir else None
    return _fig_to_b64(fig, out)


def render_ranked_53_chart(anc: AncestryResults, save_dir: Path | None = None) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 8.2), dpi=220, facecolor="white", sharey=False)

    left_data = anc.pop_results[:27][::-1]
    right_data = anc.pop_results[27:][::-1]

    for ax, subset, start_rank, title_sub in [
        (ax1, left_data, 1, "Closest 27 populations (Ranks 1–27)"),
        (ax2, right_data, 28, "More distant 26 populations (Ranks 28–53)"),
    ]:
        y = np.arange(len(subset))
        scores = [r["closeness_score"] for r in subset]
        colors = [REGION_COLORS[r["region"]] for r in subset]
        labels = [
            f"{start_rank + len(subset) - 1 - i}. {r['pretty']}"
            for i, r in enumerate(subset)
        ]

        ax.barh(y, scores, height=0.68, color=colors, edgecolor="none", alpha=0.88, zorder=2)
        for yi, sc_val in zip(y, scores):
            ax.text(sc_val + 1.2, yi, f"{sc_val:.1f}", va="center", ha="left", fontsize=7.4, color="#333333")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.0, color="#222222")
        ax.set_xlim(0, 113)
        ax.set_xlabel("Relative genetic closeness score (0–100)", fontsize=8.5, color="#333333")
        ax.set_title(title_sub, fontsize=10.2, fontweight="bold", color="#222222", pad=8, loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, color="#CCCCCC", zorder=0)

    fig.suptitle(
        f"Genetic closeness to all 53 HGDP world ethnicities ({anc.n_snps:,} autosomal SNPs)",
        fontsize=13,
        fontweight="bold",
        color="#222222",
        y=0.99,
    )

    handles = [mpatches.Patch(facecolor=col, label=reg) for reg, col in REGION_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=8.3)

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    out = save_dir / "chart_53_ethnicities.png" if save_dir else None
    return _fig_to_b64(fig, out)


def render_chromosome_painting(anc: AncestryResults, save_dir: Path | None = None) -> str:
    p = anc.painting
    reg_a = p["region_a"]
    reg_b = p["region_b"]
    c_aa = REGION_COLORS.get(reg_a, "#5989B8")
    c_bb = REGION_COLORS.get(reg_b, "#7B5EA7")
    c_ab = _blend_hex(c_aa, c_bb)

    fig, ax = plt.subplots(figsize=(11.5, 7.6), dpi=220, facecolor="white")
    chroms = [str(i) for i in range(1, 23)] + ["X"]
    y_positions = np.arange(len(chroms))[::-1]
    bar_h = 0.62

    for idx, c in enumerate(chroms):
        y = y_positions[idx]
        clen = CHR_LEN[c] / 1e6
        ax.barh(y, clen, height=bar_h, color="#EAE7E0", edgecolor="#B5B0A6", linewidth=0.7, zorder=1)
        for p1, p2, st in p["tracts"].get(c, []):
            w = (p2 - p1) / 1e6
            if c == "X" and p["is_male_haploid_x"]:
                col = c_aa if st == 0 else c_bb
            else:
                col = c_aa if st == 0 else (c_ab if st == 1 else c_bb)
            ax.barh(y, w, left=p1 / 1e6, height=bar_h, color=col, edgecolor="none", zorder=2)
        ax.barh(y, clen, height=bar_h, facecolor="none", edgecolor="#777777", linewidth=0.65, zorder=3)

    ax.set_yticks(y_positions)
    x_label = "Chr X\n(maternal)" if p["is_male_haploid_x"] else "Chr X"
    labels = [f"Chr {c}" if c != "X" else x_label for c in chroms]
    ax.set_yticklabels(labels, fontsize=8.5, color="#222222")
    ax.set_xlabel("Position along chromosome (Mb, GRCh37)", fontsize=10, color="#222222")
    ax.set_xlim(0, 260)
    ax.set_ylim(-0.8, len(chroms) - 0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, color="#CCCCCC", zorder=0)

    ax.set_title(
        f"Chromosome painting: {reg_a} vs. {reg_b} local-ancestry tracts (HGDP HMM)",
        fontsize=12.2,
        fontweight="bold",
        color="#222222",
        pad=14,
        loc="left",
    )

    x_note_a = f"Chr X: {p['x_a_pct']:.1f}% {'maternal ' if p['is_male_haploid_x'] else ''}{reg_a}"
    x_note_b = f"Chr X: {p['x_b_pct']:.1f}% {'maternal ' if p['is_male_haploid_x'] else ''}{reg_b}"
    handles = [
        mpatches.Patch(facecolor=c_aa, label=f"Both copies {reg_a}-like ({p['aa_pct']:.1f}% of autosomes; {x_note_a})"),
        mpatches.Patch(facecolor=c_ab, label=f"One {reg_a}-like + one {reg_b}-like copy ({p['ab_pct']:.1f}% of autosomes)"),
        mpatches.Patch(facecolor=c_bb, label=f"Both copies {reg_b}-like ({p['bb_pct']:.1f}% of autosomes; {x_note_b})"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=1, frameon=False, fontsize=8.7)

    ax.text(
        0.0,
        -0.24,
        f"HGDP continental HMM (G={p['rate_g']:.0f}; {p['n_auto_aims']:,} thinned autosomal AIMs, {p['n_x_aims']:,} Chr X AIMs). "
        "Pale gray on Chr 13–15, 21–22 = ungenotyped acrocentric p-arms.",
        transform=ax.transAxes,
        fontsize=7.5,
        color="#666666",
    )

    out = save_dir / "chromosome_painting.png" if save_dir else None
    return _fig_to_b64(fig, out)


def render_heterozygosity_chart(anc: AncestryResults, save_dir: Path | None = None) -> str:
    keep_pops = {
        "YOU (observed)",
        "Yoruba",
        "BantuKenya",
        "Mandenka",
        "San",
        "Palestinian",
        "Mozabite",
        "Adygei",
        "Druze",
        "Bedouin",
        "Pathan",
        "Sindhi",
        "Balochi",
        "Brahui",
        "Burusho",
        "Hazara",
        "Uygur",
        "Kalash",
        "French",
        "Russian",
        "Italian",
        "Tuscan",
        "Orcadian",
        "Basque",
        "Sardinian",
        "Han",
        "Japanese",
        "Yakut",
        "Maya",
        "Papuan",
        "Karitiana",
    }
    colors_map = {"You": "#E1A33B", **REGION_COLORS}
    plot_entries = [e for e in anc.het_entries if e["pop"] in keep_pops][::-1]

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=220, facecolor="white")
    y = np.arange(len(plot_entries))
    vals = [e["het_pct"] for e in plot_entries]
    cols = [colors_map.get(e["region"], "#888888") for e in plot_entries]
    labels = [e["pretty"] for e in plot_entries]

    bars = ax.barh(y, vals, height=0.68, color=cols, edgecolor="none", alpha=0.9, zorder=2)
    for idx, (yi, val, e) in enumerate(zip(y, vals, plot_entries)):
        is_you = e["pop"] == "YOU (observed)"
        ax.text(
            val + 0.3,
            yi,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if is_you else "normal",
            color="#222222",
        )
        if is_you:
            bars[idx].set_edgecolor("#222222")
            bars[idx].set_linewidth(1.1)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, color="#222222")
    for tick_lbl in ax.get_yticklabels():
        if tick_lbl.get_text() == "YOU (observed)":
            tick_lbl.set_fontweight("bold")

    min_v = max(0.0, min(vals) - 4.0)
    max_v = max(vals) + 3.0
    ax.set_xlim(min_v, max_v)
    ax.set_xlabel(f"Genome-wide heterozygosity across {anc.n_snps:,} HGDP SNPs (%)", fontsize=9.5, color="#222222")
    ax.set_title(
        "Your genetic diversity (heterozygosity) vs. global HGDP populations",
        fontsize=12.5,
        fontweight="bold",
        color="#222222",
        pad=12,
        loc="left",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, color="#CCCCCC", zorder=0)

    handles = [mpatches.Patch(facecolor=c, label=r) for r, c in colors_map.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, frameon=False, fontsize=8.2)
    ax.text(
        0.0,
        -0.22,
        f"Expected heterozygosity (2pq) for each HGDP population vs. your observed heterozygosity across the same {anc.n_snps:,} non-palindromic autosomal SNPs. "
        "Note: consumer SNP arrays are ascertained mainly on Eurasian variants, so absolute levels reflect chip-SNP diversity.",
        transform=ax.transAxes,
        fontsize=7.2,
        color="#666666",
    )

    out = save_dir / "chart_heterozygosity.png" if save_dir else None
    return _fig_to_b64(fig, out)


def render_all_figures(anc: AncestryResults, save_dir: Path | None = None) -> Dict[str, str]:
    return {
        "map_global_closeness": render_world_closeness_map(anc, save_dir),
        "chart_53_ethnicities": render_ranked_53_chart(anc, save_dir),
        "chromosome_painting": render_chromosome_painting(anc, save_dir),
        "chart_heterozygosity": render_heterozygosity_chart(anc, save_dir),
    }
