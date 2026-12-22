"""Publication-grade offline Cartopy maps & Matplotlib figures for GeneAtlas.

Renders all maps and charts locally in memory (returning base64-encoded PNG strings
for single-file HTML embedding, plus optional PNG export directory).
"""

from __future__ import annotations

import base64
import dataclasses
import io
import os
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch

from .ancestry import AncestryResults
from .ancient import ANCIENT_COLORS, ANCIENT_LABELS, ANCIENT_STREAMS, AncientResults
from .chromosome_painting import CHR_LEN_BP, ChromosomePaintingResults
from .lineages import LineageResults
from .references import (
    CONTINENT_COLORS,
    CONTINENT_LABELS,
    PRETTY_NAME,
    REGION_COLORS,
    REGION_MAP,
    REGION_NATURAL_EARTH,
    TRUE_COORDS,
)

warnings.filterwarnings("ignore", category=UserWarning)

C_OCEAN = "#EAF2F8"
C_LAND = "#F3F0EA"
C_BORDER = "#C5C0B7"
C_COAST = "#8D9BA6"

HALO = [pe.withStroke(linewidth=2.6, foreground="white", alpha=0.92)]
HALO_THIN = [pe.withStroke(linewidth=2.0, foreground="white", alpha=0.90)]


@dataclasses.dataclass
class ReportFigures:
    """Base64-encoded PNG figures ready to embed directly into the offline HTML report."""

    map_global_closeness_b64: str
    map_regional_affinity_b64: str
    chart_53_ethnicities_b64: str
    chart_chromosome_painting_b64: str
    chart_heterozygosity_b64: str
    chart_ancient_sources_b64: str | None = None
    map_ancient_migrations_b64: str | None = None


def _configure_cartopy_cache(cache_dir: Path) -> None:
    """Use existing local Cartopy Natural Earth shapefiles if present; else cache inside `~/.geneatlas_cache/`."""
    default_ne = Path(cartopy.config.get("data_dir", "")) / "shapefiles" / "natural_earth"
    if not default_ne.exists():
        ne_cache = cache_dir / "cartopy_data"
        ne_cache.mkdir(parents=True, exist_ok=True)
        cartopy.config["data_dir"] = str(ne_cache)


def _fig_to_b64(fig: plt.Figure, save_path: Path | None = None, dpi: int = 210) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    raw = buf.getvalue()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(raw)
    return base64.b64encode(raw).decode("ascii")


def _blend_hex(hex1: str, hex2: str) -> str:
    if hex1 == hex2:
        return hex1
    pair = tuple(sorted((hex1, hex2)))
    # Exact classic lavender blend for EUR (#5989B8) + SAS (#5E3C8A)
    if pair == ("#5989B8", "#5E3C8A"):
        return "#9E82B5"
    r1, g1, b1 = mcolors.to_rgb(hex1)
    r2, g2, b2 = mcolors.to_rgb(hex2)
    # Lighten slightly so heterozygous tracts remain visually distinct from both homozygous colors
    rm = min(1.0, 0.5 * (r1 + r2) * 1.12 + 0.06)
    gm = min(1.0, 0.5 * (g1 + g2) * 1.12 + 0.06)
    bm = min(1.0, 0.5 * (b1 + b2) * 1.12 + 0.06)
    return mcolors.to_hex((rm, gm, bm))


def _proj_pt(ax: plt.Axes, lon: float, lat: float) -> tuple[float, float]:
    return ax.projection.transform_point(lon, lat, ccrs.PlateCarree())


# =============================================================================
# 1. Global Equal Earth 53-Ethnicity Closeness Map
# =============================================================================
def plot_global_closeness_map(ancestry: AncestryResults, save_path: Path | None = None) -> str:
    plt.rcParams["font.family"] = "DejaVu Sans"
    proj = ccrs.EqualEarth(central_longitude=20)
    fig = plt.figure(figsize=(12.2, 6.4), dpi=210, facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_global()

    ax.set_facecolor(C_OCEAN)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2EFE9", edgecolor="none", zorder=1)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#D0CCC3", linewidth=0.4, zorder=2)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#8F9DA8", linewidth=0.55, zorder=3)
    ax.gridlines(draw_labels=False, linewidth=0.3, color="#B8C4CC", alpha=0.5, linestyle=":")

    cmap = LinearSegmentedColormap.from_list(
        "closeness",
        ["#3B528B", "#4A90A4", "#95C78F", "#F2C14E", "#E06D3B", "#B31B2C"],
    )

    ordered = sorted(ancestry.closeness_53, key=lambda r: r.closeness_score)
    lons = [r.lon for r in ordered]
    lats = [r.lat for r in ordered]
    scores = [r.closeness_score for r in ordered]

    sc = ax.scatter(
        lons, lats, c=scores, cmap=cmap, vmin=0, vmax=100,
        s=68, edgecolor="#222222", linewidth=0.65, alpha=0.94,
        transform=ccrs.PlateCarree(), zorder=6,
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
    by_name = {r.pop: r for r in ancestry.closeness_53}
    for name, (tlon, tlat), ha in label_specs:
        r = by_name.get(name)
        if r is None:
            continue
        px, py = _proj_pt(ax, r.lon, r.lat)
        tx, ty = _proj_pt(ax, tlon, tlat)
        ax.annotate(
            f"{r.pretty_name} ({r.closeness_score:.0f})",
            xy=(px, py), xytext=(tx, ty),
            fontsize=7.3,
            fontweight="bold" if r.closeness_score >= 92 else "medium",
            color="#1E1E1E", ha=ha, va="center",
            path_effects=HALO,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, shrinkA=1, shrinkB=3),
            zorder=8,
        )

    cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.042, pad=0.04, aspect=38)
    cbar.set_label(
        f"Relative genetic closeness across {ancestry.n_snps:,} autosomal SNPs (100 = closest HGDP group, 0 = most distant)",
        fontsize=8.6, color="#222222",
    )
    cbar.ax.tick_params(labelsize=8)

    ax.set_title(
        f"Global genetic closeness across {len(ancestry.closeness_53)} reference populations "
        f"({'HGDP + 1000 Genomes' if len(ancestry.closeness_53) > 53 else 'HGDP'}, {ancestry.n_snps:,} SNPs)",
        fontsize=13.0, fontweight="bold", color="#222222", pad=12, loc="left",
    )

    foot = (
        "Cartography: Natural Earth 1:50m (Equal Earth projection). "
        + (
            "Note: single-population closeness peaks across both parental clusters and intermediate regions due to the admixture midpoint effect."
            if ancestry.is_admixed_midpoint
            else "Scores reflect exact diploid allele-frequency log-likelihood scaled across all reference populations."
        )
    )
    ax.text(0.5, -0.22, foot, transform=ax.transAxes, ha="center", va="top", fontsize=7.3, color="#666666")
    return _fig_to_b64(fig, save_path)


# =============================================================================
# 2. Dynamic Regional Affinity Map (auto-highlighting user's top matching regions)
# =============================================================================
def plot_dynamic_regional_map(
    ancestry: AncestryResults,
    lineages: LineageResults,
    save_path: Path | None = None,
) -> str:
    plt.rcParams["font.family"] = "DejaVu Sans"
    adm0_path = shpreader.natural_earth(resolution="50m", category="cultural", name="admin_0_countries")
    adm1_path = shpreader.natural_earth(resolution="10m", category="cultural", name="admin_1_states_provinces")
    adm0 = list(shpreader.Reader(adm0_path).records())
    adm1 = list(shpreader.Reader(adm1_path).records())

    # Identify active ancestry poles (either from strong cross-regional 2-way fit or top regional MLE components >= 8%)
    best_pair = ancestry.top_2way_pairs[0]
    poles: list[dict[str, object]] = []

    if ancestry.is_admixed_midpoint or (best_pair.region1 != best_pair.region2 and best_pair.weight2_pct >= 12.0):
        active_regs = [(best_pair.region1, best_pair.weight1_pct), (best_pair.region2, best_pair.weight2_pct)]
        # Also include a 3rd region if regional MLE shows >= 12%
        for reg, pct in sorted(ancestry.region_proportions_pct.items(), key=lambda kv: -kv[1]):
            if reg not in {r for r, _ in active_regs} and pct >= 12.0 and len(active_regs) < 3 and ancestry.region_ci_95_pct.get(reg, (pct, pct))[0] >= 3.0:
                active_regs.append((reg, pct))
    else:
        active_regs = [
            (reg, pct)
            for reg, pct in sorted(ancestry.region_proportions_pct.items(), key=lambda kv: -kv[1])
            if pct >= 8.0 and ancestry.region_ci_95_pct.get(reg, (pct, pct))[0] >= 3.0
        ][:3]
        if not active_regs:
            top_reg = ancestry.closeness_53[0].region
            active_regs = [(top_reg, 100.0)]

    # Normalize displayed shares across active poles if using 2-way oracle
    for reg_name, share_pct in active_regs:
        reg_pops = [r for r in ancestry.closeness_53 if r.region == reg_name][:3]
        poles.append({"region": reg_name, "pct": share_pct, "top_pops": reg_pops})

    # Compute dynamic geographic bounding box framing all active regions
    anchor_lons: list[float] = []
    anchor_lats: list[float] = []
    for pole in poles:
        reg_name = str(pole["region"])
        info = REGION_NATURAL_EARTH.get(reg_name, {})
        alon, alat = info.get("anchor_lonlat", (20.0, 35.0))
        anchor_lons.append(float(alon))
        anchor_lats.append(float(alat))
        for rp in pole["top_pops"]:  # type: ignore[attr-defined]
            anchor_lons.append(float(rp.lon))
            anchor_lats.append(float(rp.lat))

    lon_min = max(-175.0, min(anchor_lons) - 22.0)
    lon_max = min(175.0, max(anchor_lons) + 23.0)
    lat_min = max(-56.0, min(anchor_lats) - 19.0)
    lat_max = min(74.0, max(anchor_lats) + 16.0)
    if (lon_max - lon_min) < 55.0:
        pad = 0.5 * (55.0 - (lon_max - lon_min))
        lon_min, lon_max = max(-175.0, lon_min - pad), min(175.0, lon_max + pad)
    if (lat_max - lat_min) < 36.0:
        pad = 0.5 * (36.0 - (lat_max - lat_min))
        lat_min, lat_max = max(-56.0, lat_min - pad), min(74.0, lat_max + pad)

    use_global = (lon_max - lon_min) > 230.0
    central_lon = 0.5 * (lon_min + lon_max) if not use_global else 15.0

    proj = ccrs.EqualEarth(central_longitude=central_lon)
    fig = plt.figure(figsize=(11.5, 6.3), dpi=210, facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    if use_global:
        ax.set_global()
    else:
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    ax.set_facecolor(C_OCEAN)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=C_LAND, edgecolor="none", zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor=C_OCEAN, edgecolor=C_COAST, linewidth=0.4, zorder=3)

    legend_handles: list[mpatches.Patch] = []

    for pole in poles:
        reg_name = str(pole["region"])
        top_pops = pole["top_pops"]  # type: ignore[assignment]
        ne_spec = REGION_NATURAL_EARTH.get(reg_name, {})
        c_strong = ne_spec.get("strong_color", REGION_COLORS.get(reg_name, "#5989B8"))
        c_broad = ne_spec.get("broad_color", "#B8C8D8")

        strong_adm0: set[str] = set()
        strong_adm1: set[tuple[str, str]] = set()
        for rp in top_pops:  # type: ignore[union-attr]
            pspec = ne_spec.get("strong_pops", {}).get(rp.pop, {})
            strong_adm0 |= set(pspec.get("adm0", set()))
            strong_adm1 |= set(pspec.get("adm1", set()))

        broad_adm0: set[str] = set(ne_spec.get("broad_adm0", set())) - strong_adm0
        broad_adm1: set[tuple[str, str]] = set(ne_spec.get("broad_adm1", set())) - strong_adm1

        for rec in adm0:
            cname = rec.attributes.get("ADMIN", "")
            if cname in strong_adm0:
                ax.add_geometries([rec.geometry], ccrs.PlateCarree(), facecolor=c_strong, edgecolor="white", linewidth=0.6, alpha=0.86, zorder=2)
            elif cname in broad_adm0:
                ax.add_geometries([rec.geometry], ccrs.PlateCarree(), facecolor=c_broad, edgecolor="white", linewidth=0.5, alpha=0.70, zorder=1.8)

        if strong_adm1 or broad_adm1:
            for rec in adm1:
                key = (rec.attributes.get("admin", ""), rec.attributes.get("name", ""))
                if key in strong_adm1:
                    ax.add_geometries([rec.geometry], ccrs.PlateCarree(), facecolor=c_strong, edgecolor="white", linewidth=0.45, alpha=0.88, zorder=2.2)
                elif key in broad_adm1:
                    ax.add_geometries([rec.geometry], ccrs.PlateCarree(), facecolor=c_broad, edgecolor="white", linewidth=0.45, alpha=0.80, zorder=1.9)

        top_names = ", ".join(rp.pretty_name for rp in top_pops[:3])  # type: ignore[index]
        legend_handles.append(
            mpatches.Patch(facecolor=c_strong, edgecolor="white", label=f"Strongest {reg_name} fits ({top_names})")
        )
        legend_handles.append(
            mpatches.Patch(facecolor=c_broad, edgecolor="white", label=f"Broader {reg_name} affinity")
        )

    legend_handles.append(mpatches.Patch(facecolor=C_LAND, edgecolor=C_BORDER, label="Lower affinity / not detected"))

    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor=C_BORDER, linewidth=0.55, zorder=4)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=C_COAST, linewidth=0.65, zorder=5)
    ax.gridlines(draw_labels=False, linewidth=0.35, color="#B8C4CC", alpha=0.55, linestyle=":")

    # Place clean editorial callout boxes for each active ancestry pole
    for idx, pole in enumerate(poles):
        reg_name = str(pole["region"])
        pct_val = float(pole["pct"])  # type: ignore[arg-type]
        top_pops = pole["top_pops"]  # type: ignore[assignment]
        ne_spec = REGION_NATURAL_EARTH.get(reg_name, {})
        c_strong = ne_spec.get("strong_color", REGION_COLORS.get(reg_name, "#5989B8"))
        alon, alat = ne_spec.get("anchor_lonlat", (top_pops[0].lon, top_pops[0].lat))  # type: ignore[index]

        # Offset callout card south/west or south/east cleanly inside extent
        dlon = -13.0 if idx == 0 else (-22.0 if alon > central_lon else 14.0)
        dlat = -16.5 if alat > (lat_min + 22.0) else 14.0
        tlon = float(np.clip(alon + dlon, lon_min + 3.0, lon_max - 18.0))
        tlat = float(np.clip(alat + dlat, lat_min + 4.0, lat_max - 6.0))

        top_names = ", ".join(rp.pretty_name for rp in top_pops[:3])  # type: ignore[index]
        ci_lo, ci_hi = ancestry.region_ci_95_pct.get(reg_name, (max(0.0, pct_val - 4.0), min(100.0, pct_val + 4.0)))
        lines = [
            f"{reg_name}-like: ≈{pct_val:.0f}%",
            f"Best reference fits: {top_names}",
        ]
        if idx == 0 and lineages.is_male and lineages.y_haplogroup_short:
            mt_part = f" · mtDNA {lineages.mt_haplogroup}" if lineages.mt_haplogroup and "Not" not in lineages.mt_haplogroup and "Unresolved" not in lineages.mt_haplogroup else ""
            lines.append(f"Y-DNA {lineages.y_haplogroup_short}{mt_part}")
        elif ci_hi > ci_lo:
            lines.append(f"Regional MLE 95% CI: {ci_lo:.0f}–{ci_hi:.0f}%")

        px, py = _proj_pt(ax, alon, alat)
        tx, ty = _proj_pt(ax, tlon, tlat)
        rad = -0.15 if idx == 0 else 0.18
        ax.annotate(
            "\n".join(lines),
            xy=(px, py), xytext=(tx, ty),
            fontsize=8.5, color="#1F2430", fontweight="medium",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=c_strong, linewidth=1.4, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=12, color=c_strong, lw=1.6, connectionstyle=f"arc3,rad={rad}"),
            zorder=10,
        )

    ax.set_title(
        "Where your present-day ancestry matches best",
        fontsize=13.3, fontweight="bold", color="#222222", pad=12, loc="left",
    )
    ax.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
        ncol=2, frameon=False, fontsize=8.3, handlelength=1.5, columnspacing=1.6,
    )
    ax.text(
        0.5, -0.18,
        "Cartography: Natural Earth 1:50m / 1:10m (Equal Earth projection). Highlighted polygons reflect genetic reference-panel affinity, not modern citizenship or borders.",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.3, color="#777777",
    )
    return _fig_to_b64(fig, save_path)


# =============================================================================
# 3. Ranked 53-Ethnicity Closeness Bar Chart
# =============================================================================
def plot_ranked_53_chart(ancestry: AncestryResults, save_path: Path | None = None) -> str:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 8.2), dpi=210, facecolor="white", sharey=False)

    n_all = len(ancestry.closeness_53)
    half = (n_all + 1) // 2
    left_data = ancestry.closeness_53[:half][::-1]
    right_data = ancestry.closeness_53[half:][::-1]
    if n_all > 53:
        fig.set_size_inches(11.8, 8.2 * half / 27)

    for ax, subset, title_sub in [
        (ax1, left_data, f"Closest {half} populations (Ranks 1–{half})"),
        (ax2, right_data, f"More distant {n_all - half} populations (Ranks {half + 1}–{n_all})"),
    ]:
        y = np.arange(len(subset))
        scores = [r.closeness_score for r in subset]
        colors = [REGION_COLORS[r.region] for r in subset]
        labels = [f"{r.rank}. {r.pretty_name}" for r in subset]

        ax.barh(y, scores, height=0.68, color=colors, edgecolor="none", alpha=0.89, zorder=2)
        for yi, sc_val in zip(y, scores):
            ax.text(sc_val + 1.2, yi, f"{sc_val:.1f}", va="center", ha="left", fontsize=7.4, color="#333333")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.0, color="#222222")
        ax.set_xlim(0, 114)
        ax.set_xlabel("Relative genetic closeness score (0–100)", fontsize=8.5, color="#333333")
        ax.set_title(title_sub, fontsize=10.2, fontweight="bold", color="#222222", pad=8, loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, color="#CCCCCC", zorder=0)

    fig.suptitle(
        f"Your genetic closeness to all {len(ancestry.closeness_53)} reference populations ({ancestry.n_snps:,} autosomal SNPs)",
        fontsize=13.0, fontweight="bold", color="#222222", y=0.99,
    )
    handles = [mpatches.Patch(facecolor=col, label=reg) for reg, col in REGION_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=8.3)
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    return _fig_to_b64(fig, save_path)


# =============================================================================
# 4. Dynamic 5-Way Continental Chromosome Painting Karyogram (Chr 1–22 + X)
# =============================================================================
def plot_chromosome_painting(painting: ChromosomePaintingResults, save_path: Path | None = None) -> str:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(11.5, 7.7), dpi=210, facecolor="white")
    chroms = [str(i) for i in range(1, 23)] + ["X"]
    y_positions = np.arange(len(chroms))[::-1]
    bar_h = 0.62

    def color_for_tract(c1: str, c2: str | None) -> str:
        if c2 is None or c1 == c2:
            return CONTINENT_COLORS[c1]
        return _blend_hex(CONTINENT_COLORS[c1], CONTINENT_COLORS[c2])

    for idx, c in enumerate(chroms):
        y = y_positions[idx]
        clen_mb = CHR_LEN_BP[c] / 1e6
        ax.barh(y, clen_mb, height=bar_h, color="#EAE7E0", edgecolor="#B5B0A6", linewidth=0.7, zorder=1)
        for tr in painting.tracts_by_chr.get(c, []):
            w_mb = max((tr.end_bp - tr.start_bp) / 1e6, 0.0)
            ax.barh(
                y, w_mb, left=tr.start_bp / 1e6, height=bar_h,
                color=color_for_tract(tr.c1, tr.c2), edgecolor="none", zorder=2,
            )
        ax.barh(y, clen_mb, height=bar_h, facecolor="none", edgecolor="#777777", linewidth=0.65, zorder=3)

    ax.set_yticks(y_positions)
    x_lbl = "Chr X\n(maternal)" if painting.x_is_haploid else "Chr X"
    ax.set_yticklabels([f"Chr {c}" if c != "X" else x_lbl for c in chroms], fontsize=8.5, color="#222222")
    ax.set_xlabel("Position along chromosome (Mb, GRCh37)", fontsize=10.0, color="#222222")
    ax.set_xlim(0, 260)
    ax.set_ylim(-0.8, len(chroms) - 0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, color="#CCCCCC", zorder=0)

    active_names = " vs. ".join(CONTINENT_LABELS[c] for c in painting.active_continents[:3])
    ax.set_title(
        f"Chromosome painting: {active_names} ancestry tracts (HGDP 5-way HMM)",
        fontsize=12.2, fontweight="bold", color="#222222", pad=14, loc="left",
    )

    handles: list[mpatches.Patch] = []
    for st in painting.diploid_state_pcts[:6]:
        if st["pct"] < 0.2 and len(handles) >= 2:
            continue
        c1, c2 = st["c1"], st["c2"]
        col = color_for_tract(c1, c2)
        extra_x = ""
        if c1 == c2 and painting.x_continent_pcts.get(c1, 0.0) >= 0.5:
            tag_x = "maternal Chr X" if painting.x_is_haploid else "Chr X"
            extra_x = f"; {tag_x}: {painting.x_continent_pcts[c1]:.1f}%"
        handles.append(
            mpatches.Patch(facecolor=col, label=f"{st['label']} ({st['pct']:.1f}% of autosomes{extra_x})")
        )

    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
        ncol=1 if len(handles) <= 4 else 2, frameon=False, fontsize=8.7,
    )
    ax.text(
        0.0, -0.26,
        f"5-way HGDP continental local-ancestry HMM (G={painting.rate_generations:.0f} gen smoothing; "
        f"{painting.n_auto_aims:,} LD-thinned autosomal AIMs, {painting.n_x_aims:,} Chr X AIMs). "
        "Pale gray on Chr 13–15 & 21–22 = ungenotyped acrocentric short arms.",
        transform=ax.transAxes, fontsize=7.5, color="#666666",
    )
    return _fig_to_b64(fig, save_path)


# =============================================================================
# 5. Genome-Wide Heterozygosity Comparison Chart
# =============================================================================
def plot_heterozygosity_chart(ancestry: AncestryResults, save_path: Path | None = None) -> str:
    plt.rcParams["font.family"] = "DejaVu Sans"
    keep_pops = {
        "YOU (observed)", "Yoruba", "BantuKenya", "Mandenka", "San",
        "Palestinian", "Mozabite", "Adygei", "Druze", "Bedouin",
        "Pathan", "Sindhi", "Balochi", "Brahui", "Burusho", "Hazara", "Uygur", "Kalash",
        "French", "Russian", "Italian", "Tuscan", "Orcadian", "Basque", "Sardinian",
        "Han", "Japanese", "Yakut", "Maya", "Papuan", "Karitiana",
    }
    plot_entries = [e for e in ancestry.heterozygosity_all if e.pop in keep_pops][::-1]

    palette = {"You": "#E1A33B", **REGION_COLORS}
    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=210, facecolor="white")
    y = np.arange(len(plot_entries))
    vals = [e.het_pct for e in plot_entries]
    cols = [palette[e.region] for e in plot_entries]
    labels = [e.pretty_name for e in plot_entries]

    bars = ax.barh(y, vals, height=0.68, color=cols, edgecolor="none", alpha=0.90, zorder=2)
    for idx, (yi, val, entry) in enumerate(zip(y, vals, plot_entries)):
        fw = "bold" if entry.is_user else "normal"
        ax.text(val + 0.25, yi, f"{val:.2f}%", va="center", ha="left", fontsize=7.8, fontweight=fw, color="#222222")
        if entry.is_user:
            bars[idx].set_edgecolor("#222222")
            bars[idx].set_linewidth(1.15)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, color="#222222")
    for tick_lbl in ax.get_yticklabels():
        if tick_lbl.get_text() == "YOU (observed)":
            tick_lbl.set_fontweight("bold")

    min_x = max(0.0, min(vals) - 4.0)
    max_x = max(vals) + 2.8
    ax.set_xlim(min_x, max_x)
    ax.set_xlabel(f"Genome-wide heterozygosity across {ancestry.n_snps:,} HGDP SNPs (%)", fontsize=9.5, color="#222222")
    ax.set_title(
        "Your genetic diversity (heterozygosity) vs. global HGDP populations",
        fontsize=12.5, fontweight="bold", color="#222222", pad=12, loc="left",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, color="#CCCCCC", zorder=0)

    handles = [mpatches.Patch(facecolor=c, label=r) for r, c in palette.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, frameon=False, fontsize=8.2)
    ax.text(
        0.0, -0.22,
        f"Expected heterozygosity (2pq) of each HGDP population vs. your observed heterozygosity across the same "
        f"{ancestry.n_snps:,} non-palindromic autosomal SNPs. Note: commercial SNP arrays are ascertained predominantly on Eurasian variation.",
        transform=ax.transAxes, fontsize=7.2, color="#666666",
    )
    return _fig_to_b64(fig, save_path)


# =============================================================================
# 6. Ancient Sources Stacked Bar Chart (when ancient data is available)
# =============================================================================
def plot_ancient_sources_chart(ancient: AncientResults, save_path: Path | None = None) -> str:
    plt.rcParams["font.family"] = "DejaVu Sans"
    rows: list[tuple[str, dict[str, float]]] = [("You", ancient.proportions_pct)] + list(ancient.comparison_profiles)
    rows_rev = rows[::-1]

    fig, ax = plt.subplots(figsize=(10.6, 5.9), dpi=210, facecolor="white")
    y = np.arange(len(rows_rev))
    lefts = np.zeros(len(rows_rev), dtype=np.float64)

    for stream in ANCIENT_STREAMS:
        widths = np.array([r[1].get(stream, 0.0) for r in rows_rev], dtype=np.float64)
        # Normalize row totals slightly if rounding made sum != 100
        ax.barh(
            y, widths, left=lefts, height=0.72,
            color=ANCIENT_COLORS[stream], edgecolor="white", linewidth=0.6,
            label=ANCIENT_LABELS[stream], zorder=2,
        )
        for yi, (lf, wd) in enumerate(zip(lefts, widths)):
            if wd >= 8.5:
                ax.text(
                    lf + 0.5 * wd, yi, f"{wd:.0f}",
                    ha="center", va="center", color="white", fontsize=8.8, fontweight="medium", zorder=3,
                )
        lefts += widths

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows_rev], fontsize=9.2, color="#222222")
    for tick_lbl in ax.get_yticklabels():
        if tick_lbl.get_text() == "You":
            tick_lbl.set_fontweight("bold")

    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of ancestry (%)", fontsize=10.2, color="#222222")
    ax.set_title(
        "Your ancient ancestry streams compared with reference populations",
        fontsize=12.6, fontweight="bold", color="#222222", pad=12, loc="left",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize=8.5)
    return _fig_to_b64(fig, save_path)


# =============================================================================
# 7. Deep History: Ancient Ancestry Streams & Holocene Migrations Cartopy Map
# =============================================================================
# Each route group is drawn when any of its streams is a meaningful part of the user's ancestry,
# so the map adapts to people of any background instead of always showing the same regions.
# Coordinates are (lon, lat); dates are approximate and summarise published ancient-DNA and
# archaeological syntheses.
MIGRATION_GROUPS: list[dict] = [
    {
        "streams": ("WHG",),
        "blobs": [(3.0, 48.0, 17.0, 10.5, 10, "WHG", 0.27)],
        "labels": [(1.0, 45.8, "Western\nHunter-Gatherers\n(≈{WHG}%)", "WHG")],
        "arrows": [], "sites": [],
    },
    {
        "streams": ("Anatolia_N",),
        "blobs": [(33.0, 39.0, 12.0, 5.5, -5, "Anatolia_N", 0.30)],
        "labels": [(33.0, 38.8, "Anatolian Farmers\n~6500 BC (≈{Anatolia_N}%)", "Anatolia_N")],
        "arrows": [(29.0, 40.0, 11.5, 47.0, "Anatolia_N", -0.18, 2.5), (27.5, 38.0, 1.5, 41.5, "Anatolia_N", -0.26, 2.2)],
        "sites": [],
    },
    {
        "streams": ("Steppe_EMBA",),
        "blobs": [(44.0, 49.5, 18.0, 7.5, 5, "Steppe_EMBA", 0.30)],
        "labels": [(44.0, 49.5, "Pontic–Caspian Steppe\nYamnaya ~3000 BC (≈{Steppe_EMBA}%)", "Steppe_EMBA")],
        "arrows": [(36.0, 49.5, 12.5, 51.5, "Steppe_EMBA", -0.18, 2.8), (10.5, 51.8, -1.8, 53.0, "Steppe_EMBA", -0.16, 2.6),
                   (51.5, 51.0, 61.5, 53.0, "Steppe_EMBA", -0.15, 2.6)],
        "sites": [(-1.8, 53.0, "Beaker Britain\n~2450 BC{beaker}", (-7.5, 57.5), "Steppe_EMBA"),
                  (11.5, 51.5, "Corded Ware\n~2500 BC", (13.0, 56.8), "Steppe_EMBA"),
                  (60.2, 52.5, "Sintashta\n~2000 BC", (66.5, 55.5), "Steppe_EMBA")],
    },
    {
        "streams": ("Iran_N", "AASI_proxy"),
        "blobs": [(51.0, 33.0, 11.5, 7.5, -20, "Iran_N", 0.27), (78.0, 19.5, 11.0, 13.0, 10, "AASI_proxy", 0.27)],
        "labels": [(50.5, 33.2, "Iranian Farmers\n~8000 BC (≈{Iran_N}%)", "Iran_N"),
                   (79.0, 17.8, "Ancient South Indian\nhunter-gatherers (≈{AASI_proxy}%)", "AASI_proxy")],
        "arrows": [(55.5, 32.0, 67.5, 29.0, "Iran_N", 0.14, 2.4), (75.5, 22.5, 70.5, 28.0, "AASI_proxy", -0.15, 2.3),
                   (62.5, 52.0, 71.8, 35.3, "Steppe_EMBA", -0.18, 2.6)],
        "sites": [(72.36, 34.77, "Swat Valley\n~1800–1000 BC", (79.5, 37.5), "Steppe_EMBA"),
                  (68.5, 28.2, "Indus Periphery\n~3300–2000 BC", (56.5, 22.5), "Iran_N")],
    },
    {
        "streams": ("East_Asian",),
        "blobs": [(112.0, 35.0, 16.0, 9.0, 8, "East_Asian", 0.27)],
        "labels": [(112.0, 35.0, "Yellow River farmers\n~7000 BC (≈{East_Asian}%)", "East_Asian")],
        "arrows": [(113.0, 30.0, 105.5, 16.5, "East_Asian", 0.18, 2.4), (119.0, 36.0, 131.0, 33.5, "East_Asian", -0.2, 2.2),
                   (121.0, 23.5, 122.0, 13.0, "East_Asian", -0.2, 2.2), (122.5, 12.0, 112.0, -2.0, "East_Asian", 0.2, 2.0)],
        "sites": [(105.5, 16.5, "Rice farmers into\nSE Asia ~2500 BC", (98.0, 9.0), "East_Asian"),
                  (131.0, 33.5, "Yayoi Japan\n~1000 BC", (136.5, 39.5), "East_Asian"),
                  (121.0, 23.5, "Austronesian expansion\nfrom Taiwan ~3000 BC", (131.0, 21.0), "East_Asian")],
    },
    {
        "streams": ("Sub_Saharan_African",),
        "blobs": [(10.0, 7.0, 14.0, 9.0, 0, "Sub_Saharan_African", 0.27)],
        "labels": [(8.5, 7.5, "West–Central Africa\n(≈{Sub_Saharan_African}%)", "Sub_Saharan_African")],
        "arrows": [(13.0, 4.5, 33.0, -2.0, "Sub_Saharan_African", -0.2, 2.4), (14.0, 2.0, 25.0, -24.0, "Sub_Saharan_African", 0.2, 2.4)],
        "sites": [(33.0, -2.0, "Bantu expansion\nto East Africa ~1000 BC", (44.0, 3.0), "Sub_Saharan_African"),
                  (25.0, -24.0, "Bantu expansion to\nsouthern Africa ~AD 300", (38.0, -28.0), "Sub_Saharan_African")],
    },
]
LABEL_COLORS = {
    "WHG": "#2C5680", "Anatolia_N": "#3D6B2F", "Steppe_EMBA": "#8F5F0D", "Iran_N": "#7D2826",
    "AASI_proxy": "#4B3270", "East_Asian": "#4A4E52", "Sub_Saharan_African": "#222222",
}


def _active_migration_groups(p: dict[str, float], threshold: float = 8.0) -> list[dict]:
    """Groups whose streams reach `threshold` percent, always including the user's largest stream."""
    top = max(p, key=lambda k: p.get(k, 0.0)) if p else None
    return [g for g in MIGRATION_GROUPS if any(p.get(s, 0.0) >= threshold or s == top for s in g["streams"])]


def plot_ancient_migrations_map(
    ancient: AncientResults,
    lineages: LineageResults,
    save_path: Path | None = None,
) -> str:
    plt.rcParams["font.family"] = "DejaVu Sans"
    p = ancient.proportions_pct
    groups = _active_migration_groups(p)

    lons: list[float] = []
    lats: list[float] = []
    for g in groups:
        for bl in g["blobs"]:
            lons += [bl[0] - bl[2] / 2, bl[0] + bl[2] / 2]
            lats += [bl[1] - bl[3] / 2, bl[1] + bl[3] / 2]
        for ar in g["arrows"]:
            lons += [ar[0], ar[2]]
            lats += [ar[1], ar[3]]
        for st in g["sites"]:
            lons += [st[0], st[3][0]]
            lats += [st[1], st[3][1]]
    lon_min, lon_max = max(-180.0, min(lons) - 9), min(180.0, max(lons) + 9)
    lat_min, lat_max = max(-58.0, min(lats) - 7), min(75.0, max(lats) + 7)
    if lon_max - lon_min < 60:
        mid = 0.5 * (lon_min + lon_max)
        lon_min, lon_max = mid - 30, mid + 30
    if lat_max - lat_min < 35:
        mid = 0.5 * (lat_min + lat_max)
        lat_min, lat_max = mid - 17.5, mid + 17.5

    proj = ccrs.EqualEarth(central_longitude=0.5 * (lon_min + lon_max))
    aspect = (lon_max - lon_min) / max(lat_max - lat_min, 1.0)
    fig_w = float(np.clip(5.2 * aspect * 0.85 + 1.4, 7.4, 11.8))
    fig = plt.figure(figsize=(fig_w, 6.6), dpi=210, facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    ax.set_facecolor(C_OCEAN)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=C_LAND, edgecolor="none", zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor=C_OCEAN, edgecolor=C_COAST, linewidth=0.4, zorder=2.5)
    ax.add_feature(cfeature.RIVERS.with_scale("50m"), edgecolor="#A9C4D8", linewidth=0.55, alpha=0.75, zorder=2.8)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#D6D2C9", linewidth=0.45, zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=C_COAST, linewidth=0.65, zorder=4)
    ax.gridlines(draw_labels=False, linewidth=0.35, color="#B8C4CC", alpha=0.5, linestyle=":")

    def draw_blob(lon: float, lat: float, w_deg: float, h_deg: float, ang: float, color: str, alpha: float = 0.27) -> None:
        t = np.linspace(0, 2 * np.pi, 120)
        a, b = 0.5 * w_deg, 0.5 * h_deg
        th = np.deg2rad(ang)
        bl_lons = lon + a * np.cos(t) * np.cos(th) - b * np.sin(t) * np.sin(th)
        bl_lats = lat + a * np.cos(t) * np.sin(th) + b * np.sin(t) * np.cos(th)
        ax.fill(bl_lons, bl_lats, transform=ccrs.PlateCarree(), facecolor=color, alpha=alpha, edgecolor=color, linewidth=1.4, linestyle="--", zorder=5)

    def draw_arrow(lon1: float, lat1: float, lon2: float, lat2: float, color: str, rad: float = -0.18, lw: float = 2.6) -> None:
        arr = FancyArrowPatch(
            _proj_pt(ax, lon1, lat1), _proj_pt(ax, lon2, lat2), connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=8,head_width=5",
            color=color, linewidth=lw, alpha=0.92, zorder=8,
            path_effects=[pe.withStroke(linewidth=lw + 2.2, foreground="white", alpha=0.85)],
        )
        ax.add_patch(arr)

    beaker_note = f"\n({lineages.y_haplogroup_short})" if (lineages.is_male and lineages.y_haplogroup_short.startswith("R1b")) else ""
    fmt = {k: f"{v:.0f}" for k, v in p.items()}
    fmt["beaker"] = beaker_note
    for g in groups:
        for lon, lat, w, h, ang, stream, alpha in g["blobs"]:
            draw_blob(lon, lat, w, h, ang, ANCIENT_COLORS[stream], alpha)
        for lon1, lat1, lon2, lat2, stream, rad, lw in g["arrows"]:
            draw_arrow(lon1, lat1, lon2, lat2, ANCIENT_COLORS[stream], rad=rad, lw=lw)
        for lon, lat, label, (tlon, tlat), stream in g["sites"]:
            px, py = _proj_pt(ax, lon, lat)
            ax.scatter([px], [py], s=48, facecolor=ANCIENT_COLORS[stream], edgecolor="#222222", linewidth=1.0, zorder=11)
            ax.annotate(
                label.format(**fmt), xy=(px, py), xytext=_proj_pt(ax, tlon, tlat),
                fontsize=7.5, color="#222222", fontweight="medium", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", lw=0.7, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.8), zorder=10,
            )
        for lon, lat, txt, stream in g["labels"]:
            ax.text(
                lon, lat, txt.format(**fmt), transform=ccrs.PlateCarree(),
                fontsize=8.2, fontweight="bold", color=LABEL_COLORS[stream],
                ha="center", va="center", path_effects=HALO, zorder=9,
            )

    ax.set_title(
        "Deep history: ancient ancestry streams & Holocene migrations",
        fontsize=13.4, fontweight="bold", color="#222222", pad=12, loc="left",
    )
    handles = [
        mpatches.Patch(facecolor=ANCIENT_COLORS[s], alpha=0.88, label=f"{ANCIENT_LABELS[s]} (≈{p.get(s, 0.0):.1f}%)")
        for s in ANCIENT_STREAMS
        if p.get(s, 0.0) >= 1.5
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
        ncol=3 if len(handles) >= 5 else 2, frameon=False, fontsize=8.3, handlelength=1.5, columnspacing=1.5,
    )
    ax.text(
        0.5, -0.18,
        "Natural Earth 1:50m, Equal Earth projection. Routes shown only for streams of ≥8% (and your largest stream);\n"
        "dates approximate published ancient-DNA and archaeological syntheses. The 7-stream model has no Indigenous American or Oceanian source.",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.0, color="#777777",
    )
    return _fig_to_b64(fig, save_path)


def render_all_figures(
    ancestry: AncestryResults,
    painting: ChromosomePaintingResults,
    lineages: LineageResults,
    ancient: AncientResults,
    cache_dir: Path,
    export_dir: str | os.PathLike[str] | None = None,
) -> ReportFigures:
    """Render all maps and charts locally, returning base64 PNG strings."""
    _configure_cartopy_cache(cache_dir)
    exp = Path(export_dir).expanduser().resolve() if export_dir else None

    def sp(name: str) -> Path | None:
        return (exp / name) if exp is not None else None

    figs = ReportFigures(
        map_global_closeness_b64=plot_global_closeness_map(ancestry, sp("map_global_closeness.png")),
        map_regional_affinity_b64=plot_dynamic_regional_map(ancestry, lineages, sp("map_regional_affinity.png")),
        chart_53_ethnicities_b64=plot_ranked_53_chart(ancestry, sp("chart_53_ethnicities.png")),
        chart_chromosome_painting_b64=plot_chromosome_painting(painting, sp("chromosome_painting.png")),
        chart_heterozygosity_b64=plot_heterozygosity_chart(ancestry, sp("chart_heterozygosity.png")),
    )

    if ancient.available:
        figs.chart_ancient_sources_b64 = plot_ancient_sources_chart(ancient, sp("ancient_sources.png"))
        figs.map_ancient_migrations_b64 = plot_ancient_migrations_map(ancient, lineages, sp("map_ancient_migrations.png"))

    return figs
