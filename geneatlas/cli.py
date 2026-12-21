"""Command-line interface for GeneAtlas (`geneatlas <raw_file> --out report.html`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__
from .ancestry import analyze_ancestry
from .ancient import estimate_ancient_ancestry
from .chromosome_painting import paint_chromosomes
from .lineages import analyze_lineages
from .parser import parse_raw_dna
from .plots import render_all_figures
from .references import ensure_references
from .report import build_html_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="geneatlas",
        description=(
            "GeneAtlas — 100% local, open-source cartographic DNA ancestry, chromosome painting, "
            "Y-DNA lineage & non-medical traits report generator (zero cloud uploads)."
        ),
    )
    parser.add_argument(
        "raw_file",
        help="Path to your raw DNA file (.txt, .csv, .gz, or .zip from AncestryDNA, 23andMe, MyHeritage, or FTDNA).",
    )
    parser.add_argument(
        "-o",
        "--out",
        default="geneatlas_report.html",
        help="Output path for the self-contained offline HTML report (default: geneatlas_report.html).",
    )
    parser.add_argument(
        "--with-ancient",
        action="store_true",
        help="Enable 7-stream ancient-DNA analysis using the compact (~15 MB) pre-computed AADR summary table.",
    )
    parser.add_argument(
        "--ancient-ref",
        default=None,
        metavar="PATH",
        help="Path to a local compact ancient allele-frequency .tsv.gz file (implies --with-ancient).",
    )
    parser.add_argument(
        "--download-aadr",
        action="store_true",
        help=(
            "Download the public Allen Ancient DNA Resource (AADR) from Harvard Dataverse locally "
            "and build the compact 7-stream ancient reference table on your machine."
        ),
    )
    parser.add_argument(
        "--aadr-prefix",
        default=None,
        metavar="PREFIX",
        help=(
            "Build the ancient table and the 1000 Genomes reference supplement from AADR files you have "
            "already downloaded (PREFIX.ind/.snp/.geno, e.g. ~/Downloads/v66.p1_1240K.aadr.patch.PUB)."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        metavar="DIR",
        help="Directory for cached public academic reference datasets (default: ~/.geneatlas_cache/).",
    )
    parser.add_argument(
        "--export-figures",
        default=None,
        metavar="DIR",
        help="Optional directory to also save standalone high-DPI PNG copies of all generated maps and charts.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress messages except errors.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"geneatlas {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, flush=True)

    log(f"GeneAtlas v{__version__} — 100% Local DNA Analysis (Zero Cloud Uploads)")
    log("-" * 72)

    # 1. Parse raw DNA file
    log(f"[1/7] Parsing raw genotype file: {Path(args.raw_file).name} ...")
    dna = parse_raw_dna(args.raw_file)
    log(
        f"      Format: {dna.vendor_format} ({dna.array_version}) | "
        f"Called SNPs: {dna.called_snps:,} ({dna.call_rate_pct:.2f}%) | Genetic sex: {dna.genetic_sex}"
    )

    # 2. Ensure local reference cache
    log("[2/7] Checking local public reference cache (~/.geneatlas_cache/) ...")
    if args.aadr_prefix:
        from .references import get_default_cache_dir
        from .supplement import build_from_aadr_prefix

        log("      Building AADR ancient table + 1000 Genomes supplement from local files (one-off) ...")
        build_from_aadr_prefix(args.aadr_prefix, get_default_cache_dir(args.cache_dir), quiet=args.quiet)
    refs = ensure_references(cache_dir=args.cache_dir, quiet=args.quiet)

    # 3. Global 53-population closeness, 1,378-pair mixture oracle & heterozygosity
    panel = "HGDP + 1000 Genomes" if refs.kgp_supplement_path else "HGDP"
    log(f"[3/7] Computing population closeness ({panel}), 2-way mixture oracle & heterozygosity ...")
    matched, ancestry = analyze_ancestry(dna, refs)
    bp = ancestry.top_2way_pairs[0]
    log(
        f"      Matched {ancestry.n_snps:,} unambiguous SNPs | "
        f"Top 2-way fit: {bp.weight1_pct:.0f}% {bp.pretty1} + {bp.weight2_pct:.0f}% {bp.pretty2} | "
        f"Heterozygosity: {ancestry.user_het_pct:.2f}% (rank #{ancestry.user_het_rank}/{len(ancestry.closeness_53) + 1})"
    )

    # 4. Local-ancestry chromosome painting HMM (Chr 1-22 + Chr X)
    log("[4/7] Running 5-way continental local-ancestry HMM across Chr 1-22 + Chr X ...")
    painting = paint_chromosomes(dna, matched, ancestry)
    log(
        f"      Painted {painting.n_auto_aims:,} autosomal AIMs & {painting.n_x_aims:,} Chr X AIMs "
        f"(active pools: {', '.join(painting.active_continents)})"
    )

    # 5. Y-DNA & mtDNA parental lineages + traits/archaic/sweeps
    log("[5/7] Analyzing ISOGG Y-DNA phylogeny, non-medical traits, archaic SNPs & selection sweeps ...")
    lineages = analyze_lineages(dna, refs)
    from .traits import analyze_traits_and_archaic

    traits_bundle = analyze_traits_and_archaic(dna)
    if lineages.is_male:
        log(f"      Paternal Y-DNA: {lineages.y_haplogroup_short} ({lineages.y_haplogroup_isogg}) | mtDNA: {lineages.mt_haplogroup}")
    else:
        log(f"      Genetic sex XX (Y-DNA skipped) | mtDNA: {lineages.mt_haplogroup}")

    # 6. Optional ancient ancestry streams
    want_ancient = bool(args.with_ancient or args.ancient_ref or args.download_aadr or args.aadr_prefix)
    if want_ancient:
        log("[6/7] Estimating 7-stream ancient ancestry proportions ...")
    else:
        log("[6/7] Ancient-DNA module not enabled (pass --with-ancient or --download-aadr to include) ...")
    ancient = estimate_ancient_ancestry(
        dna,
        with_ancient=bool(args.with_ancient or args.aadr_prefix),
        ancient_ref=args.ancient_ref,
        download_aadr=args.download_aadr,
        cache_dir=args.cache_dir,
        quiet=args.quiet,
    )
    if ancient.available and refs.kgp_profiles_path is not None:
        from .supplement import KGP_CODES, load_profiles

        profs = load_profiles(refs.kgp_profiles_path)
        nearest = [r.pop for r in ancestry.closeness_53 if r.pop in KGP_CODES][:8]
        ancient.comparison_profiles = [(profs[c]["name"], profs[c]["profile_pct"]) for c in nearest if c in profs]
    if ancient.available:
        summary_anc = ", ".join(f"{k}={v:.0f}%" for k, v in ancient.proportions_pct.items() if v >= 4.0)
        log(f"      Ancient streams ({ancient.n_snps:,} SNPs): {summary_anc}")

    # 7. Render Cartopy maps, charts & offline HTML report
    log("[7/7] Rendering Cartopy + Natural Earth maps and building self-contained HTML report ...")
    figures = render_all_figures(
        ancestry=ancestry,
        painting=painting,
        lineages=lineages,
        ancient=ancient,
        cache_dir=refs.cache_dir,
        export_dir=args.export_figures,
    )
    report_path = build_html_report(
        dna=dna,
        ancestry=ancestry,
        painting=painting,
        lineages=lineages,
        traits_bundle=traits_bundle,
        ancient=ancient,
        figures=figures,
        out_path=args.out,
    )

    elapsed = time.perf_counter() - t0
    size_mb = report_path.stat().st_size / (1024 * 1024)
    log("-" * 72)
    log(f"Done in {elapsed:.1f}s! Self-contained offline report ({size_mb:.2f} MB) saved to:")
    log(f"  {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
