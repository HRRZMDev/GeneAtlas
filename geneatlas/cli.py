"""Command-line interface for GeneAtlas."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .ancestry import analyze_ancestry
from .lineages import analyze_ydna
from .parser import parse_raw_dna
from .plotting import render_all_figures
from .references import ensure_references
from .report import build_html_report
from .traits import analyze_traits_and_sweeps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="geneatlas",
        description="GeneAtlas: 100% local, privacy-first cartographic DNA ancestry, chromosome painting, lineage & non-medical traits report generator.",
    )
    p.add_argument(
        "dna_file",
        help="Path to your raw DNA file (.txt, .csv, .gz, or .zip from AncestryDNA, 23andMe, MyHeritage, or FTDNA).",
    )
    p.add_argument(
        "--out",
        "-o",
        default="geneatlas_report.html",
        help="Output path for the self-contained HTML report (default: geneatlas_report.html).",
    )
    p.add_argument(
        "--title",
        default="GeneAtlas DNA Report",
        help="Custom title displayed at the top of the HTML report.",
    )
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Directory to store downloaded public academic reference datasets (default: ~/.geneatlas_cache).",
    )
    p.add_argument(
        "--save-figures",
        default=None,
        help="Optional directory to also save standalone high-DPI PNG maps and charts.",
    )
    p.add_argument(
        "--json-out",
        default=None,
        help="Optional path to export structured summary results as JSON.",
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"GeneAtlas {__version__}",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()

    print(f"[GeneAtlas v{__version__}] Starting 100% local DNA analysis...", file=sys.stderr)

    print("  1/6 Ensuring public academic reference cache...", file=sys.stderr)
    ref_paths = ensure_references(args.cache_dir)

    print(f"  2/6 Parsing raw DNA file: {args.dna_file}", file=sys.stderr)
    genome = parse_raw_dna(args.dna_file)
    print(
        f"      Detected {genome.source_format} | {genome.called_rows:,} called SNPs | Sex: {genome.genetic_sex}",
        file=sys.stderr,
    )

    print("  3/6 Computing HGDP 53-pop closeness, 2-way oracle, heterozygosity & chromosome painting HMM...", file=sys.stderr)
    anc = analyze_ancestry(genome, ref_paths["hgdp"])
    top = anc.pop_results[0]
    print(
        f"      Matched {anc.n_snps:,} autosomal SNPs | Top single pop: {top['pretty']} | Heterozygosity: {anc.user_het_pct:.2f}% (#{anc.user_het_rank}/54)",
        file=sys.stderr,
    )
    if anc.two_way_top:
        bp = anc.two_way_top[0]
        print(
            f"      Top 2-way mixture: {bp['w1_pct']:.0f}% {bp['pop1_pretty']} + {bp['w2_pct']:.0f}% {bp['pop2_pretty']}",
            file=sys.stderr,
        )

    print("  4/6 Analyzing Y-DNA phylogeny & non-medical traits / archaic tags / sweeps...", file=sys.stderr)
    ydna = analyze_ydna(genome, ref_paths)
    if ydna.applicable and ydna.terminal_label:
        print(f"      Y-DNA terminal call: {ydna.terminal_label}", file=sys.stderr)
    ts = analyze_traits_and_sweeps(genome)

    print("  5/6 Rendering Cartopy world map & publication charts...", file=sys.stderr)
    save_dir = Path(args.save_figures) if args.save_figures else None
    figures = render_all_figures(anc, save_dir=save_dir)

    print(f"  6/6 Building self-contained offline HTML report -> {args.out}", file=sys.stderr)
    html_text = build_html_report(genome, anc, ydna, ts, figures, title=args.title)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")

    if args.json_out:
        summary_payload = {
            "source_format": genome.source_format,
            "called_snps": genome.called_rows,
            "genetic_sex": genome.genetic_sex,
            "hgdp_snps": anc.n_snps,
            "top_populations": anc.pop_results[:10],
            "two_way_oracle": anc.two_way_top[:10],
            "heterozygosity_pct": anc.user_het_pct,
            "heterozygosity_rank": anc.user_het_rank,
            "painting": {k: v for k, v in anc.painting.items() if k != "tracts"},
            "ydna": {
                "applicable": ydna.applicable,
                "terminal_isogg": ydna.terminal_isogg,
                "terminal_label": ydna.terminal_label,
                "geographic_context": ydna.geographic_context,
            },
            "abo": ts.abo_summary,
        }
        Path(args.json_out).write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"[GeneAtlas] Done in {elapsed:.1f}s! Open {out_path.resolve()} in your browser.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
