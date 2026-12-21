#!/usr/bin/env python3
"""Build the compact 7-stream ancient allele-frequency table (`aadr_ancient_7way.tsv.gz`).

Can either:
1. Automatically download the public Allen Ancient DNA Resource (AADR, Mallick et al. 2024)
   from Harvard Dataverse (`doi:10.7910/DVN/FFIDCW`) and build the summary table locally:
       python scripts/build_ancient_ref.py --download
2. Build directly from already-downloaded local EIGENSTRAT / PACKEDANCESTRYMAP files:
       python scripts/build_ancient_ref.py --ind v66.ind --snp v66.snp --geno v66.geno
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly from repo root without prior pip install
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from geneatlas.ancient import (  # noqa: E402
    ANCIENT_REF_FILENAME,
    build_ancient_ref_from_aadr_files,
    download_and_build_aadr_reference,
)
from geneatlas.references import get_default_cache_dir  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build GeneAtlas compact 7-stream ancient allele-frequency reference (.tsv.gz) from AADR."
    )
    ap.add_argument(
        "--download",
        action="store_true",
        help="Download AADR (.ind/.snp/.geno) automatically from Harvard Dataverse (doi:10.7910/DVN/FFIDCW).",
    )
    ap.add_argument(
        "--panel",
        choices=["compatibility_HO", "1240K"],
        default="compatibility_HO",
        help="Which AADR panel to download with --download (default: compatibility_HO ~1.9 GB; 1240K is ~7.1 GB).",
    )
    ap.add_argument("--ind", type=Path, default=None, help="Path to local AADR .ind file.")
    ap.add_argument("--snp", type=Path, default=None, help="Path to local AADR .snp file.")
    ap.add_argument("--geno", type=Path, default=None, help="Path to local AADR .geno file.")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Output .tsv.gz path (default: ~/.geneatlas_cache/{ANCIENT_REF_FILENAME}).",
    )
    ap.add_argument("--cache-dir", type=Path, default=None, help="Cache directory override.")
    args = ap.parse_args(argv)

    cdir = get_default_cache_dir(args.cache_dir)
    out_path = args.out.expanduser().resolve() if args.out else (cdir / ANCIENT_REF_FILENAME)

    if args.ind and args.snp and args.geno:
        build_ancient_ref_from_aadr_files(
            ind_path=args.ind.expanduser().resolve(),
            snp_path=args.snp.expanduser().resolve(),
            geno_path=args.geno.expanduser().resolve(),
            out_tsv_gz=out_path,
        )
        return 0

    if args.download or not (args.ind or args.snp or args.geno):
        download_and_build_aadr_reference(
            cache_dir=cdir,
            panel=args.panel,
            out_path=out_path,
        )
        return 0

    ap.error("Provide either --download or all three of --ind, --snp, and --geno.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
