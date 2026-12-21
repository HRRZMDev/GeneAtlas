"""Auto-detecting raw DNA microarray parser (AncestryDNA, 23andMe, MyHeritage, FTDNA).

Supports `.txt`, `.csv`, `.tsv`, `.gz`, and `.zip` archives 100% locally in memory,
auto-detects genetic sex (XY vs. XX), and scans autosomal Runs of Homozygosity (ROH).
"""

from __future__ import annotations

import dataclasses
import gzip
import io
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Iterator

AUTOSOME_SET = {str(i) for i in range(1, 23)}
NO_CALL_TOKENS = {"0", "00", "-", "--", "NC", "NOCALL", "NA", "N/A", "?", ""}


@dataclasses.dataclass
class ParsedDNA:
    """Normalized in-memory representation of a user's raw DNA microarray file."""

    source_name: str
    vendor_format: str
    array_version: str
    build: str
    total_rows: int
    called_snps: int
    missing_snps: int
    call_rate_pct: float
    genetic_sex: str  # "XY" or "XX"
    x_het_pct: float
    n_x_called: int
    n_y_called: int
    n_mt_called: int
    autosomal_snps: dict[str, tuple[str, str]]
    all_snps: dict[str, tuple[str, int, str, str]]
    y_by_pos: dict[int, tuple[str, str, str]]
    mt_by_pos: dict[int, tuple[str, str]]
    roh_summary: dict[str, Any]


def _iter_lines_from_path(path: Path) -> Iterator[str]:
    """Yield decoded text lines from a plain, `.gz`, or `.zip` raw DNA file."""
    suffix = path.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            candidates = [
                info
                for info in zf.infolist()
                if not info.is_dir()
                and "__MACOSX" not in info.filename
                and not Path(info.filename).name.startswith(".")
                and Path(info.filename).suffix.lower() in {".txt", ".csv", ".tsv", ".gz"}
            ]
            if not candidates:
                raise ValueError(f"No .txt/.csv/.tsv raw DNA file found inside archive {path.name}")
            best = max(candidates, key=lambda i: i.file_size)
            with zf.open(best, "r") as raw_stream:
                if best.filename.lower().endswith(".gz"):
                    with gzip.open(raw_stream, "rt", encoding="utf-8", errors="replace") as gz_stream:
                        yield from gz_stream
                else:
                    text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8-sig", errors="replace")
                    yield from text_stream
    elif suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig", errors="replace") as f:
            yield from f
    else:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            yield from f


def _normalize_chrom(raw_chrom: str) -> str:
    c = raw_chrom.strip().upper()
    if c.startswith("CHR"):
        c = c[3:]
    if c in AUTOSOME_SET:
        return c
    if c in {"23", "X"}:
        return "X"
    if c in {"24", "Y"}:
        return "Y"
    if c in {"25", "XY", "PAR"}:
        return "XY"
    if c in {"26", "MT", "M", "MTDNA"}:
        return "MT"
    return c


def _detect_vendor_from_comments(comments: list[str], delimiter: str, ncols: int) -> tuple[str, str, str]:
    blob = "\n".join(comments)
    low = blob.lower()

    build = "GRCh37 / build 37"
    if "build 38" in low or "grch38" in low or "hg38" in low:
        build = "GRCh38 / build 38"
    elif "37.1" in low:
        build = "GRCh37.1 (build 37)"

    array_ver = ""
    m_arr = re.search(r"array version:\s*([A-Za-z0-9._-]+)", blob, re.I)
    if m_arr:
        array_ver = f"array {m_arr.group(1)}"

    if "ancestrydna" in low or "ancestry.com" in low:
        return "AncestryDNA", array_ver or "AncestryDNA array", build
    if "23andme" in low:
        return "23andMe", array_ver or "23andMe array", build
    if "myheritage" in low:
        return "MyHeritage", array_ver or "MyHeritage array", build
    if "familytreedna" in low or "ftdna" in low:
        return "FamilyTreeDNA (FTDNA)", array_ver or "FTDNA Family Finder", build

    if delimiter == "\t" and ncols >= 5:
        return "AncestryDNA (5-col TSV)", array_ver or "Microarray", build
    if delimiter == "\t" and ncols == 4:
        return "23andMe (4-col TSV)", array_ver or "Microarray", build
    if delimiter == ",":
        return "MyHeritage / FTDNA (CSV)", array_ver or "Microarray", build
    return "Raw DNA Microarray", array_ver or "Microarray", build


def _compute_roh(chr_snps: dict[str, list[tuple[int, bool]]]) -> dict[str, Any]:
    """Scan autosomes for Runs of Homozygosity (ROH >= 1.5 Mb, >= 80 SNPs, <= 1 error het)."""
    roh_lengths_mb: list[float] = []
    for c in range(1, 23):
        rows = chr_snps.get(str(c), [])
        if len(rows) < 100:
            continue
        rows.sort(key=lambda x: x[0])
        seg_start_idx = 0
        het_positions_in_seg: list[int] = []
        for idx in range(len(rows)):
            pos_i, is_het = rows[idx]
            if idx > seg_start_idx and (pos_i - rows[idx - 1][0]) > 1_200_000:
                span_bp = rows[idx - 1][0] - rows[seg_start_idx][0]
                count = idx - seg_start_idx
                if span_bp >= 1_500_000 and count >= 80:
                    roh_lengths_mb.append(span_bp / 1e6)
                seg_start_idx = idx
                het_positions_in_seg = [idx] if is_het else []
                continue

            if is_het:
                het_positions_in_seg.append(idx)
                if len(het_positions_in_seg) > 1:
                    end_idx = idx - 1
                    span_bp = rows[end_idx][0] - rows[seg_start_idx][0]
                    count = end_idx - seg_start_idx + 1
                    if span_bp >= 1_500_000 and count >= 80:
                        roh_lengths_mb.append(span_bp / 1e6)
                    first_het = het_positions_in_seg.pop(0)
                    seg_start_idx = first_het + 1

        span_bp = rows[-1][0] - rows[seg_start_idx][0]
        count = len(rows) - seg_start_idx
        if span_bp >= 1_500_000 and count >= 80:
            roh_lengths_mb.append(span_bp / 1e6)

    total_mb = round(sum(roh_lengths_mb), 1)
    max_mb = round(max(roh_lengths_mb), 1) if roh_lengths_mb else 0.0
    n_seg = len(roh_lengths_mb)

    if total_mb < 50.0 and max_mb < 8.0:
        interp = "typical outbred background (no sign of recent parental relatedness)"
    elif total_mb < 120.0:
        interp = "modest homozygosity (consistent with regional endogamy or distant shared roots)"
    else:
        interp = "elevated long ROH tracts (consistent with close endogamy or related parents)"

    return {
        "n_segments": n_seg,
        "total_mb": total_mb,
        "max_mb": max_mb,
        "interpretation": interp,
    }


def parse_raw_dna(path: str | os.PathLike[str]) -> ParsedDNA:
    """Parse an AncestryDNA, 23andMe, MyHeritage, or FTDNA raw genotype file (`.txt`/`.csv`/`.zip`/`.gz`)."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Raw DNA file not found: {file_path}")

    comments: list[str] = []
    delimiter: str | None = None
    sample_ncols = 4

    total_rows = 0
    called_snps = 0
    missing_snps = 0

    autosomal_snps: dict[str, tuple[str, str]] = {}
    all_snps: dict[str, tuple[str, int, str, str]] = {}
    y_by_pos: dict[int, tuple[str, str, str]] = {}
    mt_by_pos: dict[int, tuple[str, str]] = {}

    x_nonpar_called = 0
    x_nonpar_het = 0
    n_x_called = 0
    n_y_called = 0
    n_mt_called = 0

    chr_het_track: dict[str, list[tuple[int, bool]]] = {str(i): [] for i in range(1, 23)}

    for raw_line in _iter_lines_from_path(file_path):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if len(comments) < 40:
                comments.append(line)
            continue

        if delimiter is None:
            delimiter = "\t" if "\t" in line else ("," if "," in line else None)
            if delimiter is None:
                continue

        parts = [tok.strip().strip('"') for tok in line.split(delimiter)]
        if len(parts) < 4:
            continue

        first_low = parts[0].lower()
        if first_low in {"rsid", "name", "snp", "id", "# rsid"} or parts[1].lower().startswith("chrom"):
            comments.append(line)
            continue

        sample_ncols = max(sample_ncols, len(parts))
        total_rows += 1

        rsid = parts[0]
        chrom = _normalize_chrom(parts[1])
        pos_s = parts[2]
        if not pos_s.isdigit():
            continue
        pos = int(pos_s)

        if len(parts) >= 5:
            a1 = parts[3].upper()
            a2 = parts[4].upper()
            if a1 in {"0", "NC", "NA", ""} or a2 in {"0", "NC", "NA", ""} or (a1 == "-" and a2 == "-"):
                missing_snps += 1
                continue
        else:
            gt = parts[3].upper()
            if gt in NO_CALL_TOKENS:
                missing_snps += 1
                continue
            if len(gt) == 1:
                a1, a2 = gt, gt
            elif len(gt) == 2:
                a1, a2 = gt[0], gt[1]
            else:
                missing_snps += 1
                continue

        called_snps += 1
        all_snps[rsid] = (chrom, pos, a1, a2)

        if chrom in AUTOSOME_SET:
            autosomal_snps[rsid] = (a1, a2)
            if a1 in "ACGT" and a2 in "ACGT":
                chr_het_track[chrom].append((pos, a1 != a2))
        elif chrom == "X":
            n_x_called += 1
            if 2_700_000 <= pos <= 154_900_000 and not (88_400_000 <= pos <= 93_100_000):
                if a1 in "ACGT" and a2 in "ACGT":
                    x_nonpar_called += 1
                    if a1 != a2:
                        x_nonpar_het += 1
        elif chrom == "Y":
            n_y_called += 1
            y_by_pos[pos] = (rsid, a1, a2)
        elif chrom == "MT":
            n_mt_called += 1
            if a1 in "ACGT":
                mt_by_pos[pos] = (rsid, a1)

    if called_snps == 0:
        raise ValueError(f"No valid SNP genotype calls could be parsed from {file_path.name}")

    vendor, array_ver, build = _detect_vendor_from_comments(comments, delimiter or "\t", sample_ncols)
    call_rate_pct = round(100.0 * called_snps / max(total_rows, 1), 2)
    x_het_pct = round(100.0 * x_nonpar_het / max(x_nonpar_called, 1), 2)

    if (n_y_called >= 120 and x_het_pct < 5.0) or (x_nonpar_called >= 800 and x_het_pct < 2.5):
        genetic_sex = "XY"
    elif x_het_pct >= 6.0 or (n_y_called < 40 and x_nonpar_called >= 400):
        genetic_sex = "XX"
    else:
        genetic_sex = "XY" if n_y_called >= 120 else "XX"

    roh_summary = _compute_roh(chr_het_track)

    return ParsedDNA(
        source_name=file_path.name,
        vendor_format=vendor,
        array_version=array_ver,
        build=build,
        total_rows=total_rows,
        called_snps=called_snps,
        missing_snps=missing_snps,
        call_rate_pct=call_rate_pct,
        genetic_sex=genetic_sex,
        x_het_pct=x_het_pct,
        n_x_called=n_x_called,
        n_y_called=n_y_called,
        n_mt_called=n_mt_called,
        autosomal_snps=autosomal_snps,
        all_snps=all_snps,
        y_by_pos=y_by_pos,
        mt_by_pos=mt_by_pos,
        roh_summary=roh_summary,
    )
