"""Universal local parser for AncestryDNA, 23andMe, MyHeritage, and FTDNA raw DNA files."""

from __future__ import annotations

import csv
import gzip
import io
import os
import zipfile
from dataclasses import dataclass, field
from typing import Dict, Tuple


VALID_BASES = {"A", "C", "G", "T"}


@dataclass
class RawGenome:
    source_format: str
    filename: str
    snps: Dict[str, Tuple[str, int, str, str]]  # rsid -> (chrom, pos, a1, a2)
    y_by_pos: Dict[int, Tuple[str, str]]        # GRCh37 Y pos -> (rsid, allele)
    total_rows: int
    called_rows: int
    failed_rows: int
    genetic_sex: str
    x_het_rate: float
    y_called_count: int
    chrom_counts: Dict[str, int] = field(default_factory=dict)


def _norm_chrom(c: str) -> str:
    c = c.strip().upper().replace("CHR", "")
    if c in ("23", "X"):
        return "X"
    if c in ("24", "Y"):
        return "Y"
    if c in ("25", "XY", "PAR"):
        return "XY"
    if c in ("26", "MT", "M", "MITO"):
        return "MT"
    return c


def _open_text_stream(path: str):
    """Open plain text, .gz, or .zip (selecting the largest .txt/.csv inside)."""
    lower = path.lower()
    if lower.endswith(".zip"):
        zf = zipfile.ZipFile(path, "r")
        candidates = [
            info
            for info in zf.infolist()
            if not info.is_dir() and info.filename.lower().endswith((".txt", ".csv"))
        ]
        if not candidates:
            zf.close()
            raise ValueError(f"No .txt or .csv DNA file found inside {path}")
        best = max(candidates, key=lambda x: x.file_size)
        raw = zf.open(best, "r")
        return io.TextIOWrapper(raw, encoding="utf-8", errors="ignore"), zf, best.filename
    if lower.endswith(".gz"):
        f = gzip.open(path, "rt", encoding="utf-8", errors="ignore")
        return f, None, os.path.basename(path)
    f = open(path, "r", encoding="utf-8", errors="ignore")
    return f, None, os.path.basename(path)


def _detect_format(header_lines: list[str], first_data_line: str) -> Tuple[str, str]:
    """Return (source_format, delimiter) based on comments, header, and first data row."""
    joined = "\n".join(header_lines).lower()
    if "ancestrydna" in joined:
        return "AncestryDNA", "\t"
    if "23andme" in joined:
        return "23andMe", "\t"
    if "myheritage" in joined:
        return "MyHeritage", ","
    if "familytreedna" in joined or "ftdna" in joined:
        return "FamilyTreeDNA", ","

    if "\t" in first_data_line:
        parts = first_data_line.strip().split("\t")
        if len(parts) >= 5:
            return "AncestryDNA (TSV-5)", "\t"
        return "23andMe (TSV-4)", "\t"
    if "," in first_data_line:
        return "MyHeritage / FTDNA (CSV-4)", ","
    return "Generic TSV", "\t"


def parse_raw_dna(path: str) -> RawGenome:
    """Auto-detect and parse AncestryDNA, 23andMe, MyHeritage, or FTDNA raw DNA files."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Raw DNA file not found: {path}")

    stream, zf, inner_name = _open_text_stream(path)
    header_lines: list[str] = []
    first_data_line = ""

    snps: Dict[str, Tuple[str, int, str, str]] = {}
    y_by_pos: Dict[int, Tuple[str, str]] = {}
    chrom_counts: Dict[str, int] = {}

    total_rows = 0
    called_rows = 0
    failed_rows = 0
    x_nonpar_called = 0
    x_nonpar_het = 0
    y_called_count = 0

    try:
        # Read comment/header lines until the first data row
        buffered_lines: list[str] = []
        for raw_line in stream:
            s = raw_line.strip()
            if not s:
                continue
            if s.startswith("#"):
                header_lines.append(s)
                continue
            low = s.lower().replace('"', "")
            if low.startswith(("rsid", "name,")):
                header_lines.append(s)
                continue
            first_data_line = s
            buffered_lines.append(s)
            break

        if not first_data_line:
            raise ValueError(f"No genotype rows found in {path}")

        source_format, delim = _detect_format(header_lines, first_data_line)

        def _process_row(parts: list[str]) -> None:
            nonlocal total_rows, called_rows, failed_rows, x_nonpar_called, x_nonpar_het, y_called_count
            if len(parts) < 4:
                return
            rsid = parts[0].strip()
            if not rsid:
                return
            chrom = _norm_chrom(parts[1])
            try:
                pos = int(parts[2].strip())
            except ValueError:
                return

            total_rows += 1

            if len(parts) >= 5 and delim == "\t":
                a1 = parts[3].strip().upper()
                a2 = parts[4].strip().upper()
            else:
                gt = parts[3].strip().upper()
                if len(gt) == 2:
                    a1, a2 = gt[0], gt[1]
                elif len(gt) == 1:
                    a1, a2 = gt[0], gt[0]
                else:
                    a1, a2 = "-", "-"

            if a1 in ("0", "-", "?", "N", "") or a2 in ("0", "-", "?", "N", ""):
                failed_rows += 1
                return

            # Keep standard ACGT calls (and I/D indels for ABO/traits if present)
            called_rows += 1
            chrom_counts[chrom] = chrom_counts.get(chrom, 0) + 1
            snps[rsid] = (chrom, pos, a1, a2)

            if chrom == "Y" and a1 in VALID_BASES:
                y_called_count += 1
                # Hemizygous Y calls: store primary allele
                if a1 == a2 or a2 not in VALID_BASES:
                    y_by_pos[pos] = (rsid, a1)
            elif chrom == "X" and a1 in VALID_BASES and a2 in VALID_BASES:
                # Non-pseudoautosomal region on GRCh37 (~2.7 Mb to 154.9 Mb)
                if 2_700_000 <= pos <= 154_900_000:
                    x_nonpar_called += 1
                    if a1 != a2:
                        x_nonpar_het += 1

        if delim == ",":
            reader = csv.reader(buffered_lines)
            for row in reader:
                _process_row(row)
            for row in csv.reader(stream):
                if row and not row[0].startswith("#"):
                    _process_row(row)
        else:
            for line in buffered_lines:
                _process_row(line.split("\t"))
            for line in stream:
                if not line or line[0] == "#":
                    continue
                _process_row(line.rstrip("\r\n").split("\t"))
    finally:
        stream.close()
        if zf is not None:
            zf.close()

    x_het_rate = (x_nonpar_het / x_nonpar_called) if x_nonpar_called > 0 else 0.0

    if y_called_count >= 50 and x_het_rate < 0.05:
        genetic_sex = "XY (Male)"
    elif x_het_rate >= 0.05 and y_called_count < 50:
        genetic_sex = "XX (Female)"
    elif y_called_count >= 150:
        genetic_sex = "XY (Male)"
    elif x_nonpar_called >= 500 and x_het_rate >= 0.08:
        genetic_sex = "XX (Female)"
    else:
        genetic_sex = "Undetermined"

    return RawGenome(
        source_format=source_format,
        filename=inner_name,
        snps=snps,
        y_by_pos=y_by_pos,
        total_rows=total_rows,
        called_rows=called_rows,
        failed_rows=failed_rows,
        genetic_sex=genetic_sex,
        x_het_rate=x_het_rate,
        y_called_count=y_called_count,
        chrom_counts=chrom_counts,
    )
