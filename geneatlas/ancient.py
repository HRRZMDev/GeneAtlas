"""Ancient-ancestry decomposition (7 canonical Holocene / Pleistocene streams).

Supports two 100% local workflows:
1. Fast summary mode (`--with-ancient` / `--ancient-ref <path>`):
   Reads a compact (~15 MB) pre-computed ancient allele-frequency summary `.tsv.gz`
   (from `~/.geneatlas_cache/aadr_ancient_7way.tsv.gz`, a local `--ancient-ref` path,
   or downloaded once from a public GitHub Release asset).
2. Full reproducible AADR mode (`--download-aadr` / `scripts/build_ancient_ref.py`):
   Downloads the public Allen Ancient DNA Resource (AADR, Harvard Dataverse `doi:10.7910/DVN/FFIDCW`)
   locally and builds `aadr_ancient_7way.tsv.gz` directly on the user's computer.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .parser import ParsedDNA
from .references import USER_AGENT, download_file, get_default_cache_dir, ssl_context

ANCIENT_REF_FILENAME = "aadr_ancient_7way.tsv.gz"
DEFAULT_ANCIENT_RELEASE_URL = os.environ.get(
    "GENEATLAS_ANCIENT_REF_URL",
    "https://github.com/HRRZMDev/GeneAtlas/releases/latest/download/aadr_ancient_7way.tsv.gz",
)
HARVARD_DATAVERSE_AADR_API = (
    "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/FFIDCW"
)
HARVARD_DATAVERSE_FILE_URL = "https://dataverse.harvard.edu/api/access/datafile/{file_id}"

ANCIENT_STREAMS: tuple[str, ...] = (
    "WHG",
    "Anatolia_N",
    "Steppe_EMBA",
    "Iran_N",
    "AASI_proxy",
    "East_Asian",
    "Sub_Saharan_African",
)

ANCIENT_LABELS: dict[str, str] = {
    "WHG": "W. hunter-gatherer",
    "Anatolia_N": "Anatolian farmer",
    "Steppe_EMBA": "Steppe (Yamnaya)",
    "Iran_N": "Iranian farmer",
    "AASI_proxy": "S. Indian tribal (AASI proxy)",
    "East_Asian": "East Asian",
    "Sub_Saharan_African": "African",
}

ANCIENT_COLORS: dict[str, str] = {
    "WHG": "#5989B8",
    "Anatolia_N": "#88B378",
    "Steppe_EMBA": "#E1A33B",
    "Iran_N": "#B54D4A",
    "AASI_proxy": "#7B5EA7",
    "East_Asian": "#94989C",
    "Sub_Saharan_African": "#45484C",
}

REFERENCE_ANCIENT_PROFILES: list[tuple[str, dict[str, float]]] = [
    ("English", {"WHG": 21, "Anatolia_N": 29, "Steppe_EMBA": 30, "Iran_N": 5, "AASI_proxy": 7, "East_Asian": 4, "Sub_Saharan_African": 4}),
    ("Orcadian (Scotland)", {"WHG": 21, "Anatolia_N": 27, "Steppe_EMBA": 31, "Iran_N": 5, "AASI_proxy": 7, "East_Asian": 5, "Sub_Saharan_African": 4}),
    ("Spanish", {"WHG": 19, "Anatolia_N": 35, "Steppe_EMBA": 24, "Iran_N": 5, "AASI_proxy": 7, "East_Asian": 5, "Sub_Saharan_African": 5}),
    ("Sardinian", {"WHG": 17, "Anatolia_N": 44, "Steppe_EMBA": 17, "Iran_N": 6, "AASI_proxy": 6, "East_Asian": 4, "Sub_Saharan_African": 6}),
    ("Pathan (NW Pakistan)", {"WHG": 7, "Anatolia_N": 17, "Steppe_EMBA": 25, "Iran_N": 13, "AASI_proxy": 18, "East_Asian": 14, "Sub_Saharan_African": 6}),
    ("Sindhi", {"WHG": 6, "Anatolia_N": 15, "Steppe_EMBA": 24, "Iran_N": 13, "AASI_proxy": 21, "East_Asian": 15, "Sub_Saharan_African": 6}),
    ("Punjabi", {"WHG": 5, "Anatolia_N": 11, "Steppe_EMBA": 20, "Iran_N": 10, "AASI_proxy": 27, "East_Asian": 21, "Sub_Saharan_African": 6}),
    ("Gujarati", {"WHG": 6, "Anatolia_N": 12, "Steppe_EMBA": 23, "Iran_N": 11, "AASI_proxy": 23, "East_Asian": 18, "Sub_Saharan_African": 7}),
]

# Exact AADR group labels per pool (sample-ID suffixes such as .DG/.SG are stripped before matching).
# Exact matching avoids pulling in outliers/admixed groups that merely contain a token
# (e.g. "Hungary_EN_Koros-oWHG" or "Moldova_EBA_Yamnaya").
AADR_POOL_PATTERNS: dict[str, tuple[str, ...]] = {
    "WHG": ("WHG", "Loschbour", "Villabruna", "Bichon", "Rochedane", "Oberkassel", "KO1", "LaBrana",
            "Luxembourg_Loschbour_Mesolithic", "Germany_Oberkassel_Federmesser_LMagdalenian",
            "Serbia_IronGates_Mesolithic"),
    "Anatolia_N": ("Turkey_N", "Anatolia_N", "Barcin_N", "Mentese_N", "Boncuklu_N"),
    "Steppe_EMBA": ("Yamnaya_Samara", "Yamnaya_Kalmykia", "Russia_Samara_EBA_Yamnaya", "Russia_Kalmykia_EBA_Yamnaya"),
    "Iran_N": ("Iran_GanjDareh_N", "Iran_N", "Wezmeh_N", "TepeAbdulHosein_N",
               "Iran_WezmehCave_N", "Iran_TepeAbdulHosein_N"),
    "AASI_proxy": ("Irula", "Mala", "Paniya", "Pulliyar", "Onge"),
    "East_Asian": ("Han", "Ami", "Atayal"),
    "Sub_Saharan_African": ("Yoruba", "Mende", "Esan", "Mbuti", "BantuKenya"),
}

PALINDROMES = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


@dataclasses.dataclass
class AncientResults:
    """Output of the 7-stream ancient-ancestry model (or graceful skip status)."""

    available: bool
    source_label: str
    n_snps: int
    proportions_pct: dict[str, float]
    ci_95_pct: dict[str, tuple[float, float]]
    comparison_profiles: list[tuple[str, dict[str, float]]]
    status_note: str


def _skipped(note: str) -> AncientResults:
    return AncientResults(
        available=False,
        source_label="Not enabled",
        n_snps=0,
        proportions_pct={},
        ci_95_pct={},
        comparison_profiles=REFERENCE_ANCIENT_PROFILES,
        status_note=note,
    )


def match_aadr_pool(pop_label: str) -> str | None:
    """Map an AADR .ind group label to one of the 7 canonical pools (exact match, outliers excluded).

    AADR marks outliers with "-o"/"_o" suffixes (e.g. "Turkey_N-o", "Czechia_N-oWHG") and duplicates
    with "-Dup"; these are never used as reference samples.
    """
    low = pop_label.lower()
    if re.search(r"[-_]o(?:$|[A-Za-z0-9])", pop_label) or "outlier" in low or "contam" in low or "-dup" in low:
        return None
    base = re.sub(r"\.(DG|SG|HO|AG)$", "", pop_label)
    for stream, tokens in AADR_POOL_PATTERNS.items():
        if base in tokens:
            return stream
    return None


def _write_from_tgeno(geno_path, head, n_ind, n_snp, snps_meta, pool_idx_arrays, min_called_per_pool, out_f) -> int:
    """Read a transposed packed EIGENSTRAT file (header "TGENO", one record per individual).

    Layout (as used by AADR v62+): a 48-byte header, then one record per individual of
    max(48, ceil(n_snp/4)) bytes, 2 bits per SNP, first SNP in the high bits; 3 = missing,
    otherwise the number of copies of the first (reference) allele in the .snp file.
    """
    parts_hdr = head.split()
    hdr_n_ind, hdr_n_snp = int(parts_hdr[1]), int(parts_hdr[2])
    if hdr_n_ind != n_ind or hdr_n_snp != n_snp:
        raise ValueError(
            f"Packed TGENO header ({hdr_n_ind} ind, {hdr_n_snp} snp) does not match .ind/.snp ({n_ind} ind, {n_snp} snp)"
        )
    rlen = max(48, math.ceil(n_snp / 4))
    header_len = 48
    expected = header_len + n_ind * rlen
    actual = os.path.getsize(geno_path)
    if actual != expected:
        raise ValueError(f"TGENO file size {actual} does not match expected {expected} bytes")
    shifts = np.array([6, 4, 2, 0], dtype=np.uint8)
    sums = {s: np.zeros(n_snp, dtype=np.int32) for s in pool_idx_arrays}
    cnts = {s: np.zeros(n_snp, dtype=np.int32) for s in pool_idx_arrays}
    with open(geno_path, "rb") as gf:
        for stream, idxs in pool_idx_arrays.items():
            for i in idxs:
                gf.seek(header_len + int(i) * rlen)
                rec = np.frombuffer(gf.read(rlen), dtype=np.uint8)
                vals = ((rec[:, None] >> shifts) & 0x03).reshape(-1)[:n_snp]
                ok = vals != 3
                sums[stream] += np.where(ok, vals, 0)
                cnts[stream] += ok
    kept = 0
    autos = {str(c) for c in range(1, 23)}
    for s_i in range(n_snp):
        rsid, chrom, pos, a1, a2 = snps_meta[s_i]
        if chrom not in autos or not rsid.startswith("rs"):
            continue
        if (a1, a2) in PALINDROMES or a1 not in COMP or a2 not in COMP:
            continue
        row = []
        for stream in ANCIENT_STREAMS:
            c = int(cnts[stream][s_i])
            if c < max(1, min(min_called_per_pool, len(pool_idx_arrays[stream]))):
                row = None
                break
            row.append(f"{sums[stream][s_i] / (2.0 * c):.4f}")
        if row is None:
            continue
        out_f.write(f"{rsid}\t{chrom}\t{pos}\t{a1}\t{a2}\t" + "\t".join(row) + "\n")
        kept += 1
    return kept


def build_ancient_ref_from_aadr_files(
    ind_path: Path,
    snp_path: Path,
    geno_path: Path,
    out_tsv_gz: Path,
    min_called_per_pool: int = 3,
    quiet: bool = False,
) -> Path:
    """Stream packed ANCESTRYMAP or text EIGENSTRAT AADR files and write compact 7-way .tsv.gz."""
    pool_indices: dict[str, list[int]] = {s: [] for s in ANCIENT_STREAMS}
    n_ind = 0
    with open(ind_path, "r", encoding="utf-8", errors="replace") as f_ind:
        for idx, line in enumerate(f_ind):
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            n_ind = idx + 1
            pool = match_aadr_pool(parts[2])
            if pool is not None:
                pool_indices[pool].append(idx)

    missing_pools = [s for s, idxs in pool_indices.items() if len(idxs) == 0]
    if missing_pools:
        raise ValueError(f"Could not find AADR samples for ancient pools: {missing_pools}")

    if not quiet:
        counts_str = ", ".join(f"{s}={len(idxs)}" for s, idxs in pool_indices.items())
        print(f"  [aadr] Matched reference samples across {n_ind:,} individuals: {counts_str}")

    pool_idx_arrays = {s: np.asarray(idxs, dtype=np.int32) for s, idxs in pool_indices.items()}

    snps_meta: list[tuple[str, str, str, str, str]] = []
    with open(snp_path, "r", encoding="utf-8", errors="replace") as f_snp:
        for line in f_snp:
            p = line.strip().split()
            if len(p) >= 6:
                snps_meta.append((p[0], p[1], p[3], p[4].upper(), p[5].upper()))
    n_snp = len(snps_meta)

    with open(geno_path, "rb") as f_probe:
        head = f_probe.read(64)

    is_packed = head.startswith(b"GENO")
    is_tgeno = head.startswith(b"TGENO")
    out_tsv_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_tsv_gz.with_suffix(".tsv.gz.part")
    kept = 0

    with gzip.open(tmp_out, "wt", encoding="utf-8") as out_f:
        out_f.write("rsid\tchrom\tpos\tref\talt\t" + "\t".join(ANCIENT_STREAMS) + "\n")

        if is_tgeno:
            kept = _write_from_tgeno(geno_path, head, n_ind, n_snp, snps_meta, pool_idx_arrays,
                                     min_called_per_pool, out_f)
        elif is_packed:
            parts_hdr = head.split()
            hdr_n_ind = int(parts_hdr[1])
            hdr_n_snp = int(parts_hdr[2])
            if hdr_n_ind != n_ind or hdr_n_snp != n_snp:
                raise ValueError(
                    f"Packed GENO header ({hdr_n_ind} ind, {hdr_n_snp} snp) does not match "
                    f".ind/.snp ({n_ind} ind, {n_snp} snp)"
                )
            rlen = max(48, math.ceil(n_ind / 4))
            pool_bytes = {s: arr // 4 for s, arr in pool_idx_arrays.items()}
            pool_shifts = {s: (3 - (arr % 4)) * 2 for s, arr in pool_idx_arrays.items()}

            with open(geno_path, "rb") as gf:
                gf.seek(rlen)
                for s_i in range(n_snp):
                    rec = gf.read(rlen)
                    if len(rec) < rlen:
                        break
                    rsid, chrom, pos, a1, a2 = snps_meta[s_i]
                    if chrom not in {str(c) for c in range(1, 23)} or not rsid.startswith("rs"):
                        continue
                    if (a1, a2) in PALINDROMES or a1 not in COMP or a2 not in COMP:
                        continue

                    buf = np.frombuffer(rec, dtype=np.uint8)
                    freqs_row: list[str] = []
                    ok = True
                    for stream in ANCIENT_STREAMS:
                        vals = (buf[pool_bytes[stream]] >> pool_shifts[stream]) & 0x03
                        valid = vals[vals != 3]
                        min_req = min(min_called_per_pool, len(pool_idx_arrays[stream]))
                        if len(valid) < max(1, min_req):
                            ok = False
                            break
                        freq_ref = float(valid.sum()) / (2.0 * len(valid))
                        freqs_row.append(f"{freq_ref:.4f}")

                    if ok:
                        out_f.write(f"{rsid}\t{chrom}\t{pos}\t{a1}\t{a2}\t" + "\t".join(freqs_row) + "\n")
                        kept += 1
        else:
            with open(geno_path, "r", encoding="utf-8", errors="replace") as gf:
                for s_i, line in enumerate(gf):
                    if s_i >= n_snp:
                        break
                    rsid, chrom, pos, a1, a2 = snps_meta[s_i]
                    if chrom not in {str(c) for c in range(1, 23)} or not rsid.startswith("rs"):
                        continue
                    if (a1, a2) in PALINDROMES or a1 not in COMP or a2 not in COMP:
                        continue
                    row_bytes = np.frombuffer(line.strip().encode("ascii"), dtype=np.uint8) - ord("0")
                    if len(row_bytes) < n_ind:
                        continue
                    freqs_row = []
                    ok = True
                    for stream in ANCIENT_STREAMS:
                        vals = row_bytes[pool_idx_arrays[stream]]
                        valid = vals[(vals >= 0) & (vals <= 2)]
                        min_req = min(min_called_per_pool, len(pool_idx_arrays[stream]))
                        if len(valid) < max(1, min_req):
                            ok = False
                            break
                        freq_ref = float(valid.sum()) / (2.0 * len(valid))
                        freqs_row.append(f"{freq_ref:.4f}")
                    if ok:
                        out_f.write(f"{rsid}\t{chrom}\t{pos}\t{a1}\t{a2}\t" + "\t".join(freqs_row) + "\n")
                        kept += 1

    os.replace(tmp_out, out_tsv_gz)
    if not quiet:
        sz_mb = out_tsv_gz.stat().st_size / (1024 * 1024)
        print(f"  [aadr] Built compact 7-stream ancient reference ({kept:,} SNPs, {sz_mb:.1f} MB) -> {out_tsv_gz}")
    return out_tsv_gz


def download_and_build_aadr_reference(
    cache_dir: str | os.PathLike[str] | None = None,
    panel: str = "compatibility_HO",
    out_path: str | os.PathLike[str] | None = None,
    quiet: bool = False,
) -> Path:
    """Download public AADR (.ind/.snp/.geno) from Harvard Dataverse and build compact .tsv.gz."""
    cdir = get_default_cache_dir(cache_dir)
    aadr_dir = cdir / "aadr"
    aadr_dir.mkdir(parents=True, exist_ok=True)
    target_out = Path(out_path).resolve() if out_path else (cdir / ANCIENT_REF_FILENAME)

    req = urllib.request.Request(HARVARD_DATAVERSE_AADR_API, headers={"User-Agent": USER_AGENT})
    if not quiet:
        print("  [aadr] Querying Harvard Dataverse AADR manifest (doi:10.7910/DVN/FFIDCW) ...")
    with urllib.request.urlopen(req, timeout=30, context=ssl_context()) as resp:
        manifest = json.loads(resp.read().decode("utf-8"))

    files = manifest["data"]["latestVersion"]["files"]
    tag = "compatibility_HO" if panel == "compatibility_HO" else "1240K"

    selected: dict[str, tuple[int, str, int]] = {}
    for entry in files:
        df = entry["dataFile"]
        fname = df["filename"]
        if tag in fname:
            for ext in (".ind", ".snp", ".geno"):
                if fname.endswith(ext):
                    selected[ext] = (int(df["id"]), fname, int(df.get("filesize", 0)))

    if len(selected) != 3:
        raise RuntimeError(f"Could not locate .ind/.snp/.geno for panel '{tag}' in Harvard Dataverse AADR release.")

    local_paths: dict[str, Path] = {}
    for ext in (".ind", ".snp", ".geno"):
        fid, fname, fsize = selected[ext]
        dest = aadr_dir / fname
        if not dest.exists() or (fsize > 0 and dest.stat().st_size != fsize):
            mb = fsize / (1024 * 1024)
            download_file(
                HARVARD_DATAVERSE_FILE_URL.format(file_id=fid),
                dest,
                label=f"Harvard Dataverse AADR {fname} ({mb:,.1f} MB)",
                timeout=600,
                quiet=quiet,
            )
        local_paths[ext] = dest

    return build_ancient_ref_from_aadr_files(
        ind_path=local_paths[".ind"],
        snp_path=local_paths[".snp"],
        geno_path=local_paths[".geno"],
        out_tsv_gz=target_out,
        quiet=quiet,
    )


def estimate_ancient_ancestry(
    dna: ParsedDNA,
    with_ancient: bool = False,
    ancient_ref: str | os.PathLike[str] | None = None,
    download_aadr: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    quiet: bool = False,
) -> AncientResults:
    """Estimate 7-stream ancient ancestry proportions when enabled, or skip gracefully."""
    cdir = get_default_cache_dir(cache_dir)
    default_cached = cdir / ANCIENT_REF_FILENAME

    ref_path: Path | None = None
    if ancient_ref is not None:
        ref_path = Path(ancient_ref).expanduser().resolve()
        if not ref_path.exists():
            return _skipped(
                f"Ancient reference file was not found at `{ref_path}`. "
                "Pass a valid `.tsv.gz` path to `--ancient-ref` or build one locally with `--download-aadr`."
            )
    elif download_aadr:
        try:
            ref_path = download_and_build_aadr_reference(cache_dir=cdir, quiet=quiet)
        except Exception as exc:
            return _skipped(
                f"Could not complete Harvard Dataverse AADR download/build ({exc}). "
                "You can retry `--download-aadr` or supply a pre-built file with `--ancient-ref <path>`."
            )
    elif with_ancient:
        if default_cached.exists() and default_cached.stat().st_size > 1024:
            ref_path = default_cached
        else:
            try:
                ref_path = download_file(
                    DEFAULT_ANCIENT_RELEASE_URL,
                    default_cached,
                    label="Pre-computed AADR 7-stream ancient reference (aadr_ancient_7way.tsv.gz)",
                    timeout=90,
                    quiet=quiet,
                )
            except (urllib.error.URLError, OSError) as exc:
                return _skipped(
                    "Pre-computed ancient reference (`aadr_ancient_7way.tsv.gz`) is not cached yet and "
                    f"could not be fetched from `{DEFAULT_ANCIENT_RELEASE_URL}` ({exc}). "
                    "To generate it 100% locally from Harvard Dataverse AADR, run with `--download-aadr` "
                    "(or `python scripts/build_ancient_ref.py`), or pass a local file via `--ancient-ref <path>`."
                )
    else:
        return _skipped(
            "Ancient-DNA stream decomposition was not requested for this run. "
            "Re-run with `--with-ancient` (fast ~15 MB pre-computed summary table) or "
            "`--download-aadr` (downloads the public Allen Ancient DNA Resource from Harvard Dataverse "
            "and builds the ancient allele-frequency table locally on your machine)."
        )

    auto_snps = dna.autosomal_snps
    chrom_list: list[int] = []
    g_list: list[int] = []
    freq_rows: list[np.ndarray] = []

    with gzip.open(ref_path, "rt", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        if len(header) < 12:
            return _skipped(f"Invalid ancient reference table header in `{ref_path.name}`.")
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 12:
                continue
            gt = auto_snps.get(p[0])
            if gt is None:
                continue
            ref_a, alt_a = p[3].upper(), p[4].upper()
            if (ref_a, alt_a) in PALINDROMES or ref_a not in COMP or alt_a not in COMP:
                continue
            a1, a2 = gt
            if a1 in (ref_a, alt_a) and a2 in (ref_a, alt_a):
                target_ref = ref_a
            elif a1 in (COMP[ref_a], COMP[alt_a]) and a2 in (COMP[ref_a], COMP[alt_a]):
                target_ref = COMP[ref_a]
            else:
                continue

            g_ref = (1 if a1 == target_ref else 0) + (1 if a2 == target_ref else 0)
            f_vec = np.array([float(x) for x in p[5:12]], dtype=np.float32)
            c_str = p[1].lstrip("chrCHR")
            c_num = int(c_str) if c_str.isdigit() else 1
            chrom_list.append(c_num)
            g_list.append(g_ref)
            freq_rows.append(f_vec)

    if len(g_list) < 200:
        return _skipped(
            f"Only {len(g_list)} SNPs overlapped between your raw DNA file and `{ref_path.name}` "
            "(at least 200 autosomal SNPs are required for reliable 7-stream ancient estimation)."
        )

    g_arr = np.asarray(g_list, dtype=np.uint8)
    c_arr = np.asarray(chrom_list, dtype=np.uint8)
    F = np.vstack(freq_rows).astype(np.float64)
    k = len(ANCIENT_STREAMS)

    m0 = g_arr == 0
    m1 = g_arr == 1
    m2 = g_arr == 2
    y = 0.5 * g_arr.astype(np.float64)

    gram = F.T @ F + 1e-3 * np.eye(k)
    w0 = np.clip(np.linalg.solve(gram, F.T @ y), 0.01, None)
    w0 /= w0.sum()

    def neg_ll(w: np.ndarray) -> float:
        p = np.clip(F @ w, 0.005, 0.995)
        val = (
            2.0 * np.log(1.0 - p[m0]).sum()
            + np.log(2.0 * p[m1] * (1.0 - p[m1])).sum()
            + 2.0 * np.log(p[m2]).sum()
        )
        return -float(val / len(g_arr))

    opt = minimize(
        neg_ll,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-8, "maxiter": 200},
    )
    w_hat = np.clip(opt.x if opt.success else w0, 0.0, 1.0)
    w_hat /= w_hat.sum()

    jk_list: list[np.ndarray] = []
    for c_drop in range(1, 23):
        keep = c_arr != c_drop
        if np.sum(keep) < 100:
            continue
        Fk = F[keep]
        yk = y[keep]
        wk = np.clip(np.linalg.solve(Fk.T @ Fk + 1e-3 * np.eye(k), Fk.T @ yk), 0.0, None)
        if wk.sum() > 0:
            jk_list.append(wk / wk.sum())

    if len(jk_list) >= 8:
        jk_arr = np.vstack(jk_list)
        m_jk = len(jk_arr)
        se = np.sqrt(((m_jk - 1) / m_jk) * np.sum((jk_arr - jk_arr.mean(axis=0)) ** 2, axis=0))
    else:
        se = np.full(k, 0.02)

    props_pct = {ANCIENT_STREAMS[i]: round(100.0 * float(w_hat[i]), 1) for i in range(k)}
    ci_95 = {
        ANCIENT_STREAMS[i]: (
            round(max(0.0, 100.0 * float(w_hat[i] - 1.96 * se[i])), 1),
            round(min(100.0, 100.0 * float(w_hat[i] + 1.96 * se[i])), 1),
        )
        for i in range(k)
    }

    return AncientResults(
        available=True,
        source_label=ref_path.name,
        n_snps=len(g_arr),
        proportions_pct=props_pct,
        ci_95_pct=ci_95,
        comparison_profiles=REFERENCE_ANCIENT_PROFILES,
        status_note=(
            f"Computed locally across {len(g_arr):,} unambiguous autosomal SNPs against the "
            f"7-stream ancient allele-frequency panel (`{ref_path.name}`). "
            "Comparison bars for reference populations are indicative values from a separate supervised "
            "ADMIXTURE run with the same seven sources, so compare them loosely."
        ),
    )
