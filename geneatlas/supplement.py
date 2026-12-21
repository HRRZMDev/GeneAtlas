"""Optional 1000 Genomes reference supplement, built locally from the AADR release.

The Allen Ancient DNA Resource (AADR, Mallick et al. 2024) also ships the 1000 Genomes Project
samples (sample IDs ending in ``.DG``). From them GeneAtlas builds, entirely on the user's machine:

* ``kgp_supplement_v1.tsv.gz``: per-SNP allele frequencies for 20 unadmixed 1000 Genomes
  populations, merged with the 53 HGDP populations for closeness and mixture modelling; and
* ``kgp_ancient_profiles_v1.json``: each population's 7-stream ancient-ancestry profile,
  fitted against the same ancient reference table, used for the comparison bars in the report.

Neither file contains individual-level genotypes.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

SUPPLEMENT_FILENAME = "kgp_supplement_v1.tsv.gz"
PROFILES_FILENAME = "kgp_ancient_profiles_v1.json"

PALINDROMES = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}

# code: (pretty name, lat, lon, region, map spec)
KGP_POPS: dict[str, tuple[str, float, float, str, dict]] = {
    "GBR": ("British (England & Scotland)", 52.8, -1.8, "Europe", {"adm0": {"United Kingdom"}}),
    "CEU": ("NW European (CEPH, Utah)", 51.0, 6.0, "Europe", {"adm0": {"Netherlands", "Belgium", "Germany"}}),
    "FIN": ("Finnish", 62.0, 26.0, "Europe", {"adm0": {"Finland"}}),
    "IBS": ("Iberian (Spain)", 40.2, -3.7, "Europe", {"adm0": {"Spain"}}),
    "TSI": ("Tuscan (1000 Genomes)", 43.3, 11.3, "Europe", {"adm0": {"Italy"}}),
    "PJL": ("Punjabi (Lahore, Pakistan)", 31.5, 74.3, "Central & South Asia", {"adm1": {("Pakistan", "Punjab")}}),
    "GIH": ("Gujarati (India)", 23.0, 72.6, "Central & South Asia", {"adm1": {("India", "Gujarat")}}),
    "BEB": ("Bengali (Bangladesh)", 23.7, 90.4, "Central & South Asia", {"adm0": {"Bangladesh"}}),
    "ITU": ("Telugu (India)", 17.4, 78.5, "Central & South Asia", {"adm1": {("India", "Telangana"), ("India", "Andhra Pradesh")}}),
    "STU": ("Sri Lankan Tamil", 9.7, 80.0, "Central & South Asia", {"adm0": {"Sri Lanka"}}),
    "CHB": ("Han Chinese (Beijing)", 39.9, 116.4, "East/SE Asia & Siberia", {"adm1": {("China", "Beijing")}}),
    "CHS": ("Southern Han Chinese", 23.1, 113.3, "East/SE Asia & Siberia", {"adm1": {("China", "Guangdong")}}),
    "CDX": ("Dai (Xishuangbanna)", 22.0, 100.8, "East/SE Asia & Siberia", {"adm1": {("China", "Yunnan")}}),
    "KHV": ("Kinh (Vietnam)", 21.0, 105.8, "East/SE Asia & Siberia", {"adm0": {"Vietnam"}}),
    "JPT": ("Japanese (Tokyo)", 35.7, 139.7, "East/SE Asia & Siberia", {"adm0": {"Japan"}}),
    "YRI": ("Yoruba (Ibadan)", 7.4, 3.9, "Sub-Saharan Africa", {"adm1": {("Nigeria", "Oyo")}}),
    "ESN": ("Esan (Nigeria)", 6.7, 6.2, "Sub-Saharan Africa", {"adm1": {("Nigeria", "Edo")}}),
    "LWK": ("Luhya (Kenya)", 0.5, 34.6, "Sub-Saharan Africa", {"adm1": {("Kenya", "Western")}}),
    "GWD": ("Gambian (Mandinka)", 13.4, -16.6, "Sub-Saharan Africa", {"adm0": {"Gambia"}}),
    "MSL": ("Mende (Sierra Leone)", 8.5, -11.8, "Sub-Saharan Africa", {"adm0": {"Sierra Leone"}}),
}
KGP_CODES: tuple[str, ...] = tuple(KGP_POPS)


def _pool_sums(geno_path: Path, n_ind: int, n_snp: int, pools: dict[str, np.ndarray]):
    """Per-SNP allele-count sums and called-genotype counts for each pool of individuals.

    Supports packed EIGENSTRAT ``GENO`` (one record per SNP, header record of ``rlen`` bytes)
    and transposed ``TGENO`` (48-byte header, one record per individual), as in AADR v62+.
    Values are copies of the first (reference) allele in the ``.snp`` file; 3 = missing.
    """
    with open(geno_path, "rb") as f:
        head = f.read(48)
    parts = head.split()
    kind = parts[0].decode("ascii", "replace")
    hdr_ind, hdr_snp = int(parts[1]), int(parts[2])
    if hdr_ind != n_ind or hdr_snp != n_snp:
        raise ValueError(f"{kind} header ({hdr_ind} ind, {hdr_snp} snp) does not match .ind/.snp ({n_ind}, {n_snp})")
    sums = {k: np.zeros(n_snp, dtype=np.int32) for k in pools}
    cnts = {k: np.zeros(n_snp, dtype=np.int32) for k in pools}
    shifts = np.array([6, 4, 2, 0], dtype=np.uint8)
    if kind == "TGENO":
        rlen = max(48, math.ceil(n_snp / 4))
        if os.path.getsize(geno_path) != 48 + n_ind * rlen:
            raise ValueError("TGENO file size does not match its header")
        with open(geno_path, "rb") as f:
            for k, idxs in pools.items():
                for i in idxs:
                    f.seek(48 + int(i) * rlen)
                    rec = np.frombuffer(f.read(rlen), dtype=np.uint8)
                    vals = ((rec[:, None] >> shifts) & 0x03).reshape(-1)[:n_snp]
                    ok = vals != 3
                    sums[k] += np.where(ok, vals, 0)
                    cnts[k] += ok
    elif kind == "GENO":
        rlen = max(48, math.ceil(n_ind / 4))
        byte_idx = {k: v // 4 for k, v in pools.items()}
        bit_sh = {k: (3 - (v % 4)) * 2 for k, v in pools.items()}
        with open(geno_path, "rb") as f:
            f.seek(rlen)
            for s in range(n_snp):
                buf = np.frombuffer(f.read(rlen), dtype=np.uint8)
                for k in pools:
                    vals = (buf[byte_idx[k]] >> bit_sh[k]) & 0x03
                    ok = vals != 3
                    sums[k][s] = int(vals[ok].sum())
                    cnts[k][s] = int(ok.sum())
    else:
        raise ValueError(f"Unsupported genotype format '{kind}' (expected packed GENO or TGENO)")
    return sums, cnts


def build_kgp_supplement(
    ind_path: Path, snp_path: Path, geno_path: Path, out_path: Path,
    min_called: int = 10, quiet: bool = False,
) -> Path:
    """Write per-SNP reference-allele frequencies for the 20 1000 Genomes populations."""
    pools: dict[str, list[int]] = {c: [] for c in KGP_CODES}
    n_ind = 0
    with open(ind_path, "r", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            p = line.split()
            if len(p) < 3:
                continue
            n_ind = idx + 1
            if p[2] in pools and p[0].endswith(".DG"):
                pools[p[2]].append(idx)
    missing = [c for c, v in pools.items() if len(v) < min_called]
    if missing:
        raise ValueError(f"Too few 1000 Genomes samples in this AADR release for: {missing}")
    meta: list[tuple[str, str, str, str, str]] = []
    with open(snp_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) >= 6:
                meta.append((p[0], p[1], p[3], p[4].upper(), p[5].upper()))
    if not quiet:
        print("  [1kg] " + ", ".join(f"{c}={len(v)}" for c, v in pools.items()))
    sums, cnts = _pool_sums(geno_path, n_ind, len(meta), {k: np.asarray(v) for k, v in pools.items()})
    autos = {str(c) for c in range(1, 23)}
    S = np.vstack([sums[c] for c in KGP_CODES]).T
    C = np.vstack([cnts[c] for c in KGP_CODES]).T
    ok_rows = (C >= min_called).all(axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".part")
    kept = 0
    with gzip.open(tmp, "wt", encoding="utf-8") as out:
        out.write("rsid\tchrom\tpos\tref\talt\t" + "\t".join(KGP_CODES) + "\n")
        for s, (rsid, chrom, pos, a1, a2) in enumerate(meta):
            if not ok_rows[s] or chrom not in autos or not rsid.startswith("rs"):
                continue
            if (a1, a2) in PALINDROMES or a1 not in COMP or a2 not in COMP:
                continue
            fr = S[s] / (2.0 * C[s])
            out.write(f"{rsid}\t{chrom}\t{pos}\t{a1}\t{a2}\t" + "\t".join(f"{x:.4f}" for x in fr) + "\n")
            kept += 1
    os.replace(tmp, out_path)
    if not quiet:
        print(f"  [1kg] Built 1000 Genomes supplement ({kept:,} SNPs) -> {out_path}")
    return out_path


def fit_ancient_profiles(supplement_path: Path, ancient_ref_path: Path, out_path: Path, quiet: bool = False) -> Path:
    """Fit each 1000 Genomes population's allele frequencies as a mixture of the 7 ancient streams."""
    from .ancient import ANCIENT_STREAMS

    anc: dict[str, tuple[str, np.ndarray]] = {}
    with gzip.open(ancient_ref_path, "rt", encoding="utf-8") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            anc[p[0]] = (p[3], np.array(p[5:5 + len(ANCIENT_STREAMS)], dtype=np.float32))
    Fa, Y = [], []
    with gzip.open(supplement_path, "rt", encoding="utf-8") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            hit = anc.get(p[0])
            if hit is None or hit[0] != p[3]:
                continue
            Fa.append(hit[1])
            Y.append(np.array(p[5:], dtype=np.float32))
    if len(Fa) < 1000:
        raise ValueError("Too few SNPs shared between the 1000 Genomes supplement and the ancient table")
    Fa_arr = np.vstack(Fa).astype(np.float64)
    Y_arr = np.vstack(Y).astype(np.float64)
    k = Fa_arr.shape[1]
    profiles: dict[str, dict] = {}
    for j, code in enumerate(KGP_CODES):
        y = Y_arr[:, j]
        res = minimize(
            lambda w: float(np.mean((Fa_arr @ w - y) ** 2)),
            np.full(k, 1.0 / k),
            jac=lambda w: 2.0 * Fa_arr.T @ (Fa_arr @ w - y) / len(y),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
        )
        w = np.clip(res.x, 0, 1)
        w /= w.sum()
        profiles[code] = {
            "name": KGP_POPS[code][0],
            "region": KGP_POPS[code][3],
            "profile_pct": {s: round(100.0 * float(w[i]), 1) for i, s in enumerate(ANCIENT_STREAMS)},
        }
    meta = {"n_snps": len(Fa_arr), "method": "least-squares simplex fit of population allele frequencies"}
    out_path.write_text(json.dumps({"meta": meta, "populations": profiles}, indent=1), encoding="utf-8")
    if not quiet:
        print(f"  [1kg] Fitted ancient-stream profiles for {len(profiles)} populations ({len(Fa_arr):,} SNPs) -> {out_path}")
    return out_path


def build_from_aadr_prefix(prefix: str | os.PathLike[str], cache_dir: Path, quiet: bool = False) -> None:
    """Build the ancient table, the 1000 Genomes supplement and the profiles from local AADR files."""
    from .ancient import ANCIENT_REF_FILENAME, build_ancient_ref_from_aadr_files

    pre = str(prefix)
    ind, snp, geno = Path(pre + ".ind"), Path(pre + ".snp"), Path(pre + ".geno")
    for p in (ind, snp, geno):
        if not p.exists():
            raise FileNotFoundError(f"AADR file not found: {p}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    anc = cache_dir / ANCIENT_REF_FILENAME
    if not anc.exists():
        build_ancient_ref_from_aadr_files(ind, snp, geno, anc, quiet=quiet)
    sup = cache_dir / SUPPLEMENT_FILENAME
    if not sup.exists():
        build_kgp_supplement(ind, snp, geno, sup, quiet=quiet)
    fit_ancient_profiles(sup, anc, cache_dir / PROFILES_FILENAME, quiet=quiet)


def load_supplement(path: Path, wanted_rsids) -> dict[str, tuple[str, str, np.ndarray]]:
    """rsid -> (ref, alt, reference-allele frequencies for the 20 populations), only for wanted rsids."""
    out: dict[str, tuple[str, str, np.ndarray]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        if tuple(header[5:]) != KGP_CODES:
            raise ValueError(f"Unexpected supplement header in {path.name}")
        for line in f:
            rsid = line[: line.find("\t")]
            if rsid not in wanted_rsids:
                continue
            p = line.rstrip("\n").split("\t")
            out[rsid] = (p[3], p[4], np.array(p[5:], dtype=np.float32))
    return out


def load_profiles(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8"))["populations"]
