"""HGDP 53-population closeness, 2-way ancestry oracle, heterozygosity, and chromosome painting HMM."""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .parser import RawGenome
from .references import POP_NAMES, PRETTY_NAME, REGION_MAP, get_pop_coords

PALINDROMES = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


@dataclass
class AncestryResults:
    n_snps: int
    n_flipped: int
    pop_results: List[dict]               # sorted closest -> farthest (53 items)
    two_way_top: List[dict]               # top 15 2-way mixtures
    best_single_ll: float
    user_het_pct: float
    user_het_rank: int
    het_entries: List[dict]               # 54 entries (53 pops + YOU)
    painting: dict = field(default_factory=dict)


def _haploid_trans(d_morgan: float, rate_g: float, p_a: float) -> np.ndarray:
    p_b = 1.0 - p_a
    stay = np.exp(-rate_g * d_morgan)
    return np.array(
        [
            [stay + (1.0 - stay) * p_a, (1.0 - stay) * p_b],
            [(1.0 - stay) * p_a, stay + (1.0 - stay) * p_b],
        ],
        dtype=np.float64,
    )


def _diploid_trans(d_morgan: float, rate_g: float, p_a: float) -> np.ndarray:
    h = _haploid_trans(d_morgan, rate_g, p_a)
    t = np.zeros((3, 3), dtype=np.float64)
    t[0, 0] = h[0, 0] * h[0, 0]
    t[0, 1] = 2.0 * h[0, 0] * h[0, 1]
    t[0, 2] = h[0, 1] * h[0, 1]
    t[1, 0] = h[0, 0] * h[1, 0]
    t[1, 1] = h[0, 0] * h[1, 1] + h[0, 1] * h[1, 0]
    t[1, 2] = h[0, 1] * h[1, 1]
    t[2, 0] = h[1, 0] * h[1, 0]
    t[2, 1] = 2.0 * h[1, 0] * h[1, 1]
    t[2, 2] = h[1, 1] * h[1, 1]
    return t


def _run_diploid_hmm(
    rows: List[Tuple[int, int, float, float]], rate_g: float, p_a: float
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(rows)
    if n == 0:
        return np.array([]), np.array([], dtype=np.int32)
    pos = np.array([r[0] for r in rows], dtype=np.float64)
    g = np.array([r[1] for r in rows], dtype=np.int32)
    pa = np.clip(np.array([r[2] for r in rows], dtype=np.float64), 0.005, 0.995)
    pb = np.clip(np.array([r[3] for r in rows], dtype=np.float64), 0.005, 0.995)

    em = np.zeros((n, 3), dtype=np.float64)
    m0 = g == 0
    m1 = g == 1
    m2 = g == 2
    em[m0, 0] = (1.0 - pa[m0]) ** 2
    em[m0, 1] = (1.0 - pa[m0]) * (1.0 - pb[m0])
    em[m0, 2] = (1.0 - pb[m0]) ** 2
    em[m1, 0] = 2.0 * pa[m1] * (1.0 - pa[m1])
    em[m1, 1] = pa[m1] * (1.0 - pb[m1]) + (1.0 - pa[m1]) * pb[m1]
    em[m1, 2] = 2.0 * pb[m1] * (1.0 - pb[m1])
    em[m2, 0] = pa[m2] ** 2
    em[m2, 1] = pa[m2] * pb[m2]
    em[m2, 2] = pb[m2] ** 2

    pi = np.array([p_a ** 2, 2.0 * p_a * (1.0 - p_a), (1.0 - p_a) ** 2], dtype=np.float64)
    alpha = np.zeros((n, 3), dtype=np.float64)
    scale = np.zeros(n, dtype=np.float64)
    alpha[0] = pi * em[0]
    scale[0] = max(float(alpha[0].sum()), 1e-300)
    alpha[0] /= scale[0]

    trans_list = []
    for i in range(1, n):
        d_m = max((pos[i] - pos[i - 1]) / 1e8, 1e-6)
        t = _diploid_trans(d_m, rate_g, p_a)
        trans_list.append(t)
        alpha[i] = (alpha[i - 1] @ t) * em[i]
        scale[i] = max(float(alpha[i].sum()), 1e-300)
        alpha[i] /= scale[i]

    beta = np.zeros((n, 3), dtype=np.float64)
    beta[-1] = 1.0
    for i in range(n - 2, -1, -1):
        beta[i] = trans_list[i] @ (em[i + 1] * beta[i + 1])
        beta[i] /= scale[i + 1]

    post = alpha * beta
    post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-300)
    return pos, np.argmax(post, axis=1).astype(np.int32)


def _run_haploid_hmm(
    rows: List[Tuple[int, int, float, float]], rate_g: float, p_a: float
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(rows)
    if n == 0:
        return np.array([]), np.array([], dtype=np.int32)
    pos = np.array([r[0] for r in rows], dtype=np.float64)
    g = np.array([r[1] for r in rows], dtype=np.int32)
    pa = np.clip(np.array([r[2] for r in rows], dtype=np.float64), 0.005, 0.995)
    pb = np.clip(np.array([r[3] for r in rows], dtype=np.float64), 0.005, 0.995)

    em = np.zeros((n, 2), dtype=np.float64)
    em[:, 0] = np.where(g == 1, pa, 1.0 - pa)
    em[:, 1] = np.where(g == 1, pb, 1.0 - pb)

    pi = np.array([p_a, 1.0 - p_a], dtype=np.float64)
    alpha = np.zeros((n, 2), dtype=np.float64)
    scale = np.zeros(n, dtype=np.float64)
    alpha[0] = pi * em[0]
    scale[0] = max(float(alpha[0].sum()), 1e-300)
    alpha[0] /= scale[0]

    trans_list = []
    for i in range(1, n):
        d_m = max((pos[i] - pos[i - 1]) / 1e8, 1e-6)
        t = _haploid_trans(d_m, rate_g, p_a)
        trans_list.append(t)
        alpha[i] = (alpha[i - 1] @ t) * em[i]
        scale[i] = max(float(alpha[i].sum()), 1e-300)
        alpha[i] /= scale[i]

    beta = np.zeros((n, 2), dtype=np.float64)
    beta[-1] = 1.0
    for i in range(n - 2, -1, -1):
        beta[i] = trans_list[i] @ (em[i + 1] * beta[i + 1])
        beta[i] /= scale[i + 1]

    post = alpha * beta
    post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-300)
    return pos, np.argmax(post, axis=1).astype(np.int32)


def _extract_tracts(pos: np.ndarray, states: np.ndarray) -> List[Tuple[float, float, int]]:
    tracts: List[Tuple[float, float, int]] = []
    if len(pos) == 0:
        return tracts
    s_cur = int(states[0])
    p_start = float(pos[0])
    for i in range(1, len(pos)):
        if int(states[i]) != s_cur:
            mid = 0.5 * (float(pos[i - 1]) + float(pos[i]))
            tracts.append((p_start, mid, s_cur))
            s_cur = int(states[i])
            p_start = mid
    tracts.append((p_start, float(pos[-1]), s_cur))
    return tracts


def _compute_two_way_oracle(
    g_vec: np.ndarray, p_mat: np.ndarray
) -> Tuple[List[dict], float]:
    """Test all 1,378 pairs of the 53 HGDP populations on thinned autosomal SNPs."""
    n_snps = len(g_vec)
    if n_snps < 100:
        return [], 0.0

    g0 = (g_vec == 0).astype(np.float32)
    g1 = (g_vec == 1).astype(np.float32)
    g2 = (g_vec == 2).astype(np.float32)

    # Single-pop baseline on the same thinned SNP panel
    pc = np.clip(p_mat, 0.005, 0.995)
    log_p = np.log(pc)
    log_1mp = np.log(1.0 - pc)
    single_ll = (
        (g2[:, None] * (2.0 * log_p)).sum(axis=0)
        + (g1[:, None] * (np.log(2.0) + log_p + log_1mp)).sum(axis=0)
        + (g0[:, None] * (2.0 * log_1mp)).sum(axis=0)
    ) / n_snps
    best_single = float(single_ll.max())

    # Coarse grid across all 1,378 pairs (vectorized per i)
    coarse_weights = (0.15, 0.30, 0.45, 0.50, 0.55, 0.70, 0.85)
    pair_scores: List[Tuple[float, int, int, float]] = []

    log2 = np.float32(np.log(2.0))
    for i in range(52):
        pi = p_mat[:, i : i + 1]   # (N, 1)
        pj = p_mat[:, i + 1 :]     # (N, 52 - i)
        best_ll_row = np.full(52 - i, -1e9, dtype=np.float64)
        best_w_row = np.full(52 - i, 0.5, dtype=np.float64)

        for w in coarse_weights:
            w32 = np.float32(w)
            pmix = np.clip(w32 * pi + (np.float32(1.0) - w32) * pj, 0.005, 0.995)
            lp = np.log(pmix)
            l1p = np.log(np.float32(1.0) - pmix)
            ll = (
                (g2[:, None] * (2.0 * lp)).sum(axis=0, dtype=np.float64)
                + (g1[:, None] * (log2 + lp + l1p)).sum(axis=0, dtype=np.float64)
                + (g0[:, None] * (2.0 * l1p)).sum(axis=0, dtype=np.float64)
            ) / n_snps
            better = ll > best_ll_row
            best_ll_row[better] = ll[better]
            best_w_row[better] = w

        for offset in range(52 - i):
            j = i + 1 + offset
            pair_scores.append((float(best_ll_row[offset]), i, j, float(best_w_row[offset])))

    pair_scores.sort(key=lambda x: -x[0])

    # Fine-grid refinement (5% increments) on top 30 pairs
    fine_weights = [round(0.05 * k, 2) for k in range(1, 20)]
    refined: List[dict] = []
    for _, i, j, _ in pair_scores[:30]:
        pi = p_mat[:, i]
        pj = p_mat[:, j]
        best_ll = -1e9
        best_w = 0.5
        for w in fine_weights:
            pmix = np.clip(w * pi + (1.0 - w) * pj, 0.005, 0.995)
            lp = np.log(pmix)
            l1p = np.log(1.0 - pmix)
            ll = float(
                (
                    g2 * (2.0 * lp)
                    + g1 * (log2 + lp + l1p)
                    + g0 * (2.0 * l1p)
                ).sum(dtype=np.float64)
                / n_snps
            )
            if ll > best_ll:
                best_ll = ll
                best_w = w
        # Put the larger component first
        if best_w >= 0.5:
            p1, w1, p2, w2 = POP_NAMES[i], best_w, POP_NAMES[j], 1.0 - best_w
        else:
            p1, w1, p2, w2 = POP_NAMES[j], 1.0 - best_w, POP_NAMES[i], best_w
        refined.append(
            {
                "pop1": p1,
                "pop1_pretty": PRETTY_NAME.get(p1, p1),
                "pop1_region": REGION_MAP[p1],
                "w1_pct": round(w1 * 100.0, 1),
                "pop2": p2,
                "pop2_pretty": PRETTY_NAME.get(p2, p2),
                "pop2_region": REGION_MAP[p2],
                "w2_pct": round(w2 * 100.0, 1),
                "mean_ll": round(best_ll, 6),
                "delta_vs_single": round(best_ll - best_single, 6),
            }
        )

    refined.sort(key=lambda x: -x["mean_ll"])
    return refined[:15], best_single


def analyze_ancestry(genome: RawGenome, hgdp_path: Path) -> AncestryResults:
    """Run 53-pop closeness, heterozygosity, 2-way oracle, and chromosome painting HMM."""
    sum_sq_diff = np.zeros(53, dtype=np.float64)
    sum_ll = np.zeros(53, dtype=np.float64)
    pop_exp_het = np.zeros(53, dtype=np.float64)
    user_het_count = 0
    n_used = 0
    n_flipped = 0

    # Collect thinned autosomal SNPs for 2-way oracle (1 per 150 kb window, max variance)
    oracle_g: List[int] = []
    oracle_p: List[np.ndarray] = []
    last_oracle_chrom = ""
    last_oracle_pos = -10**9
    last_oracle_var = -1.0

    # Collect per-chromosome SNPs for chromosome painting (1 per 55 kb window)
    paint_by_chr: Dict[str, List[Tuple[int, int, np.ndarray]]] = {str(i): [] for i in range(1, 23)}
    paint_by_chr["X"] = []
    last_paint_pos: Dict[str, int] = {k: -10**9 for k in paint_by_chr}

    is_male = genome.genetic_sex.startswith("XY")

    with gzip.open(hgdp_path, "rt", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 8:
                continue
            rsid = p[4]
            rec = genome.snps.get(rsid)
            if rec is None:
                continue
            chrom, pos, a1, a2 = rec
            anc, der = p[5], p[6]
            if (anc, der) in PALINDROMES or anc not in COMP or der not in COMP:
                continue

            if a1 in (anc, der) and a2 in (anc, der):
                g_anc = (1 if a1 == anc else 0) + (1 if a2 == anc else 0)
            elif a1 in (COMP[anc], COMP[der]) and a2 in (COMP[anc], COMP[der]):
                c_anc = COMP[anc]
                g_anc = (1 if a1 == c_anc else 0) + (1 if a2 == c_anc else 0)
                n_flipped += 1
            else:
                continue

            freqs = np.fromstring(p[7].rstrip(","), sep=",", dtype=np.float64)
            if freqs.shape[0] != 53:
                continue

            if chrom.isdigit() and 1 <= int(chrom) <= 22:
                fc = np.clip(freqs, 0.005, 0.995)
                g_dos = g_anc * 0.5
                sum_sq_diff += (g_dos - freqs) ** 2
                if g_anc == 0:
                    sum_ll += 2.0 * np.log(1.0 - fc)
                elif g_anc == 1:
                    sum_ll += np.log(2.0 * fc * (1.0 - fc))
                else:
                    sum_ll += 2.0 * np.log(fc)

                if a1 != a2:
                    user_het_count += 1
                pop_exp_het += 2.0 * freqs * (1.0 - freqs)
                n_used += 1

                # Thin for 2-way oracle (keep highest-variance SNP per 150 kb window)
                fvar = float(np.var(freqs))
                if chrom != last_oracle_chrom or (pos - last_oracle_pos) >= 150_000:
                    oracle_g.append(g_anc)
                    oracle_p.append(freqs.astype(np.float32))
                    last_oracle_chrom = chrom
                    last_oracle_pos = pos
                    last_oracle_var = fvar
                elif fvar > last_oracle_var:
                    oracle_g[-1] = g_anc
                    oracle_p[-1] = freqs.astype(np.float32)
                    last_oracle_pos = pos
                    last_oracle_var = fvar

                # Thin for chromosome painting (60 kb)
                if pos - last_paint_pos[chrom] >= 60_000:
                    paint_by_chr[chrom].append((pos, g_anc, freqs.astype(np.float32)))
                    last_paint_pos[chrom] = pos

            elif chrom == "X":
                # Non-PAR region on GRCh37
                if 2_700_000 <= pos <= 154_900_000:
                    if is_male and a1 != a2:
                        continue
                    g_x = (1 if g_anc == 2 else 0) if is_male else g_anc
                    if pos - last_paint_pos["X"] >= 60_000:
                        paint_by_chr["X"].append((pos, g_x, freqs.astype(np.float32)))
                        last_paint_pos["X"] = pos

    if n_used == 0:
        raise ValueError("No overlapping autosomal SNPs matched the HGDP reference panel.")

    rms_dist = np.sqrt(sum_sq_diff / n_used)
    mean_ll = sum_ll / n_used
    ll_min, ll_max = float(mean_ll.min()), float(mean_ll.max())
    closeness_pct = (
        100.0 * (mean_ll - ll_min) / (ll_max - ll_min)
        if ll_max > ll_min
        else np.zeros(53, dtype=np.float64)
    )

    pop_results: List[dict] = []
    for i, name in enumerate(POP_NAMES):
        lat, lon = get_pop_coords(name)
        pop_results.append(
            {
                "pop": name,
                "pretty": PRETTY_NAME.get(name, name),
                "region": REGION_MAP[name],
                "lat": lat,
                "lon": lon,
                "mean_ll": round(float(mean_ll[i]), 6),
                "rms_dist": round(float(rms_dist[i]), 6),
                "closeness_score": round(float(closeness_pct[i]), 2),
            }
        )
    pop_results.sort(key=lambda x: -x["mean_ll"])

    # Heterozygosity summary
    user_het_pct = 100.0 * user_het_count / n_used
    pop_het_pct = 100.0 * pop_exp_het / n_used
    het_entries = [
        {"pop": POP_NAMES[i], "pretty": PRETTY_NAME.get(POP_NAMES[i], POP_NAMES[i]), "region": REGION_MAP[POP_NAMES[i]], "het_pct": round(float(pop_het_pct[i]), 3)}
        for i in range(53)
    ]
    het_entries.append({"pop": "YOU (observed)", "pretty": "YOU (observed)", "region": "You", "het_pct": round(float(user_het_pct), 3)})
    het_entries.sort(key=lambda x: -x["het_pct"])
    user_het_rank = next(idx + 1 for idx, e in enumerate(het_entries) if e["pop"] == "YOU (observed)")

    # 2-way ancestry oracle
    g_arr = np.array(oracle_g, dtype=np.int8)
    p_mat = np.vstack(oracle_p) if oracle_p else np.zeros((0, 53), dtype=np.float32)
    two_way_top, best_single_ll = _compute_two_way_oracle(g_arr, p_mat)

    # Generalized continental chromosome painting HMM
    painting = _run_chromosome_painting(paint_by_chr, pop_results, two_way_top, is_male)

    return AncestryResults(
        n_snps=n_used,
        n_flipped=n_flipped,
        pop_results=pop_results,
        two_way_top=two_way_top,
        best_single_ll=round(best_single_ll, 6),
        user_het_pct=round(float(user_het_pct), 2),
        user_het_rank=user_het_rank,
        het_entries=het_entries,
        painting=painting,
    )


def _run_chromosome_painting(
    paint_by_chr: Dict[str, List[Tuple[int, int, np.ndarray]]],
    pop_results: List[dict],
    two_way_top: List[dict],
    is_male: bool,
) -> dict:
    """Paint Chromosomes 1-22 + X using the top 2 distinct HGDP macro-regions for this genome."""
    # Choose Region A and Region B dynamically from the best 2-way mixture
    reg_a = pop_results[0]["region"]
    reg_b = None
    prior_a = 0.65

    if two_way_top:
        top = two_way_top[0]
        if top["pop1_region"] != top["pop2_region"]:
            reg_a = top["pop1_region"]
            reg_b = top["pop2_region"]
            prior_a = float(np.clip(top["w1_pct"] / 100.0, 0.20, 0.85))
        else:
            reg_a = top["pop1_region"]
            for cand in two_way_top[1:]:
                if cand["pop1_region"] != cand["pop2_region"]:
                    reg_b = cand["pop2_region"] if cand["pop1_region"] == reg_a else cand["pop1_region"]
                    prior_a = 0.80
                    break

    if reg_b is None:
        # Fallback: pick the next-closest distinct macro-region
        for r in pop_results:
            if r["region"] != reg_a:
                reg_b = r["region"]
                prior_a = 0.85
                break
    if reg_b is None:
        reg_b = "Central & South Asia" if reg_a != "Central & South Asia" else "Europe"

    idx_a = [i for i, n in enumerate(POP_NAMES) if REGION_MAP[n] == reg_a]
    idx_b = [i for i, n in enumerate(POP_NAMES) if REGION_MAP[n] == reg_b]

    # Build AIM rows per chromosome (|p_A - p_B| >= 0.08)
    aims_by_chr: Dict[str, List[Tuple[int, int, float, float]]] = {}
    for c, rows in paint_by_chr.items():
        rows_sorted = sorted(rows, key=lambda x: x[0])
        kept: List[Tuple[int, int, float, float]] = []
        for pos, g, freqs in rows_sorted:
            fa = float(freqs[idx_a].mean())
            fb = float(freqs[idx_b].mean())
            if abs(fa - fb) >= 0.08:
                kept.append((pos, g, fa, fb))
        aims_by_chr[c] = kept

    rate_g = 4.0
    all_tracts: Dict[str, List[Tuple[float, float, int]]] = {}
    tot_bp = {0: 0.0, 1: 0.0, 2: 0.0}
    n_auto = 0

    for i in range(1, 23):
        c = str(i)
        n_auto += len(aims_by_chr[c])
        pos, states = _run_diploid_hmm(aims_by_chr[c], rate_g=rate_g, p_a=prior_a)
        tracts = _extract_tracts(pos, states)
        all_tracts[c] = tracts
        for p1, p2, st in tracts:
            tot_bp[st] += max(0.0, p2 - p1)

    n_x = len(aims_by_chr["X"])
    if is_male:
        xpos, xstates = _run_haploid_hmm(aims_by_chr["X"], rate_g=rate_g, p_a=prior_a)
        xtracts = _extract_tracts(xpos, xstates)
        x_bp = {0: 0.0, 1: 0.0}
        for p1, p2, st in xtracts:
            x_bp[st] += max(0.0, p2 - p1)
        x_tot = x_bp[0] + x_bp[1]
        x_a_pct = (100.0 * x_bp[0] / x_tot) if x_tot > 0 else 0.0
    else:
        xpos, xstates = _run_diploid_hmm(aims_by_chr["X"], rate_g=rate_g, p_a=prior_a)
        xtracts = _extract_tracts(xpos, xstates)
        x_bp = {0: 0.0, 1: 0.0, 2: 0.0}
        for p1, p2, st in xtracts:
            x_bp[st] += max(0.0, p2 - p1)
        x_tot = x_bp[0] + x_bp[1] + x_bp[2]
        x_a_pct = (100.0 * (x_bp[0] + 0.5 * x_bp[1]) / x_tot) if x_tot > 0 else 0.0

    all_tracts["X"] = xtracts

    auto_tot = sum(tot_bp.values())
    aa_pct = (100.0 * tot_bp[0] / auto_tot) if auto_tot > 0 else 0.0
    ab_pct = (100.0 * tot_bp[1] / auto_tot) if auto_tot > 0 else 0.0
    bb_pct = (100.0 * tot_bp[2] / auto_tot) if auto_tot > 0 else 0.0

    return {
        "region_a": reg_a,
        "region_b": reg_b,
        "is_male_haploid_x": is_male,
        "n_auto_aims": n_auto,
        "n_x_aims": n_x,
        "rate_g": rate_g,
        "aa_pct": round(aa_pct, 1),
        "ab_pct": round(ab_pct, 1),
        "bb_pct": round(bb_pct, 1),
        "total_a_pct": round(aa_pct + 0.5 * ab_pct, 1),
        "total_b_pct": round(bb_pct + 0.5 * ab_pct, 1),
        "x_a_pct": round(x_a_pct, 1),
        "x_b_pct": round(100.0 - x_a_pct, 1),
        "tracts": all_tracts,
    }
