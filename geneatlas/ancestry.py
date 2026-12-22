"""Global 53-ethnicity closeness, 1,378-pair 2-way mixture oracle, & genome-wide heterozygosity.

Streams UCSC `hgdpGeo.txt.gz` once across ~300,000+ unambiguous non-palindromic SNPs
(automatically aligning minus-strand HGDP records) and computes:
1. Exact diploid allele-frequency log-likelihood & RMS genetic distance across all 53 HGDP groups
2. Exact 2-way mixture proportions across all 1,378 population pairs (closed-form Gram least-squares
   screening across all 1,378 pairs + exact diploid maximum-likelihood refinement on top pairs)
3. 7-region & 5-continent global ancestry proportions with chromosome block-jackknife 95% CIs
4. Observed genome-wide heterozygosity vs. expected heterozygosity (2pq) of all 53 HGDP groups
"""

from __future__ import annotations

import dataclasses
import gzip

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .parser import ParsedDNA
from .references import (
    CONTINENT_ORDER,
    CONTINENT_POPS,
    PRETTY_NAME,
    REGION_MAP,
    REGION_ORDER,
    ReferenceBundle,
    TRUE_COORDS,
)

PALINDROMES = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
AUTOSOME_CHROMS = {f"chr{i}": i for i in range(1, 23)}


@dataclasses.dataclass
class HGDPMatchedData:
    """In-memory matched SNP matrix shared across global ancestry, heterozygosity & chromosome painting."""

    pop_names: list[str]
    pop_coords: dict[str, tuple[float, float]]
    n_auto_snps: int
    n_flipped: int
    auto_chrom: np.ndarray
    auto_pos: np.ndarray
    auto_g_anc: np.ndarray
    auto_freqs: np.ndarray
    x_pos: np.ndarray
    x_g_anc: np.ndarray
    x_freqs: np.ndarray


@dataclasses.dataclass
class PopulationCloseness:
    """Single-population genetic closeness result for one of the 53 HGDP ethnicities."""

    rank: int
    pop: str
    pretty_name: str
    region: str
    lat: float
    lon: float
    mean_ll: float
    rms_dist: float
    closeness_score: float


@dataclasses.dataclass
class PairMixtureFit:
    """2-way mixture fit for a pair of HGDP ethnicities."""

    rank: int
    pop1: str
    pop2: str
    pretty1: str
    pretty2: str
    region1: str
    region2: str
    weight1_pct: float
    weight2_pct: float
    mean_ll: float
    rms_dist: float
    delta_ll_vs_best_single: float


@dataclasses.dataclass
class HeterozygosityEntry:
    """Genome-wide heterozygosity for one HGDP population or the user."""

    rank: int
    pop: str
    pretty_name: str
    region: str
    het_pct: float
    is_user: bool


@dataclasses.dataclass
class AncestryResults:
    """Complete autosomal ancestry, 2-way oracle, regional breakdown, and heterozygosity results."""

    n_snps: int
    n_flipped: int
    closeness_53: list[PopulationCloseness]
    top_2way_pairs: list[PairMixtureFit]
    top_cross_region_pairs: list[PairMixtureFit]
    is_admixed_midpoint: bool
    midpoint_explanation: str
    region_proportions_pct: dict[str, float]
    region_ci_95_pct: dict[str, tuple[float, float]]
    continent_priors: dict[str, float]
    user_het_pct: float
    user_het_rank: int
    heterozygosity_all: list[HeterozygosityEntry]


def match_hgdp_snps(dna: ParsedDNA, refs: ReferenceBundle) -> HGDPMatchedData:
    """Stream `hgdpGeo.txt.gz` once and align all unambiguous autosomal + Chr X SNPs."""
    all_snps = dna.all_snps
    is_male = dna.genetic_sex == "XY"

    auto_chrom_l: list[int] = []
    auto_pos_l: list[int] = []
    auto_g_l: list[int] = []
    auto_f_l: list[np.ndarray] = []

    x_pos_l: list[int] = []
    x_g_l: list[int] = []
    x_f_l: list[np.ndarray] = []

    n_flipped = 0

    supp = None
    n_kgp = 0
    if refs.kgp_supplement_path is not None:
        from .supplement import KGP_CODES, load_supplement

        supp = load_supplement(refs.kgp_supplement_path, set(all_snps))
        n_kgp = len(KGP_CODES)

    with gzip.open(refs.hgdp_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 8:
                continue
            rsid = p[4]
            rec = all_snps.get(rsid)
            if rec is None:
                continue

            hgdp_chr = p[1]
            is_auto = hgdp_chr in AUTOSOME_CHROMS
            is_x = hgdp_chr == "chrX"
            if not (is_auto or is_x):
                continue

            anc, der = p[5], p[6]
            if (anc, der) in PALINDROMES or anc not in COMP or der not in COMP:
                continue

            _u_chr, _u_pos, a1, a2 = rec
            if a1 in (anc, der) and a2 in (anc, der):
                target_anc = anc
            elif a1 in (COMP[anc], COMP[der]) and a2 in (COMP[anc], COMP[der]):
                target_anc = COMP[anc]
                if is_auto:
                    n_flipped += 1
            else:
                continue

            freqs = np.fromstring(p[7].rstrip(","), sep=",", dtype=np.float32)
            if freqs.shape[0] != 53:
                continue

            pos_hg19 = int(p[3])
            if is_auto and supp is not None:
                hit = supp.get(rsid)
                if hit is None:
                    continue
                s_ref, s_alt, s_f = hit
                if anc == s_ref or COMP[anc] == s_ref:
                    f_anc = s_f
                elif anc == s_alt or COMP[anc] == s_alt:
                    f_anc = 1.0 - s_f
                else:
                    continue
                freqs = np.concatenate([freqs, f_anc.astype(np.float32)])
            elif is_x and supp is not None:
                freqs = np.concatenate([freqs, np.full(n_kgp, np.nan, dtype=np.float32)])
            if is_auto:
                g_anc = (1 if a1 == target_anc else 0) + (1 if a2 == target_anc else 0)
                auto_chrom_l.append(AUTOSOME_CHROMS[hgdp_chr])
                auto_pos_l.append(pos_hg19)
                auto_g_l.append(g_anc)
                auto_f_l.append(freqs)
            else:
                if pos_hg19 < 2_700_000 or pos_hg19 > 154_900_000 or (88_400_000 <= pos_hg19 <= 93_100_000):
                    continue
                if is_male:
                    if a1 != a2:
                        continue
                    g_x = 1 if a1 == target_anc else 0
                else:
                    g_x = (1 if a1 == target_anc else 0) + (1 if a2 == target_anc else 0)
                x_pos_l.append(pos_hg19)
                x_g_l.append(g_x)
                x_f_l.append(freqs)

    if len(auto_g_l) < 1_000:
        raise ValueError(
            f"Only {len(auto_g_l)} autosomal SNPs overlapped with HGDP (expected >50,000 for standard microarrays)."
        )

    pop_names = list(refs.pop_names)
    pop_coords = dict(refs.pop_coords)
    if supp is not None:
        from .supplement import KGP_CODES, KGP_POPS

        pop_names += list(KGP_CODES)
        pop_coords.update({c: (KGP_POPS[c][1], KGP_POPS[c][2]) for c in KGP_CODES})

    return HGDPMatchedData(
        pop_names=pop_names,
        pop_coords=pop_coords,
        n_auto_snps=len(auto_g_l),
        n_flipped=n_flipped,
        auto_chrom=np.asarray(auto_chrom_l, dtype=np.uint8),
        auto_pos=np.asarray(auto_pos_l, dtype=np.int32),
        auto_g_anc=np.asarray(auto_g_l, dtype=np.uint8),
        auto_freqs=np.vstack(auto_f_l),
        x_pos=np.asarray(x_pos_l, dtype=np.int32) if x_pos_l else np.empty(0, dtype=np.int32),
        x_g_anc=np.asarray(x_g_l, dtype=np.uint8) if x_g_l else np.empty(0, dtype=np.uint8),
        x_freqs=np.vstack(x_f_l) if x_f_l else np.empty((0, len(pop_names)), dtype=np.float32),
    )


def _fit_simplex_mle(
    pool_freqs: np.ndarray,
    g_anc: np.ndarray,
    chroms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit constrained diploid log-likelihood mixture weights on the simplex + chr block-jackknife SE."""
    k = pool_freqs.shape[1]
    n = len(g_anc)
    m0 = g_anc == 0
    m1 = g_anc == 1
    m2 = g_anc == 2

    y = 0.5 * g_anc.astype(np.float64)
    F64 = pool_freqs.astype(np.float64)
    gram = F64.T @ F64 + 1e-3 * np.eye(k)
    w_init = np.clip(np.linalg.solve(gram, F64.T @ y), 0.01, None)
    w_init /= w_init.sum()

    def neg_mean_ll(w: np.ndarray) -> float:
        p = np.clip(F64 @ w, 0.005, 0.995)
        ll = (
            2.0 * np.log(1.0 - p[m0]).sum()
            + np.log(2.0 * p[m1] * (1.0 - p[m1])).sum()
            + 2.0 * np.log(p[m2]).sum()
        )
        return -float(ll / n)

    opt = minimize(
        neg_mean_ll,
        w_init,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-8, "maxiter": 200},
    )
    w_hat = np.clip(opt.x if opt.success else w_init, 0.0, 1.0)
    w_hat /= w_hat.sum()

    g_all = F64.T @ F64
    b_all = F64.T @ y
    jk_weights = []
    for c_drop in range(1, 23):
        mask_c = chroms == c_drop
        if not np.any(mask_c):
            continue
        Fc = F64[mask_c]
        yc = y[mask_c]
        g_sub = g_all - (Fc.T @ Fc) + 1e-3 * np.eye(k)
        b_sub = b_all - (Fc.T @ yc)
        wk = np.clip(np.linalg.solve(g_sub, b_sub), 0.0, None)
        if wk.sum() > 0:
            jk_weights.append(wk / wk.sum())

    if len(jk_weights) >= 10:
        jk_arr = np.vstack(jk_weights)
        m_jk = len(jk_arr)
        se = np.sqrt(((m_jk - 1) / m_jk) * np.sum((jk_arr - jk_arr.mean(axis=0)) ** 2, axis=0))
    else:
        se = np.full(k, 0.015)

    return w_hat, se


def _fit_simplex_fast(F: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Point estimate of a diploid-likelihood mixture over many populations (no jackknife)."""
    Fc = np.clip(F.astype(np.float64), 0.005, 0.995)
    m0, m1, m2 = g == 0, g == 1, g == 2
    n, k = len(g), Fc.shape[1]

    def nll(w: np.ndarray) -> float:
        p = np.clip(Fc @ w, 1e-4, 1 - 1e-4)
        return -float(2 * np.log(1 - p[m0]).sum() + np.log(2 * p[m1] * (1 - p[m1])).sum() + 2 * np.log(p[m2]).sum()) / n

    def grad(w: np.ndarray) -> np.ndarray:
        p = np.clip(Fc @ w, 1e-4, 1 - 1e-4)
        d = np.where(m0, -2.0 / (1 - p), np.where(m1, (1 - 2 * p) / (p * (1 - p)), 2.0 / p))
        return -(Fc.T @ d) / n

    res = minimize(nll, np.full(k, 1.0 / k), jac=grad, method="SLSQP", bounds=[(0.0, 1.0)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}], options={"maxiter": 300})
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def _tailored_pool(F: np.ndarray, idxs: list[int], w_pop: np.ndarray) -> np.ndarray:
    """A region's reference pool: its populations weighted by how well each fits this person.

    Averaging every population in a region equally makes the pool unrepresentative for people
    from its edges (e.g. northern Europeans against a southern-leaning HGDP Europe), and the
    mismatch then leaks into neighbouring regions as false minor ancestry.
    """
    ww = w_pop[idxs]
    if ww.sum() > 1e-3:
        return F[:, idxs] @ (ww / ww.sum())
    return np.nanmean(F[:, idxs], axis=1)


def analyze_ancestry(dna: ParsedDNA, refs: ReferenceBundle) -> tuple[HGDPMatchedData, AncestryResults]:
    """Run all global HGDP closeness, 1,378-pair 2-way mixture, regional MLE, and heterozygosity analyses."""
    matched = match_hgdp_snps(dna, refs)
    n = matched.n_auto_snps
    pop_names = matched.pop_names
    F = matched.auto_freqs
    g = matched.auto_g_anc

    m0 = g == 0
    m1 = g == 1
    m2 = g == 2

    Fc = np.clip(F, 0.005, 0.995).astype(np.float64)
    sum_ll = (
        2.0 * np.log(1.0 - Fc[m0]).sum(axis=0)
        + np.log(2.0 * Fc[m1] * (1.0 - Fc[m1])).sum(axis=0)
        + 2.0 * np.log(Fc[m2]).sum(axis=0)
    )
    mean_ll = sum_ll / n

    y = (0.5 * g).astype(np.float64)
    F64 = F.astype(np.float64)
    gram = F64.T @ F64
    b_vec = F64.T @ y
    y_norm_sq = float(y @ y)
    diag_g = np.diag(gram)

    sum_sq_single = np.maximum(y_norm_sq - 2.0 * b_vec + diag_g, 0.0)
    rms_single = np.sqrt(sum_sq_single / n)

    ll_min, ll_max = float(mean_ll.min()), float(mean_ll.max())
    span_ll = max(ll_max - ll_min, 1e-12)
    closeness_pct = 100.0 * (mean_ll - ll_min) / span_ll

    order_single = np.argsort(-mean_ll)
    closeness_53: list[PopulationCloseness] = []
    for rank_idx, pop_i in enumerate(order_single, 1):
        pname = pop_names[int(pop_i)]
        lat, lon = TRUE_COORDS.get(pname, refs.pop_coords.get(pname, (0.0, 0.0)))
        closeness_53.append(
            PopulationCloseness(
                rank=rank_idx,
                pop=pname,
                pretty_name=PRETTY_NAME.get(pname, pname),
                region=REGION_MAP[pname],
                lat=lat,
                lon=lon,
                mean_ll=round(float(mean_ll[pop_i]), 6),
                rms_dist=round(float(rms_single[pop_i]), 6),
                closeness_score=round(float(closeness_pct[pop_i]), 2),
            )
        )

    best_single_total_ll = float(sum_ll[order_single[0]])

    ls_candidates: list[tuple[float, int, int, float]] = []
    n_pops = len(pop_names)
    for i in range(n_pops):
        for j in range(i + 1, n_pops):
            denom = diag_g[i] - 2.0 * gram[i, j] + diag_g[j]
            if denom <= 1e-9:
                alpha = 0.5
            else:
                num = (b_vec[i] - b_vec[j]) - (gram[i, j] - diag_g[j])
                alpha = float(np.clip(num / denom, 0.0, 1.0))
            ssq = (
                sum_sq_single[j]
                - 2.0 * alpha * ((b_vec[i] - b_vec[j]) - (gram[i, j] - diag_g[j]))
                + (alpha ** 2) * denom
            )
            rms_ij = float(np.sqrt(max(ssq, 0.0) / n))
            ls_candidates.append((rms_ij, i, j, alpha))

    ls_candidates.sort(key=lambda t: t[0])

    to_refine: dict[tuple[int, int], float] = {}
    for rms_ij, i, j, _ in ls_candidates[:30]:
        to_refine[(i, j)] = rms_ij
    cross_added = 0
    for rms_ij, i, j, _ in ls_candidates:
        if REGION_MAP[pop_names[i]] != REGION_MAP[pop_names[j]]:
            to_refine[(i, j)] = rms_ij
            cross_added += 1
            if cross_added >= 25:
                break

    refined_fits: list[PairMixtureFit] = []
    for (i, j), rms_ij in to_refine.items():
        fi = F[:, i].astype(np.float64)
        fj = F[:, j].astype(np.float64)
        df = fi - fj

        def pair_neg_ll(a: float) -> float:
            p = np.clip(fj + a * df, 0.005, 0.995)
            ll = (
                2.0 * np.log(1.0 - p[m0]).sum()
                + np.log(2.0 * p[m1] * (1.0 - p[m1])).sum()
                + 2.0 * np.log(p[m2]).sum()
            )
            return -float(ll)

        res = minimize_scalar(pair_neg_ll, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-4})
        a_opt = float(res.x)
        tot_ll_pair = -float(res.fun)
        delta_ll = tot_ll_pair - best_single_total_ll

        if a_opt >= 0.5:
            p1, p2, w1, w2 = pop_names[i], pop_names[j], 100.0 * a_opt, 100.0 * (1.0 - a_opt)
        else:
            p1, p2, w1, w2 = pop_names[j], pop_names[i], 100.0 * (1.0 - a_opt), 100.0 * a_opt

        refined_fits.append(
            PairMixtureFit(
                rank=0,
                pop1=p1,
                pop2=p2,
                pretty1=PRETTY_NAME.get(p1, p1),
                pretty2=PRETTY_NAME.get(p2, p2),
                region1=REGION_MAP[p1],
                region2=REGION_MAP[p2],
                weight1_pct=round(w1, 1),
                weight2_pct=round(w2, 1),
                mean_ll=round(tot_ll_pair / n, 6),
                rms_dist=round(rms_ij, 6),
                delta_ll_vs_best_single=round(delta_ll, 1),
            )
        )

    refined_fits.sort(key=lambda x: -x.mean_ll)
    for idx, fit in enumerate(refined_fits, 1):
        fit.rank = idx

    top_2way = refined_fits[:15]
    top_cross = [f for f in refined_fits if f.region1 != f.region2][:10]
    for idx, fit in enumerate(top_cross, 1):
        top_cross[idx - 1] = dataclasses.replace(fit, rank=idx)

    w_pop = _fit_simplex_fast(F, g)
    reg_cols = []
    for reg in REGION_ORDER:
        idxs = [i for i, pn in enumerate(pop_names) if REGION_MAP[pn] == reg]
        reg_cols.append(_tailored_pool(F64, idxs, w_pop))
    reg_pool = np.column_stack(reg_cols)
    reg_w, reg_se = _fit_simplex_mle(reg_pool, g, matched.auto_chrom)

    region_proportions_pct = {REGION_ORDER[k]: round(100.0 * float(reg_w[k]), 1) for k in range(len(REGION_ORDER))}
    region_ci_95_pct = {
        REGION_ORDER[k]: (
            round(max(0.0, 100.0 * float(reg_w[k] - 1.96 * reg_se[k])), 1),
            round(min(100.0, 100.0 * float(reg_w[k] + 1.96 * reg_se[k])), 1),
        )
        for k in range(len(REGION_ORDER))
    }

    # Continental priors for chromosome painting come from the same regional estimate shown in the
    # report, so the two never disagree. West Eurasian regions map to EUR; Oceania (no own pool) to EAS.
    region_to_cont = {
        "Europe": "EUR", "Caucasus / Middle East": "EUR", "Central & South Asia": "SAS",
        "East/SE Asia & Siberia": "EAS", "Oceania": "EAS", "Sub-Saharan Africa": "AFR", "Americas": "AMR",
    }
    cont_acc = {c: 0.0 for c in CONTINENT_ORDER}
    for k, reg in enumerate(REGION_ORDER):
        cont_acc[region_to_cont[reg]] += float(reg_w[k])
    continent_priors = {c: round(v, 4) for c, v in cont_acc.items()}

    best_pair = top_2way[0]
    best_single = closeness_53[0]
    is_admixed_midpoint = (
        best_pair.delta_ll_vs_best_single >= 150.0
        and best_pair.weight2_pct >= 10.0
        and best_pair.region1 != best_pair.region2
    )
    if is_admixed_midpoint:
        midpoint_explanation = (
            f"Your best 2-way mixture ({best_pair.weight1_pct:.0f}% {best_pair.pretty1} + "
            f"{best_pair.weight2_pct:.0f}% {best_pair.pretty2}) improves total diploid log-likelihood by "
            f"+{best_pair.delta_ll_vs_best_single:,.0f} units over every single HGDP population "
            f"(including #1 single-group {best_single.pretty_name}). In single-population rankings, "
            f"populations geographically intermediate between {best_pair.region1} and {best_pair.region2} "
            f"score artificially high because a mixed genome sits near their allele-frequency midpoint."
        )
    else:
        midpoint_explanation = (
            f"Your genome clusters tightly around {best_single.region} references "
            f"(closest single HGDP group: {best_single.pretty_name}; best 2-way refinement: "
            f"{best_pair.weight1_pct:.0f}% {best_pair.pretty1} + {best_pair.weight2_pct:.0f}% {best_pair.pretty2}, "
            f"ΔLL = {best_pair.delta_ll_vs_best_single:+,.0f})."
        )

    user_het_pct = round(100.0 * float(np.mean(m1)), 3)
    pop_het_pct = 100.0 * np.mean(2.0 * F64 * (1.0 - F64), axis=0)

    het_raw: list[tuple[str, str, str, float, bool]] = [
        ("YOU (observed)", "YOU (observed)", "You", user_het_pct, True)
    ]
    for i, pname in enumerate(pop_names):
        het_raw.append((pname, PRETTY_NAME.get(pname, pname), REGION_MAP[pname], round(float(pop_het_pct[i]), 3), False))

    het_raw.sort(key=lambda t: -t[3])
    heterozygosity_all: list[HeterozygosityEntry] = []
    user_het_rank = 1
    for rk, (pop, pretty, reg, hp, is_u) in enumerate(het_raw, 1):
        if is_u:
            user_het_rank = rk
        heterozygosity_all.append(HeterozygosityEntry(rk, pop, pretty, reg, hp, is_u))

    return matched, AncestryResults(
        n_snps=n,
        n_flipped=matched.n_flipped,
        closeness_53=closeness_53,
        top_2way_pairs=top_2way,
        top_cross_region_pairs=top_cross,
        is_admixed_midpoint=is_admixed_midpoint,
        midpoint_explanation=midpoint_explanation,
        region_proportions_pct=region_proportions_pct,
        region_ci_95_pct=region_ci_95_pct,
        continent_priors=continent_priors,
        user_het_pct=user_het_pct,
        user_het_rank=user_het_rank,
        heterozygosity_all=heterozygosity_all,
    )
