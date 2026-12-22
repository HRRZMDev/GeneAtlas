"""Dynamic 5-way continental (EUR/SAS/EAS/AFR/AMR) local-ancestry HMM & Chr X analysis."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from .ancestry import AncestryResults, HGDPMatchedData
from .parser import ParsedDNA
from .references import CONTINENT_LABELS, CONTINENT_ORDER, CONTINENT_POPS

CHR_LEN_BP: dict[str, int] = {
    "1": 249_250_621, "2": 243_199_373, "3": 198_022_430, "4": 191_154_276,
    "5": 180_915_260, "6": 171_115_067, "7": 159_138_663, "8": 146_364_022,
    "9": 141_213_431, "10": 135_534_747, "11": 135_006_516, "12": 133_851_895,
    "13": 115_169_878, "14": 107_349_540, "15": 102_531_392, "16": 90_354_753,
    "17": 81_195_210, "18": 78_077_248, "19": 59_128_983, "20": 63_025_520,
    "21": 48_129_895, "22": 51_304_566, "X": 155_270_560,
}

K_CONT = len(CONTINENT_ORDER)
DIPLOID_PAIRS: list[tuple[int, int]] = [(a, b) for a in range(K_CONT) for b in range(a, K_CONT)]
N_DIPLOID = len(DIPLOID_PAIRS)


@dataclasses.dataclass
class Tract:
    start_bp: float
    end_bp: float
    c1: str
    c2: str | None


@dataclasses.dataclass
class ChromosomePaintingResults:
    genetic_sex: str
    rate_generations: float
    n_auto_aims: int
    n_x_aims: int
    active_continents: list[str]
    tracts_by_chr: dict[str, list[Tract]]
    diploid_state_pcts: list[dict[str, Any]]
    auto_continent_pcts: dict[str, float]
    x_continent_pcts: dict[str, float]
    x_is_haploid: bool
    x_ll_hmm: float
    x_ll_pure: dict[str, float]
    x_best_pure_continent: str
    x_delta_ll_vs_pure: float
    minor_continent: str | None
    n_minor_tracts_ge2mb: int
    median_minor_tract_mb: float
    max_minor_tract_mb: float


# Below this genome-wide share a continent is treated as model noise rather than painted.
MIN_ACTIVE_PRIOR = 0.08


def _build_continental_freqs(freqs_53: np.ndarray, pop_names: list[str]) -> np.ndarray:
    cols = []
    for c in CONTINENT_ORDER:
        sub = freqs_53[:, [pop_names.index(p) for p in CONTINENT_POPS[c] if p in pop_names]]
        # 1000 Genomes columns have no chr X data (NaN); average whatever is available per SNP
        cols.append(np.nanmean(sub, axis=1) if np.isnan(sub).any() else sub.mean(axis=1))
    return np.column_stack(cols).astype(np.float64)


def _thin_aims(
    pos: np.ndarray, g: np.ndarray, c_freqs: np.ndarray, active_idxs: list[int],
    min_spacing_bp: int = 60_000, min_diff: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(pos) == 0:
        return pos, g, c_freqs

    order = np.argsort(pos)
    pos_s, g_s, f_s = pos[order], g[order], c_freqs[order]
    check_idxs = active_idxs if len(active_idxs) >= 2 else list(range(K_CONT))
    sub = f_s[:, check_idxs]
    dispersion = sub.max(axis=1) - sub.min(axis=1)

    mask = dispersion >= min_diff
    if np.sum(mask) < max(30, len(pos_s) // 40):
        mask = dispersion >= 0.04

    pos_f, g_f, f_f, disp_f = pos_s[mask], g_s[mask], f_s[mask], dispersion[mask]
    kept_indices: list[int] = []
    last_pos = -10**9
    for idx in range(len(pos_f)):
        p_cur = int(pos_f[idx])
        if p_cur - last_pos >= min_spacing_bp:
            kept_indices.append(idx)
            last_pos = p_cur
        elif kept_indices and disp_f[idx] > disp_f[kept_indices[-1]]:
            kept_indices[-1] = idx
            last_pos = p_cur

    if not kept_indices:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8), np.empty((0, K_CONT), dtype=np.float64)
    sel = np.asarray(kept_indices, dtype=np.int32)
    return pos_f[sel], g_f[sel], f_f[sel]


def _haploid_trans_5(d_morgan: float, rate_g: float, pi: np.ndarray) -> np.ndarray:
    stay = float(np.exp(-rate_g * d_morgan))
    return stay * np.eye(K_CONT) + (1.0 - stay) * pi[None, :]


def _diploid_trans_15(d_morgan: float, rate_g: float, pi: np.ndarray) -> np.ndarray:
    H = _haploid_trans_5(d_morgan, rate_g, pi)
    T = np.zeros((N_DIPLOID, N_DIPLOID), dtype=np.float64)
    for s_from, (a, b) in enumerate(DIPLOID_PAIRS):
        for s_to, (c, d) in enumerate(DIPLOID_PAIRS):
            T[s_from, s_to] = (H[a, c] * H[b, c]) if c == d else (H[a, c] * H[b, d] + H[a, d] * H[b, c])
    return T


def _run_diploid_5way_hmm(pos: np.ndarray, g: np.ndarray, c_freqs: np.ndarray, pi: np.ndarray, rate_g: float = 4.0):
    n = len(pos)
    if n == 0:
        return np.empty(0, dtype=np.int32), np.empty((0, N_DIPLOID)), 0.0

    fc = np.clip(c_freqs, 0.005, 0.995)
    em = np.zeros((n, N_DIPLOID), dtype=np.float64)
    m0, m1, m2 = (g == 0), (g == 1), (g == 2)

    for s_idx, (a, b) in enumerate(DIPLOID_PAIRS):
        pa, pb = fc[:, a], fc[:, b]
        col = np.empty(n, dtype=np.float64)
        col[m0] = (1.0 - pa[m0]) * (1.0 - pb[m0])
        col[m1] = pa[m1] * (1.0 - pb[m1]) + (1.0 - pa[m1]) * pb[m1]
        col[m2] = pa[m2] * pb[m2]
        em[:, s_idx] = col

    pi_dip = np.array([pi[a] * pi[b] * (1.0 if a == b else 2.0) for a, b in DIPLOID_PAIRS], dtype=np.float64)
    pi_dip /= pi_dip.sum()

    alpha = np.zeros((n, N_DIPLOID), dtype=np.float64)
    scale = np.zeros(n, dtype=np.float64)
    alpha[0] = pi_dip * em[0]
    scale[0] = max(float(alpha[0].sum()), 1e-300)
    alpha[0] /= scale[0]

    trans_list: list[np.ndarray] = []
    for i in range(1, n):
        T = _diploid_trans_15(max(float(pos[i] - pos[i - 1]) / 1e8, 1e-6), rate_g, pi)
        trans_list.append(T)
        alpha[i] = (alpha[i - 1] @ T) * em[i]
        scale[i] = max(float(alpha[i].sum()), 1e-300)
        alpha[i] /= scale[i]

    loglik = float(np.sum(np.log(scale)))
    beta = np.zeros((n, N_DIPLOID), dtype=np.float64)
    beta[-1] = 1.0
    for i in range(n - 2, -1, -1):
        beta[i] = (trans_list[i] @ (em[i + 1] * beta[i + 1])) / scale[i + 1]

    post = alpha * beta
    post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-300)
    return np.argmax(post, axis=1), post, loglik


def _run_haploid_5way_hmm(pos: np.ndarray, g: np.ndarray, c_freqs: np.ndarray, pi: np.ndarray, rate_g: float = 4.0):
    n = len(pos)
    if n == 0:
        return np.empty(0, dtype=np.int32), np.empty((0, K_CONT)), 0.0, {c: 0.0 for c in CONTINENT_ORDER}

    fc = np.clip(c_freqs, 0.005, 0.995)
    em = np.where(g[:, None] == 1, fc, 1.0 - fc)

    alpha = np.zeros((n, K_CONT), dtype=np.float64)
    scale = np.zeros(n, dtype=np.float64)
    alpha[0] = pi * em[0]
    scale[0] = max(float(alpha[0].sum()), 1e-300)
    alpha[0] /= scale[0]

    trans_list: list[np.ndarray] = []
    for i in range(1, n):
        T = _haploid_trans_5(max(float(pos[i] - pos[i - 1]) / 1e8, 1e-6), rate_g, pi)
        trans_list.append(T)
        alpha[i] = (alpha[i - 1] @ T) * em[i]
        scale[i] = max(float(alpha[i].sum()), 1e-300)
        alpha[i] /= scale[i]

    loglik = float(np.sum(np.log(scale)))
    beta = np.zeros((n, K_CONT), dtype=np.float64)
    beta[-1] = 1.0
    for i in range(n - 2, -1, -1):
        beta[i] = (trans_list[i] @ (em[i + 1] * beta[i + 1])) / scale[i + 1]

    post = alpha * beta
    post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-300)
    ll_pure = {CONTINENT_ORDER[k]: round(float(np.sum(np.log(em[:, k]))), 2) for k in range(K_CONT)}
    return np.argmax(post, axis=1), post, round(loglik, 2), ll_pure


def _extract_diploid_tracts(pos: np.ndarray, states: np.ndarray) -> list[Tract]:
    tracts: list[Tract] = []
    if len(pos) == 0:
        return tracts
    cur_s, start = int(states[0]), float(pos[0])
    for i in range(1, len(pos)):
        s_i = int(states[i])
        if s_i != cur_s:
            mid = 0.5 * (float(pos[i - 1]) + float(pos[i]))
            a, b = DIPLOID_PAIRS[cur_s]
            tracts.append(Tract(start, mid, CONTINENT_ORDER[a], CONTINENT_ORDER[b]))
            cur_s, start = s_i, mid
    a, b = DIPLOID_PAIRS[cur_s]
    tracts.append(Tract(start, float(pos[-1]), CONTINENT_ORDER[a], CONTINENT_ORDER[b]))
    return tracts


def _extract_haploid_tracts(pos: np.ndarray, states: np.ndarray) -> list[Tract]:
    tracts: list[Tract] = []
    if len(pos) == 0:
        return tracts
    cur_s, start = int(states[0]), float(pos[0])
    for i in range(1, len(pos)):
        s_i = int(states[i])
        if s_i != cur_s:
            mid = 0.5 * (float(pos[i - 1]) + float(pos[i]))
            tracts.append(Tract(start, mid, CONTINENT_ORDER[cur_s], None))
            cur_s, start = s_i, mid
    tracts.append(Tract(start, float(pos[-1]), CONTINENT_ORDER[cur_s], None))
    return tracts


def paint_chromosomes(
    dna: ParsedDNA, matched: HGDPMatchedData, ancestry: AncestryResults, rate_g: float = 4.0
) -> ChromosomePaintingResults:
    raw_priors = np.array([ancestry.continent_priors.get(c, 0.0) for c in CONTINENT_ORDER], dtype=np.float64)
    active_idxs = [i for i, w in enumerate(raw_priors) if w >= MIN_ACTIVE_PRIOR] or [int(np.argmax(raw_priors))]

    # Continents below the threshold are removed from the HMM entirely (prior 0): at a tiny
    # non-zero prior, short noisy stretches (e.g. the HLA region) still get painted as them.
    pi = np.zeros(len(raw_priors), dtype=np.float64)
    pi[active_idxs] = np.asarray(raw_priors, dtype=np.float64)[active_idxs]
    pi /= pi.sum()
    pi /= pi.sum()
    active_continents = [CONTINENT_ORDER[i] for i in sorted(active_idxs, key=lambda idx: -pi[idx])]

    auto_cfreqs = _build_continental_freqs(matched.auto_freqs, matched.pop_names)
    x_cfreqs = (
        _build_continental_freqs(matched.x_freqs, matched.pop_names)
        if len(matched.x_pos) > 0
        else np.zeros((0, K_CONT), dtype=np.float64)
    )

    tracts_by_chr: dict[str, list[Tract]] = {}
    diploid_bp = {pair: 0.0 for pair in DIPLOID_PAIRS}
    auto_cont_bp = {c: 0.0 for c in CONTINENT_ORDER}
    n_auto_aims = 0

    major_cont = active_continents[0]
    minor_cont = active_continents[1] if len(active_continents) >= 2 else None
    minor_tract_lengths_mb: list[float] = []

    for c_num in range(1, 23):
        c_str = str(c_num)
        mask = matched.auto_chrom == c_num
        p_t, g_t, f_t = _thin_aims(matched.auto_pos[mask], matched.auto_g_anc[mask], auto_cfreqs[mask], active_idxs)
        n_auto_aims += len(p_t)
        states, _, _ = _run_diploid_5way_hmm(p_t, g_t, f_t, pi, rate_g=rate_g)
        c_tracts = _extract_diploid_tracts(p_t, states)
        tracts_by_chr[c_str] = c_tracts

        for tr in c_tracts:
            span = max(tr.end_bp - tr.start_bp, 0.0)
            a_idx = CONTINENT_ORDER.index(tr.c1)
            b_idx = CONTINENT_ORDER.index(tr.c2 or tr.c1)
            diploid_bp[(min(a_idx, b_idx), max(a_idx, b_idx))] += span
            auto_cont_bp[tr.c1] += 0.5 * span
            auto_cont_bp[tr.c2 or tr.c1] += 0.5 * span
            if minor_cont and (tr.c1 == minor_cont or tr.c2 == minor_cont) and span >= 2_000_000:
                minor_tract_lengths_mb.append(round(span / 1e6, 2))
            elif minor_cont is None and (tr.c1 != major_cont or tr.c2 != major_cont) and span >= 2_000_000:
                minor_tract_lengths_mb.append(round(span / 1e6, 2))

    tot_auto_bp = max(sum(diploid_bp.values()), 1.0)
    diploid_state_pcts: list[dict[str, Any]] = []
    for a, b in DIPLOID_PAIRS:
        pct = 100.0 * diploid_bp[(a, b)] / tot_auto_bp
        if pct >= 0.05 or (a in active_idxs and b in active_idxs):
            ca, cb = CONTINENT_ORDER[a], CONTINENT_ORDER[b]
            label = (
                f"Both copies {CONTINENT_LABELS[ca]}"
                if ca == cb
                else f"One {CONTINENT_LABELS[ca]} + one {CONTINENT_LABELS[cb]} copy"
            )
            diploid_state_pcts.append({"c1": ca, "c2": cb, "label": label, "pct": round(pct, 2)})
    diploid_state_pcts.sort(key=lambda d: -d["pct"])

    auto_continent_pcts = {c: round(100.0 * auto_cont_bp[c] / tot_auto_bp, 2) for c in CONTINENT_ORDER}

    x_is_haploid = dna.genetic_sex == "XY"
    xp_t, xg_t, xf_t = _thin_aims(matched.x_pos, matched.x_g_anc, x_cfreqs, active_idxs)
    n_x_aims = len(xp_t)

    x_cont_bp = {c: 0.0 for c in CONTINENT_ORDER}
    if x_is_haploid:
        x_states, _, x_ll_hmm, x_ll_pure = _run_haploid_5way_hmm(xp_t, xg_t, xf_t, pi, rate_g=rate_g)
        x_tracts = _extract_haploid_tracts(xp_t, x_states)
        for tr in x_tracts:
            x_cont_bp[tr.c1] += max(tr.end_bp - tr.start_bp, 0.0)
    else:
        x_states, _, x_ll_raw = _run_diploid_5way_hmm(xp_t, xg_t, xf_t, pi, rate_g=rate_g)
        x_ll_hmm = round(x_ll_raw, 2)
        x_tracts = _extract_diploid_tracts(xp_t, x_states)
        for tr in x_tracts:
            span = max(tr.end_bp - tr.start_bp, 0.0)
            x_cont_bp[tr.c1] += 0.5 * span
            x_cont_bp[tr.c2 or tr.c1] += 0.5 * span
        fc_x = np.clip(xf_t, 0.005, 0.995)
        x_ll_pure = {}
        for k, c_code in enumerate(CONTINENT_ORDER):
            if len(xg_t) == 0:
                x_ll_pure[c_code] = 0.0
            else:
                pk = fc_x[:, k]
                ll_k = (
                    2.0 * np.log(1.0 - pk[xg_t == 0]).sum()
                    + np.log(2.0 * pk[xg_t == 1] * (1.0 - pk[xg_t == 1])).sum()
                    + 2.0 * np.log(pk[xg_t == 2]).sum()
                )
                x_ll_pure[c_code] = round(float(ll_k), 2)

    tracts_by_chr["X"] = x_tracts
    tot_x_bp = max(sum(x_cont_bp.values()), 1.0)
    x_continent_pcts = (
        {c: round(100.0 * x_cont_bp[c] / tot_x_bp, 2) for c in CONTINENT_ORDER}
        if n_x_aims > 0
        else {c: 0.0 for c in CONTINENT_ORDER}
    )

    if n_x_aims > 0:
        best_pure_c = max(x_ll_pure, key=lambda k: x_ll_pure[k])
        delta_x = round(x_ll_hmm - x_ll_pure[best_pure_c], 2)
    else:
        best_pure_c = major_cont
        delta_x = 0.0

    return ChromosomePaintingResults(
        genetic_sex=dna.genetic_sex, rate_generations=rate_g, n_auto_aims=n_auto_aims, n_x_aims=n_x_aims,
        active_continents=active_continents, tracts_by_chr=tracts_by_chr, diploid_state_pcts=diploid_state_pcts,
        auto_continent_pcts=auto_continent_pcts, x_continent_pcts=x_continent_pcts, x_is_haploid=x_is_haploid,
        x_ll_hmm=x_ll_hmm, x_ll_pure=x_ll_pure, x_best_pure_continent=best_pure_c, x_delta_ll_vs_pure=delta_x,
        minor_continent=minor_cont, n_minor_tracts_ge2mb=len(minor_tract_lengths_mb),
        median_minor_tract_mb=round(float(np.median(minor_tract_lengths_mb)), 2) if minor_tract_lengths_mb else 0.0,
        max_minor_tract_mb=round(float(np.max(minor_tract_lengths_mb)), 2) if minor_tract_lengths_mb else 0.0,
    )
