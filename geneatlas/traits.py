"""Non-medical phenotypical traits, archaic (Neanderthal/Denisovan) tag SNPs, and selection sweeps."""

from __future__ import annotations

import dataclasses

from .parser import ParsedDNA


@dataclasses.dataclass
class TraitEntry:
    category: str
    trait_name: str
    genes: str
    snps_display: str
    interpretation: str
    confidence: str


@dataclasses.dataclass
class ArchaicEntry:
    locus: str
    rsid: str
    genotype: str
    copies: int | None
    origin: str
    description: str


@dataclasses.dataclass
class SweepEntry:
    locus: str
    snps_display: str
    sweep_context: str
    status: str


@dataclasses.dataclass
class TraitsAndArchaicResults:
    traits: list[TraitEntry]
    archaic_markers: list[ArchaicEntry]
    selection_sweeps: list[SweepEntry]


def _gt_str(dna: ParsedDNA, rsid: str) -> str | None:
    rec = dna.all_snps.get(rsid)
    if rec is None:
        return None
    _, _, a1, a2 = rec
    return "".join(sorted((a1, a2))) if a1 in "ACGT" and a2 in "ACGT" else (a1 + a2)


def _count_allele(dna: ParsedDNA, rsid: str, target: str) -> int | None:
    rec = dna.all_snps.get(rsid)
    if rec is None:
        return None
    _, _, a1, a2 = rec
    return (1 if a1 == target else 0) + (1 if a2 == target else 0)


def _fmt_snp(dna: ParsedDNA, rsid: str) -> str | None:
    gt = _gt_str(dna, rsid)
    return f"{rsid} {gt}" if gt is not None else None


def _eval_pigmentation(dna: ParsedDNA) -> list[TraitEntry]:
    out: list[TraitEntry] = []
    g_herc = _count_allele(dna, "rs12913832", "G")
    t_oca2 = _count_allele(dna, "rs1800407", "T")
    snps_eye = [s for s in (_fmt_snp(dna, "rs12913832"), _fmt_snp(dna, "rs1800407"), _fmt_snp(dna, "rs12896399")) if s]
    if g_herc is not None:
        if g_herc == 2:
            interp = "Homozygous GG at the primary HERC2 enhancer switch: strongly favors blue, gray, or green-blue eyes."
        elif g_herc == 1:
            shift = " with an OCA2 green/hazel modifier allele (rs1800407 T)" if (t_oca2 and t_oca2 >= 1) else ""
            interp = f"Heterozygous AG at HERC2{shift}: carries one brown-eye allele (A) and one blue/light allele (G); typically brown, hazel, or green-hazel eyes."
        else:
            interp = "Homozygous AA at the primary HERC2 eye-color switch: strongly predicts brown eyes."
        out.append(TraitEntry("Pigmentation", "Eye color switch", "HERC2 / OCA2", ", ".join(snps_eye), interp, "High"))

    a_24 = _count_allele(dna, "rs1426654", "A")
    g_45 = _count_allele(dna, "rs16891982", "G")
    snps_skin = [s for s in (_fmt_snp(dna, "rs1426654"), _fmt_snp(dna, "rs16891982")) if s]
    if snps_skin:
        if a_24 == 2 and g_45 == 2:
            interp = "Homozygous derived at both major West Eurasian light-pigmentation loci (SLC24A5 AA + SLC45A2 GG)."
        elif a_24 == 2 and (g_45 in (0, 1)):
            interp = f"Homozygous derived at SLC24A5 (AA) and {'heterozygous' if g_45 == 1 else 'ancestral'} at SLC45A2: typical of Mediterranean, West Asian, or South Asian profiles."
        elif a_24 == 1:
            interp = "Heterozygous at SLC24A5 (AG), consistent with intermediate melanin tone."
        else:
            interp = "Carries ancestral darker-pigmentation alleles at SLC24A5 / SLC45A2."
        out.append(TraitEntry("Pigmentation", "Melanin & skin tone", "SLC24A5, SLC45A2", ", ".join(snps_skin), interp, "High"))

    mc1r_snps = [("rs1805007", "T"), ("rs1805008", "T"), ("rs1805009", "C")]
    red_copies, tested_mc1r = 0, []
    for rs, der in mc1r_snps:
        cnt = _count_allele(dna, rs, der)
        if cnt is not None:
            red_copies += cnt
            tested_mc1r.append(_fmt_snp(dna, rs) or rs)
    irf4_t = _count_allele(dna, "rs12203592", "T")
    if irf4_t is not None:
        tested_mc1r.append(_fmt_snp(dna, "rs12203592") or "rs12203592")
    if tested_mc1r:
        freck = " plus IRF4 freckling/sun-sensitivity allele (T)" if (irf4_t and irf4_t >= 1) else " and ancestral at IRF4 (lower freckling tendency)"
        if red_copies >= 2:
            interp = f"Carries {red_copies} high-penetrance MC1R red-hair alleles: strong likelihood of red/auburn hair and fair, freckle-prone skin{freck}."
        elif red_copies == 1:
            interp = f"Single MC1R red-hair carrier allele (1 copy): typically non-red hair with fairer/warm-undertone skin{freck}."
        else:
            interp = f"Zero copies of the three major MC1R red-hair variants{freck}."
        out.append(TraitEntry("Pigmentation", "Red hair & freckling", "MC1R, IRF4", ", ".join(tested_mc1r), interp, "High"))
    return out


def _eval_abo(dna: ParsedDNA) -> TraitEntry | None:
    rec_o = dna.all_snps.get("rs8176719")
    b_46 = _count_allele(dna, "rs8176746", "T")
    b_47 = _count_allele(dna, "rs8176747", "C")
    n_b = b_46 if b_46 is not None else b_47
    snps_used = [s for s in (_fmt_snp(dna, "rs8176719"), _fmt_snp(dna, "rs8176746"), _fmt_snp(dna, "rs8176747")) if s]

    if rec_o is not None and n_b is not None:
        _, _, a1, a2 = rec_o
        n_del = (1 if a1 in {"D", "-"} else 0) + (1 if a2 in {"D", "-"} else 0)
        n_func = 2 - n_del
        if n_func == 0:
            btype, detail = "Type O (O/O)", "Homozygous for the exon-6 frameshift deletion (c.261delG)."
        elif n_func == 1:
            btype = "Type B (likely B/O carrier)" if n_b >= 1 else "Type A (likely A/O carrier)"
            detail = "One intact ABO copy and one O frameshift deletion copy."
        else:
            btype = "Type A (likely A/A)" if n_b == 0 else ("Type AB (A/B)" if n_b == 1 else "Type B (B/B)")
            detail = "Two intact functional ABO transferase copies."
        return TraitEntry(
            "Blood & Physiology", "ABO blood group", "ABO (chr9q34.2)", ", ".join(snps_used),
            f"Predicted {btype}. {detail} (Educational only — Rh +/- is not typed reliably on SNP chips; confirm clinically.)",
            "High (~98%)",
        )

    n_o_proxy = _count_allele(dna, "rs505922", "T")
    if n_o_proxy is not None and n_b is not None:
        p_snps = [s for s in (_fmt_snp(dna, "rs505922"), _fmt_snp(dna, "rs8176746")) if s]
        n_func = 2 - n_o_proxy
        pred = "Likely Type O" if n_func == 0 else ("Likely Type A" if n_b == 0 else ("Likely Type AB" if (n_func == 2 and n_b == 1) else "Likely Type B"))
        return TraitEntry("Blood & Physiology", "ABO blood group (LD proxy)", "ABO", ", ".join(p_snps), f"{pred} inferred via LD tag rs505922 + rs8176746.", "Moderate (proxy)")
    return None


def analyze_traits_and_archaic(dna: ParsedDNA) -> TraitsAndArchaicResults:
    traits: list[TraitEntry] = []
    traits.extend(_eval_pigmentation(dna))
    abo = _eval_abo(dna)
    if abo is not None:
        traits.append(abo)

    lct_a = _count_allele(dna, "rs4988235", "A")
    lct_snps = [s for s in (_fmt_snp(dna, "rs4988235"), _fmt_snp(dna, "rs182549")) if s]
    if lct_a is not None:
        interp = (
            "Homozygous lactase persistent (two copies of −13910*T): continues producing intestinal lactase in adulthood."
            if lct_a == 2
            else ("Heterozygous lactase persistent (one dominant −13910*T copy): typically able to digest dairy lactose in adulthood."
                  if lct_a == 1
                  else "Ancestral non-persistent at the Eurasian −13910C>T enhancer.")
        )
        traits.append(TraitEntry("Diet & Metabolism", "Adult lactase persistence", "MCM6 / LCT", ", ".join(lct_snps), interp, "Very high"))

    t1, t2, t3 = _count_allele(dna, "rs713598", "G"), _count_allele(dna, "rs1726866", "C"), _count_allele(dna, "rs10246939", "C")
    tas_snps = [s for s in (_fmt_snp(dna, "rs713598"), _fmt_snp(dna, "rs1726866"), _fmt_snp(dna, "rs10246939")) if s]
    if tas_snps:
        counts = [c for c in (t1, t2, t3) if c is not None]
        avg_p = sum(counts) / len(counts)
        interp = (
            "Homozygous PAV/PAV ('supertaster'): strongly perceives bitter PTC/PROP compounds in brassicas and tonic water."
            if avg_p >= 1.7
            else ("Heterozygous PAV/AVI (medium bitter taster): perceives bitter PTC/PROP compounds clearly."
                  if avg_p >= 0.7
                  else "Homozygous AVI/AVI ('non-taster' at TAS2R38): bitter PTC/PROP compounds taste milder.")
        )
        traits.append(TraitEntry("Sensory & Taste", "Bitter / PTC taste receptor", "TAS2R38", ", ".join(tas_snps), interp, "High"))

    or5_g = _count_allele(dna, "rs6591536", "G")
    if or5_g is not None:
        interp = (
            "Carries the high-sensitivity β-ionone allele (G): readily perceives sweet floral/violet aroma notes (Jaeger et al. 2013)."
            if or5_g >= 1
            else "Homozygous AA (N183D): ~100-fold lower olfactory sensitivity to β-ionone floral/violet aroma."
        )
        traits.append(TraitEntry("Sensory & Taste", "Floral / violet scent perception", "OR5A1", _fmt_snp(dna, "rs6591536") or "", interp, "High"))

    asp_a = _count_allele(dna, "rs4481887", "A")
    if asp_a is not None:
        interp = "Higher ability to detect asparagus sulfur metabolites." if asp_a == 2 else ("Intermediate asparagus odor detection." if asp_a == 1 else "Homozygous GG: statistically less likely to smell asparagus metabolites.")
        traits.append(TraitEntry("Sensory & Taste", "Asparagus odor detection", "OR2M7", _fmt_snp(dna, "rs4481887") or "", interp, "Moderate"))

    cil_a = _count_allele(dna, "rs72921001", "A")
    if cil_a is not None:
        interp = "Carries the A allele associated with perceiving cilantro aldehydes as soapy." if cil_a >= 1 else "Homozygous CC: typical non-soapy cilantro perception."
        traits.append(TraitEntry("Sensory & Taste", "Cilantro / coriander perception", "OR6A2", _fmt_snp(dna, "rs72921001") or "", interp, "Moderate"))

    cyp_a = _count_allele(dna, "rs762551", "A")
    if cyp_a is not None:
        interp = "Fast caffeine metabolizer (AA)." if cyp_a == 2 else ("Intermediate caffeine metabolizer (AC)." if cyp_a == 1 else "Slower caffeine metabolizer (CC).")
        traits.append(TraitEntry("Diet & Metabolism", "Caffeine clearance speed", "CYP1A2", _fmt_snp(dna, "rs762551") or "", interp, "High"))

    adh_t, aldh_a = _count_allele(dna, "rs1229984", "T"), _count_allele(dna, "rs671", "A")
    alc_snps = [s for s in (_fmt_snp(dna, "rs1229984"), _fmt_snp(dna, "rs671")) if s]
    if alc_snps:
        parts = []
        if adh_t is not None:
            parts.append("rapid ethanol conversion (ADH1B His48)" if adh_t >= 1 else "typical ADH1B ethanol oxidation")
        if aldh_a is not None:
            parts.append("carries ALDH2*2 alcohol-flush variant" if aldh_a >= 1 else "no ALDH2 alcohol-flush variant")
        traits.append(TraitEntry("Diet & Metabolism", "Alcohol metabolism enzymes", "ADH1B, ALDH2", ", ".join(alc_snps), "; ".join(parts).capitalize() + ".", "High"))

    act_c = _count_allele(dna, "rs1815739", "C")
    if act_c is not None:
        interp = "Homozygous RR (CC): two functional fast-twitch α-actinin-3 copies (sprint/power)." if act_c == 2 else ("Heterozygous RX (CT): mixed sprint/power & endurance profile." if act_c == 1 else "Homozygous XX (TT): endurance-shifted fast-twitch muscle metabolism.")
        traits.append(TraitEntry("Blood & Physiology", "Fast-twitch muscle protein (R577X)", "ACTN3", _fmt_snp(dna, "rs1815739") or "", interp, "High"))

    abc_c = _count_allele(dna, "rs17822931", "C")
    if abc_c is not None:
        interp = "Wet earwax & typical apocrine transport (standard across Europe, South Asia, Middle East & Africa)." if abc_c >= 1 else "Homozygous TT: dry earwax and low underarm odor (East Asian / Native American derived variant)."
        traits.append(TraitEntry("Blood & Physiology", "Earwax type & apocrine secretion", "ABCC11", _fmt_snp(dna, "rs17822931") or "", interp, "Very high"))

    ach_c = _count_allele(dna, "rs10427255", "C")
    if ach_c is not None:
        interp = f"Carries {ach_c} copy/copies of the C allele linked to sneezing in bright sunlight." if ach_c >= 1 else "Homozygous TT: lower genetic propensity for photic sun-sneeze reflex."
        traits.append(TraitEntry("Neuro & Reflexes", "Photic sneeze reflex ('ACHOO')", "ZEB2 / 2q22.3", _fmt_snp(dna, "rs10427255") or "", interp, "Moderate"))

    miso_g = _count_allele(dna, "rs2937573", "G")
    if miso_g is not None:
        interp = f"Carries {miso_g} copy/copies of the TENM2 GWAS marker linked to chewing-sound sensitivity (misophonia)." if miso_g >= 1 else "Homozygous AA: lower statistical tendency at TENM2 for misophonia sensitivity."
        traits.append(TraitEntry("Neuro & Reflexes", "Sound / chewing sensitivity marker", "TENM2", _fmt_snp(dna, "rs2937573") or "", interp, "Low (polygenic)"))

    tchh_t, edar_g, pax3_g = _count_allele(dna, "rs11803731", "T"), _count_allele(dna, "rs3827760", "G"), _count_allele(dna, "rs7559271", "G")
    morph_snps = [s for s in (_fmt_snp(dna, "rs11803731"), _fmt_snp(dna, "rs3827760"), _fmt_snp(dna, "rs7559271")) if s]
    if morph_snps:
        m_notes = []
        if tchh_t is not None:
            m_notes.append("wavier European hair allele at TCHH" if tchh_t >= 1 else "straighter-hair A allele at TCHH")
        if edar_g is not None:
            m_notes.append(f"{edar_g} copy/copies of East Asian thick-hair EDAR V370A" if edar_g >= 1 else "ancestral at EDAR")
        if pax3_g is not None:
            m_notes.append("higher nasal-bridge prominence (GG) at PAX3" if pax3_g == 2 else ("intermediate PAX3 nose-bridge (AG)" if pax3_g == 1 else "lower PAX3 nose-bridge (AA)"))
        traits.append(TraitEntry("Hair & Appearance", "Hair texture & facial markers", "TCHH, EDAR, PAX3", ", ".join(morph_snps), "; ".join(m_notes).capitalize() + ".", "Low–Moderate"))

    clk_g, tox_g = _count_allele(dna, "rs1801260", "G"), _count_allele(dna, "rs12927162", "G")
    chr_snps = [s for s in (_fmt_snp(dna, "rs1801260"), _fmt_snp(dna, "rs12927162")) if s]
    if chr_snps:
        interp = "Slight eveningness nudge across tested circadian markers." if ((clk_g or 0) + (tox_g or 0)) >= 3 else "Balanced circadian markers with no strong single-gene shift."
        traits.append(TraitEntry("Neuro & Reflexes", "Circadian chronotype markers", "CLOCK, TOX3", ", ".join(chr_snps), interp, "Low (polygenic)"))

    ARCHAIC_CATALOG = [
        ("BNC2 (chr 9)", "rs2153271", "T", "Neanderthal", "Neanderthal skin-pigmentation & freckling enhancer haplotype (Vernot & Akey 2014)."),
        ("TLR1–TLR6–TLR10 (chr 4)", "rs4833095", "T", "Neanderthal / Archaic", "Innate-immunity Toll-like receptor haplotype shaped by archaic introgression (Dannemann et al. 2016)."),
        ("OAS1 (chr 12)", "rs10774671", "G", "Neanderthal", "Neanderthal antiviral splice-acceptor variant encoding the p46 OAS1 isoform."),
        ("STAT2 (chr 12)", "rs2066807", "G", "Neanderthal", "Neanderthal interferon-signaling STAT2 haplotype (Mendez et al. 2012)."),
        ("LZTFL1 / 3p21.31 (chr 3)", "rs10490770", "C", "Neanderthal", "Core chr 3p21.31 Neanderthal haplotype (~30% in South Asia, ~8% in Europe; Zeberg & Pääbo 2020)."),
        ("POU2F3 (chr 11)", "rs3738182", "G", "Neanderthal", "Neanderthal epidermal keratinocyte differentiation haplotype."),
        ("EPAS1 (chr 2)", "rs1868092", "G", "Denisovan", "High-altitude Tibetan/Himalayan Denisovan hypoxia-response haplotype tag (Huerta-Sánchez et al. 2014)."),
    ]
    archaic_out = []
    for locus, rs, arch_al, origin, desc in ARCHAIC_CATALOG:
        gt, cnt = _gt_str(dna, rs), _count_allele(dna, rs, arch_al)
        if gt is not None and cnt is not None:
            archaic_out.append(ArchaicEntry(locus, rs, gt, cnt, origin, f"Archaic allele ({arch_al}): {cnt} copy/copies. {desc}"))

    SWEEP_CATALOG = [
        ("FADS1 / FADS2 (chr 11)", [("rs174546", "C"), ("rs174537", "G")], "Neolithic farming diet omega-3/6 fatty-acid desaturase sweep (Mathieson et al. 2015)"),
        ("TRPM8 (chr 2)", [("rs10166942", "T")], "Cold-temperature sensory ion-channel sweep in higher-latitude Eurasia (Key et al. 2018)"),
        ("MCM6 / LCT (chr 2)", [("rs4988235", "A")], "Bronze Age steppe-linked adult lactase persistence (milk digestion) selective sweep"),
        ("SLC24A5 (chr 15)", [("rs1426654", "A")], "West Eurasian & South Asian light-skin UV adaptation sweep"),
        ("SLC45A2 (chr 5)", [("rs16891982", "G")], "Holocene European light-skin & hair pigmentation selective sweep"),
        ("TLR1–6–10 (chr 4)", [("rs4833095", "T")], "Eurasian innate-immune microbial-sensing selective sweep"),
        ("HERC2 / OCA2 (chr 15)", [("rs12913832", "G")], "European blue & light eye-color sweep"),
        ("KITLG (chr 12)", [("rs12821256", "C")], "Northern Eurasian blond/light hair-follicle enhancer sweep (Guenther et al. 2014)"),
        ("EDAR (chr 2)", [("rs3827760", "G")], "East Asian & Native American hair thickness & sweat-gland density sweep"),
        ("ABCC11 (chr 16)", [("rs17822931", "T")], "Northeast Asian dry-earwax & apocrine adaptation sweep"),
        ("ACKR1 / Duffy (chr 1)", [("rs2814778", "C")], "Sub-Saharan African erythrocyte Duffy-null Plasmodium vivax resistance sweep"),
    ]
    sweeps_out = []
    for locus, markers, context in SWEEP_CATALOG:
        disp_parts, counts = [], []
        for rs, der_al in markers:
            s, c = _fmt_snp(dna, rs), _count_allele(dna, rs, der_al)
            if s is not None and c is not None:
                disp_parts.append(s)
                counts.append(c)
        if disp_parts:
            c0 = counts[0]
            st = "Homozygous derived (2 copies)" if c0 == 2 else ("Heterozygous (1 derived copy)" if c0 == 1 else "Ancestral (0 derived copies)")
            sweeps_out.append(SweepEntry(locus, ", ".join(disp_parts), context, st))

    return TraitsAndArchaicResults(traits=traits, archaic_markers=archaic_out, selection_sweeps=sweeps_out)
