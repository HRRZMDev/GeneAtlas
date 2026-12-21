"""Non-medical phenotypical traits, archaic introgression tags, and evolutionary sweeps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .parser import RawGenome


@dataclass
class TraitsAndSweeps:
    traits: List[dict]
    abo_summary: dict
    archaic: List[dict]
    sweeps: List[dict]


def _gt_str(genome: RawGenome, rsid: str) -> str:
    rec = genome.snps.get(rsid)
    if rec is None:
        return ""
    return rec[2] + rec[3]


def _count_allele(gt: str, target: str) -> int:
    return sum(1 for ch in gt if ch == target)


def _interpret_abo(genome: RawGenome) -> dict:
    """Infer likely ABO blood group from standard tag SNPs (non-clinical, educational)."""
    gt_505 = _gt_str(genome, "rs505922")   # C = non-O (A/B) tag, T = O tag (high LD with rs8176719)
    gt_746 = _gt_str(genome, "rs8176746")  # T (on + strand) = B allele, G = A/O allele
    gt_719 = _gt_str(genome, "rs8176719")  # direct O deletion (I/D) if present on chip

    if not gt_505 and not gt_719:
        return {
            "called": False,
            "prediction": "Not genotyped on this chip",
            "markers": "rs505922 / rs8176719 missing",
            "confidence": "N/A",
        }

    # Determine O vs non-O copies
    if gt_719 and any(c in gt_719 for c in ("I", "D", "G", "-")):
        o_copies = sum(1 for c in gt_719 if c in ("D", "-"))
        marker_note = f"rs8176719={gt_719}"
    else:
        o_copies = _count_allele(gt_505, "T")
        marker_note = f"rs505922={gt_505}"

    b_copies = _count_allele(gt_746, "T") if gt_746 else 0
    if gt_746:
        marker_note += f", rs8176746={gt_746}"

    if o_copies == 2:
        pred = "Likely Type O (OO)"
    elif o_copies == 1:
        pred = "Likely Type B (BO)" if b_copies >= 1 else "Likely Type A (AO)"
    else:
        if b_copies == 2:
            pred = "Likely Type B (BB)"
        elif b_copies == 1:
            pred = "Likely Type AB"
        else:
            pred = "Likely Type A (AA)"

    return {
        "called": True,
        "prediction": pred,
        "markers": marker_note,
        "confidence": "High (tag-SNP proxy; confirm via serology for medical use)",
    }


# (rsid, category, gene, trait_name, effect_allele, high_desc, het_desc, low_desc, confidence)
TRAIT_DEFINITIONS: List[Tuple[str, str, str, str, str, str, str, str, str]] = [
    # Pigmentation (HIrisPlex-S core)
    ("rs12913832", "Pigmentation", "HERC2 / OCA2", "Primary eye color switch", "G",
     "Likely blue or light gray/green eyes (homozygous light allele)",
     "Intermediate / hazel, green, or light brown eyes (1 light + 1 brown allele)",
     "Likely brown eyes (homozygous ancestral brown allele)", "High"),
    ("rs1800407", "Pigmentation", "OCA2", "Eye color modifier", "T",
     "Stronger green/hazel shift (2 modifier copies)",
     "Mild green/hazel shift (1 modifier copy)",
     "Typical baseline (no green/hazel modifier)", "Moderate"),
    ("rs1426654", "Pigmentation", "SLC24A5", "Skin pigmentation (West Eurasian/S. Asian)", "A",
     "Homozygous light-skin derived allele (standard across Europe & South Asia)",
     "Heterozygous (1 derived light + 1 ancestral allele)",
     "Homozygous ancestral darker-skin allele", "High"),
    ("rs16891982", "Pigmentation", "SLC45A2", "Skin & hair pigmentation (European)", "G",
     "Homozygous European light-pigmentation derived allele",
     "Heterozygous (intermediate pigmentation tendency)",
     "Homozygous ancestral darker-pigmentation allele", "High"),
    ("rs12203592", "Pigmentation", "IRF4", "Freckling & sun sensitivity", "T",
     "Higher freckling, sun sensitivity & lighter hair tendency (2 copies)",
     "Moderate freckling / sun sensitivity tendency (1 copy)",
     "Lower freckling tendency (ancestral CC)", "High"),
    ("rs1805007", "Pigmentation", "MC1R (R151C)", "Red hair & fair skin variant #1", "T",
     "Strong red-hair / very fair skin variant (2 copies)",
     "Carrier of 1 red-hair / freckling allele",
     "No R151C red-hair allele", "High"),
    ("rs1805008", "Pigmentation", "MC1R (R160W)", "Red hair & fair skin variant #2", "T",
     "Strong red-hair / fair skin variant (2 copies)",
     "Carrier of 1 red-hair / freckling allele",
     "No R160W red-hair allele", "High"),
    # Taste, Smell & Diet
    ("rs4988235", "Taste & Diet", "MCM6 / LCT", "Adult lactase persistence (milk digestion)", "A",
     "Lactase persistent — digests dairy comfortably as an adult (2 copies)",
     "Lactase persistent — digests dairy comfortably as an adult (dominant, 1 copy)",
     "Ancestral lactase non-persistent (adult lactose intolerance tendency)", "High"),
    ("rs713598", "Taste & Diet", "TAS2R38 (A49P)", "Bitter / PTC tasting", "G",
     "Strong bitter / PTC taster (2 taster copies)",
     "Moderate bitter / PTC taster (1 taster copy)",
     "Non-taster for PTC / certain bitter greens", "High"),
    ("rs6591536", "Taste & Diet", "OR5A1", "Floral / violet scent (beta-ionone)", "G",
     "Sensitive to floral / violet aroma (beta-ionone)",
     "Sensitive to floral / violet aroma (1 sensitive copy)",
     "Less sensitive to floral / violet beta-ionone scent", "High"),
    ("rs4481887", "Taste & Diet", "OR2M7", "Asparagus odor detection", "A",
     "More likely to smell asparagus metabolites in urine (2 copies)",
     "Moderately likely to smell asparagus metabolites (1 copy)",
     "Less likely to detect asparagus odor", "High"),
    ("rs72921001", "Taste & Diet", "OR6A2", "Cilantro / coriander soapy taste", "A",
     "Higher tendency for cilantro to taste soapy (2 copies)",
     "Mildly increased soapy-cilantro tendency (1 copy)",
     "Typical herbal cilantro perception", "Moderate"),
    # Metabolism, Physiology & Sensory
    ("rs762551", "Metabolism & Physiology", "CYP1A2", "Caffeine metabolism speed", "A",
     "Fast caffeine metabolizer (AA)",
     "Moderate / slower caffeine metabolizer (AC)",
     "Slower caffeine metabolizer (CC)", "High"),
    ("rs1815739", "Metabolism & Physiology", "ACTN3 (R577X)", "Muscle fiber type (sprint vs. endurance)", "C",
     "RR — functional alpha-actinin-3 (fast-twitch power/sprint profile)",
     "RX — balanced power & endurance muscle fiber profile",
     "XX — endurance-oriented muscle fiber profile", "High"),
    ("rs17822931", "Metabolism & Physiology", "ABCC11", "Earwax type & underarm odor", "T",
     "Dry earwax & minimal underarm odor (TT, common in East Asia)",
     "Wet earwax & typical underarm odor (CT, dominant)",
     "Wet earwax & typical underarm odor (CC)", "High"),
    ("rs10427255", "Metabolism & Physiology", "2q22.3", "Photic sneeze reflex (ACHOO)", "C",
     "Higher likelihood of sneezing in bright sunlight (2 copies)",
     "Moderately higher likelihood of photic sneezing (1 copy)",
     "Lower likelihood of photic sneeze reflex", "Moderate"),
    ("rs671", "Metabolism & Physiology", "ALDH2", "Alcohol flush reaction", "A",
     "Strong alcohol flush reaction (AA)",
     "Alcohol flush reaction (AG)",
     "No ALDH2 alcohol flush variant (GG)", "High"),
    ("rs11803731", "Hair & Appearance", "TCHH", "Hair texture (straight vs. wavy/curly)", "T",
     "Tendency toward straighter hair in Eurasians (TT)",
     "Mixed straight/wavy hair tendency (AT)",
     "Tendency toward wavier or curlier hair (AA)", "Moderate"),
    ("rs3827760", "Hair & Appearance", "EDAR", "Thick straight hair & shovel incisors", "G",
     "Derived thick straight hair variant (2 copies; common in East Asia/Americas)",
     "Carrier of 1 derived EDAR allele",
     "Ancestral hair-thickness baseline (AA)", "High"),
    ("rs12927162", "Metabolism & Physiology", "TOX3", "Morning vs. evening chronotype", "G",
     "Slight evening-person (" "night owl" ") shift (polygenic)",
     "Intermediate chronotype (polygenic)",
     "Slight morning-person (" "early bird" ") shift (polygenic)", "Low / Polygenic"),
]

# (rsid, locus, archaic_source, derived_allele, description)
ARCHAIC_DEFINITIONS: List[Tuple[str, str, str, str, str]] = [
    ("rs2153271", "BNC2 (chr 9)", "Neanderthal", "T", "Skin pigmentation & freckling haplotype introgressed from Neanderthals"),
    ("rs4833095", "TLR1–6–10 (chr 4)", "Neanderthal / Archaic", "T", "Innate immunity Toll-like receptor cluster with archaic introgression"),
    ("rs10774671", "OAS1 (chr 12)", "Neanderthal", "G", "Antiviral splice isoform inherited from Neanderthals (protective innate response)"),
    ("rs2066807", "STAT2 (chr 12)", "Neanderthal", "G", "Innate immune signaling haplotype introgressed from Neanderthals"),
    ("rs35044562", "3p21.31 / LZTFL1 (chr 3)", "Neanderthal", "G", "50 kb Neanderthal chr3 haplotype (Zeberg & Paabo 2020)"),
    ("rs7589621", "EPAS1 (chr 2)", "Denisovan", "A", "High-altitude adaptation haplotype tag (highest in Tibetans)"),
    ("rs2298813", "SLC16A11 (chr 17)", "Neanderthal", "A", "Hepatic lipid-metabolism haplotype introgressed from Neanderthals"),
    ("rs3738182", "POU2F3 (chr 11)", "Neanderthal", "G", "Keratinocyte / epidermis regulatory haplotype introgressed from Neanderthals"),
]

# (rsid, locus, derived_allele, sweep_name)
SWEEP_DEFINITIONS: List[Tuple[str, str, str, str]] = [
    ("rs174546", "FADS1 / FADS2 (chr 11)", "C", "Neolithic farming diet omega-3/6 fatty-acid efficiency sweep"),
    ("rs174537", "FADS1 (chr 11)", "G", "Neolithic farming fatty-acid sweep #2"),
    ("rs10166942", "TRPM8 (chr 2)", "T", "Northern-latitude cold-temperature sensing receptor sweep (Key et al. 2018)"),
    ("rs4988235", "MCM6 / LCT (chr 2)", "A", "Bronze Age steppe-linked adult lactase persistence sweep"),
    ("rs1426654", "SLC24A5 (chr 15)", "A", "West Eurasian & South Asian light-skin UV adaptation sweep"),
    ("rs16891982", "SLC45A2 (chr 5)", "G", "European light-skin & hair UV adaptation sweep"),
    ("rs12913832", "HERC2 / OCA2 (chr 15)", "G", "European light/blue eye-color regulatory sweep"),
    ("rs12821256", "KITLG (chr 12)", "C", "Northern European blond-hair enhancer sweep"),
    ("rs4833095", "TLR1–6–10 (chr 4)", "T", "Eurasian innate-immunity sweep (partly archaic-introgressed)"),
    ("rs2814778", "ACKR1 / Duffy (chr 1)", "C", "Sub-Saharan African P. vivax malaria-resistance sweep"),
    ("rs3827760", "EDAR (chr 2)", "G", "East Asian & Native American hair/sweat-gland sweep"),
    ("rs17822931", "ABCC11 (chr 16)", "T", "East Asian dry-earwax / low-odor selective sweep"),
]


def _copy_status(copies: int) -> str:
    if copies == 2:
        return "Homozygous derived (2 copies)"
    if copies == 1:
        return "Heterozygous (1 copy)"
    return "Ancestral (0 copies)"


def analyze_traits_and_sweeps(genome: RawGenome) -> TraitsAndSweeps:
    """Evaluate non-medical traits, ABO proxy, archaic tag SNPs, and evolutionary sweeps."""
    traits: List[dict] = []
    for rsid, cat, gene, name, eff, hi, mid, lo, conf in TRAIT_DEFINITIONS:
        gt = _gt_str(genome, rsid)
        if not gt:
            continue
        copies = _count_allele(gt, eff)
        interp = hi if copies == 2 else (mid if copies == 1 else lo)
        traits.append(
            {
                "rsid": rsid,
                "category": cat,
                "gene": gene,
                "trait": name,
                "gt": gt,
                "copies": copies,
                "interpretation": interp,
                "confidence": conf,
            }
        )

    abo = _interpret_abo(genome)

    archaic: List[dict] = []
    for rsid, locus, src, der, desc in ARCHAIC_DEFINITIONS:
        gt = _gt_str(genome, rsid)
        if not gt:
            continue
        copies = _count_allele(gt, der)
        archaic.append(
            {
                "rsid": rsid,
                "locus": locus,
                "source": src,
                "gt": gt,
                "derived_allele": der,
                "copies": copies,
                "status": _copy_status(copies),
                "description": desc,
            }
        )

    sweeps: List[dict] = []
    for rsid, locus, der, desc in SWEEP_DEFINITIONS:
        gt = _gt_str(genome, rsid)
        if not gt:
            continue
        copies = _count_allele(gt, der)
        sweeps.append(
            {
                "rsid": rsid,
                "locus": locus,
                "gt": gt,
                "derived_allele": der,
                "copies": copies,
                "status": _copy_status(copies),
                "description": desc,
            }
        )

    return TraitsAndSweeps(traits=traits, abo_summary=abo, archaic=archaic, sweeps=sweeps)
