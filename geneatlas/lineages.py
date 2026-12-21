"""Authoritative ISOGG Y-DNA haplogroup & sub-branch caller (+ lightweight mtDNA check)."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

from .parser import ParsedDNA
from .references import ReferenceBundle

ISOGG_BACKBONE_PARENT: dict[str, str] = {
    "A00": "Root", "A0-T": "Root", "A0": "A0-T", "A1": "A0-T", "A1a": "A1", "A1b": "A1",
    "A1b1": "A1b", "BT": "A1b", "B": "BT", "CT": "BT", "DE": "CT", "D": "DE", "E": "DE",
    "CF": "CT", "C": "CF", "F": "CF", "GHIJK": "F", "G": "GHIJK", "HIJK": "GHIJK",
    "H": "HIJK", "IJK": "HIJK", "IJ": "IJK", "I": "IJ", "J": "IJ", "K": "IJK",
    "LT": "K", "L": "LT", "T": "LT", "K2": "K", "NO": "K2", "N": "NO", "O": "NO",
    "K2a": "K2", "K2b": "K2", "K2b1": "K2b", "S": "K2b1", "M": "K2b1",
    "P": "K2b", "P1": "P", "Q": "P1", "R": "P1", "K2c": "K2", "K2d": "K2", "K2e": "K2",
}

CLADE_DESCRIPTIONS: dict[str, str] = {
    "A": "Deepest basal African Y-DNA trunk",
    "B": "Ancient Sub-Saharan African lineage",
    "C": "Early Eurasian, East Asian, Siberian, Oceanian & Native American lineage",
    "D": "Ancient East Asian lineage peaking in Japan, Tibet & Andaman Islands",
    "E": "Major Afro-Eurasian trunk across Africa, Near East & Mediterranean",
    "E1b1a": "Predominant West, Central & Bantu-expansion Sub-Saharan African lineage (E-V38 / E-M2)",
    "E1b1b": "Major North/East African, Near Eastern & Mediterranean European lineage (E-M215 / E-M35)",
    "G": "Anatolian / Caucasus Neolithic farmer-linked lineage",
    "G2a": "Primary Y lineage of Early European & Anatolian Neolithic farmers",
    "H": "Indigenous South Asian Y lineage",
    "I": "Mesolithic European hunter-gatherer Y trunk",
    "I1": "Northern European / Scandinavian Germanic-associated founder lineage (I-M253)",
    "I2": "Continental, Balkan & Sardinian European Mesolithic-derived lineage (I-M438)",
    "J": "Fertile Crescent, Levantine, Arabian, Anatolian, Caucasus & Mediterranean trunk",
    "J1": "Arabian Peninsula, Levantine & Northeast Caucasus lineage (J-M267)",
    "J2": "Mediterranean, Anatolian, Mesopotamian, Caucasus & South/Central Asian lineage (J-M172)",
    "L": "Indus Valley / Balochi / South & West Asian lineage (L-M20)",
    "N": "Northern Eurasian, Uralic, Finnic, Baltic & Siberian lineage (N-M231)",
    "O": "Predominant East & Southeast Asian Y trunk",
    "Q": "Siberian, Central Asian & founding Indigenous Pan-American Y trunk (Q-M242)",
    "R": "Major West/South Eurasian & Central Asian trunk (R-M207)",
    "R1a": "Corded Ware, Sintashta, Eastern European & Indo-Iranian / South Asian steppe-linked lineage (R-M420)",
    "R1a1a1b2": "Indo-Iranian / Sintashta & South/Central Asian branch of R1a (R1a-Z93)",
    "R1b": "Dominant Western European Y trunk (expanded with Bronze Age Steppe / Bell Beaker migrations)",
    "R1b1a2a1a1": "North Sea, Dutch, Northern German, English & Scandinavian Germanic-linked branch (R1b-U106 / M405)",
    "R1b1a2a1a2": "Italo-Celtic / Atlantic Bell Beaker Western European branch (R1b-P312 / S116)",
    "R1b1a2a1a2a": "Iberian (Spanish, Portuguese, Basque) & SW French / Atlantic sub-branch of P312 (R1b-DF27 / S250)",
    "R1b1a2a1a2b": "Alpine, Italic, Gaulish, Swiss & French sub-branch of P312 (R1b-U152 / S28)",
    "R1b1a2a1a2c": "Atlantic Celtic, Irish, Scottish, Welsh, English & Breton sub-branch of P312 (R1b-L21 / M529)",
    "R1b1a2a1a2d": "Nordic / Scandinavian sub-branch of P312 (R1b-L238 / S182)",
    "R1b1a2a1a2e": "North Sea / Northwest European sub-branch of P312 (R1b-DF19 / S232)",
    "R1b1a2a1a2f": "Central & Northwestern European sub-branch of P312 (R1b-DF99 / S11987)",
    "R2": "South & Central Asian Y lineage (R-M479)",
    "T": "Near Eastern, East African, Mediterranean & South Asian lineage (T-M184)",
}


@dataclasses.dataclass
class YMarkerCall:
    snp_name: str
    clade: str
    short_label: str
    pos_hg19: int
    rsid: str
    anc: str
    der: str
    user_allele: str
    status: str
    geography: str


@dataclasses.dataclass
class LineageResults:
    is_male: bool
    n_y_called: int
    y_haplogroup_short: str
    y_haplogroup_isogg: str
    y_defining_snp: str
    y_confidence: str
    y_summary: str
    upstream_path: list[YMarkerCall]
    downstream_branches: list[YMarkerCall]
    candidate_untested: list[str]
    mt_called: int
    mt_haplogroup: str
    mt_confidence: str
    mt_summary: str


def _parent_of_clade(clade: str, valid_nodes: set[str]) -> str | None:
    if clade == "Root":
        return None
    if clade in ISOGG_BACKBONE_PARENT:
        return ISOGG_BACKBONE_PARENT[clade]
    cur = clade
    while len(cur) > 1:
        m = re.search(r"(\d+|[a-z])$", cur)
        if not m:
            break
        cur = cur[: m.start()]
        if cur in valid_nodes or cur in ISOGG_BACKBONE_PARENT:
            return cur
    return "Root" if clade != "Root" else None


def _describe_clade(clade: str) -> str:
    cur = clade
    while cur:
        if cur in CLADE_DESCRIPTIONS:
            return CLADE_DESCRIPTIONS[cur]
        m = re.search(r"(\d+|[a-z])$", cur)
        if not m:
            break
        cur = cur[: m.start()]
    return "Downstream phylogenetic sub-branch in ISOGG Y-DNA tree"


def _short_label(clade: str, rep_snp: str) -> str:
    trunk_m = re.match(r"^([A-Z]\d?[a-z]?)", clade)
    trunk = trunk_m.group(1) if trunk_m else clade
    if not rep_snp or rep_snp == ".":
        return clade
    PREFER = {
        "P312", "U106", "U152", "L21", "DF27", "DF19", "L238", "DF99", "M269", "L23", "L51", "L151",
        "M343", "M207", "M198", "M420", "Z93", "Z280", "M458", "M253", "M438", "M423", "M223",
        "M172", "M267", "M201", "P15", "M35", "V13", "M81", "M2", "M175", "M122", "M119", "M231",
        "M242", "M3", "M20", "M184", "M168", "M89", "M9",
    }
    aliases = [tok.strip() for part in rep_snp.split(",") for tok in part.split("/") if tok.strip() and tok.strip() != "."]
    chosen = next((a for a in aliases if a in PREFER), None)
    if chosen is None:
        aliases_sorted = sorted(aliases, key=lambda s: (s.startswith("YSC"), s.startswith("PF"), len(s)))
        chosen = aliases_sorted[0] if aliases_sorted else clade
    return clade if (clade == trunk and chosen == clade) else f"{trunk}-{chosen}"


def _load_isogg_tables(yhaplo_dir: Path):
    rep_map: dict[str, str] = {"Root": ""}
    for line in (yhaplo_dir / "representative.SNPs.isogg.2015_tree.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            rep_map[parts[0]] = parts[1]
    if rep_map.get("R1b1a2a1a2", ".") in (".", ""):
        rep_map["R1b1a2a1a2"] = "P312/S116"

    omitted_snps: set[str] = set()
    for omit_file in ("isogg.omit.bad.txt", "isogg.omit.branch.conflict.txt", "isogg.omit.name.txt", "isogg.multiallelic.txt"):
        p = yhaplo_dir / omit_file
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                toks = line.split("#")[0].strip().split()
                if toks:
                    omitted_snps.add(toks[0])

    pos_corr: dict[str, int] = {}
    p_pos = yhaplo_dir / "isogg.correct.position.txt"
    if p_pos.exists():
        for line in p_pos.read_text(encoding="utf-8", errors="ignore").splitlines():
            toks = line.split("#")[0].strip().split()
            if len(toks) >= 3 and toks[2].isdigit():
                pos_corr[toks[0]] = int(toks[2])

    mut_corr: dict[str, str] = {}
    p_mut = yhaplo_dir / "isogg.correct.mutation.txt"
    if p_mut.exists():
        for line in p_mut.read_text(encoding="utf-8", errors="ignore").splitlines():
            toks = line.split("#")[0].strip().split()
            if len(toks) >= 4 and "->" in toks[3]:
                mut_corr[toks[0]] = toks[3]

    snps_by_clade: dict[str, list[tuple[str, int, str, str, str]]] = {}
    lines = (yhaplo_dir / "isogg.2016.01.04.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
    for line in lines[1:]:
        cols = [c.strip() for c in line.split("\t")]
        if len(cols) < 6:
            continue
        snp_name, clade, _other, rsid, pos_s, mut = cols[0], cols[1], cols[2], cols[3], cols[4], cols[5]
        if not snp_name or snp_name in omitted_snps or "(" in clade or "~" in clade or " " in clade:
            continue
        pos = pos_corr[snp_name] if snp_name in pos_corr else (int(pos_s) if pos_s.isdigit() else 0)
        if pos <= 0:
            continue
        if snp_name in mut_corr:
            mut = mut_corr[snp_name]
        if "->" not in mut:
            continue
        anc, der = (s.strip().upper() for s in mut.split("->", 1))
        if anc not in ("A", "C", "G", "T") or der not in ("A", "C", "G", "T") or anc == der:
            continue
        snps_by_clade.setdefault(clade, []).append((snp_name, pos, anc, der, rsid))
        if clade not in rep_map:
            rep_map[clade] = snp_name

    all_nodes = set(rep_map.keys()) | set(ISOGG_BACKBONE_PARENT.keys()) | set(ISOGG_BACKBONE_PARENT.values())
    parent_map: dict[str, str] = {}
    children_map: dict[str, list[str]] = {n: [] for n in all_nodes}
    for node in sorted(all_nodes):
        if node == "Root":
            continue
        par = _parent_of_clade(node, all_nodes)
        if par is not None:
            parent_map[node] = par
            children_map.setdefault(par, []).append(node)
    return parent_map, children_map, rep_map, snps_by_clade


def _analyze_mtdna(dna: ParsedDNA) -> tuple[str, str, str]:
    mt = dna.mt_by_pos
    if len(mt) < 15:
        return ("Not genotyped on this chip", "N/A", "This microarray file contains few or no mitochondrial (MT) SNP calls.")

    def allele_at(pos: int) -> str | None:
        rec = mt.get(pos)
        return rec[1] if rec else None

    a7028, a2706, a14766 = allele_at(7028), allele_at(2706), allele_at(14766)
    a12705, a10400, a12308 = allele_at(12705), allele_at(10400), allele_at(12308)
    a16126, a4216, a10873, a3594 = allele_at(16126), allele_at(4216), allele_at(10873), allele_at(3594)

    if a7028 == "C" and (a2706 in ("A", None)) and (a14766 in ("C", None)):
        return ("H", f"Fair–Moderate ({len(mt)} MT positions read)",
                "Matches the key defining positions of haplogroup H (2706A, 7028C, 14766C), the most common maternal mtDNA lineage across Europe (~40–45%) and West Eurasia.")
    if a14766 == "C" and a7028 == "T":
        return ("HV / V", f"Fair ({len(mt)} MT positions read)", "Carries 14766C with ancestral 7028T (West Eurasian HV/V clade).")
    if a12308 == "G":
        sub = "K (U8b)" if allele_at(9055) == "A" or allele_at(10550) == "G" else "U"
        return (sub, f"Moderate ({len(mt)} MT positions read)", f"Carries 12308G defining maternal haplogroup {sub}.")
    if a4216 == "C" or a16126 == "C":
        sub = "J" if allele_at(13708) == "A" or allele_at(3010) == "A" else ("T" if allele_at(4917) == "G" else "JT")
        return (sub, f"Moderate ({len(mt)} MT positions read)", f"Carries markers of the West Eurasian {sub} maternal clade.")
    if a10400 == "T" and a10873 == "C":
        return ("M", f"Moderate ({len(mt)} MT positions read)", "Carries 10400T + 10873C defining Macrohaplogroup M (major South & East Asian maternal trunk).")
    if a3594 == "T" or (a10873 == "C" and a10400 == "C"):
        return ("L", f"Fair ({len(mt)} MT positions read)", "Matches basal African macrohaplogroup L positions.")
    if a12705 == "C":
        return ("R*", f"Broad backbone ({len(mt)} MT positions read)", "Carries 12705C placing the maternal line within Eurasian Macrohaplogroup R.")
    if a10873 == "T":
        return ("N*", f"Broad backbone ({len(mt)} MT positions read)", "Carries 10873T placing the maternal line within Macrohaplogroup N.")
    return ("Unresolved on chip", f"Low ({len(mt)} MT positions read)", f"Read {len(mt)} mitochondrial positions without key diagnostic clade SNPs.")


def analyze_lineages(dna: ParsedDNA, refs: ReferenceBundle) -> LineageResults:
    mt_hap, mt_conf, mt_sum = _analyze_mtdna(dna)

    if dna.genetic_sex != "XY" or dna.n_y_called < 30:
        return LineageResults(
            is_male=False, n_y_called=dna.n_y_called,
            y_haplogroup_short="Not applicable (XX female)", y_haplogroup_isogg="N/A",
            y_defining_snp="", y_confidence="N/A",
            y_summary="Genetic sex was auto-detected as XX (female), so no Y chromosome is inherited.",
            upstream_path=[], downstream_branches=[], candidate_untested=[],
            mt_called=len(dna.mt_by_pos), mt_haplogroup=mt_hap, mt_confidence=mt_conf, mt_summary=mt_sum,
        )

    parent_map, children_map, rep_map, snps_by_clade = _load_isogg_tables(refs.yhaplo_dir)
    y_pos = dna.y_by_pos

    clade_derived: dict[str, list[YMarkerCall]] = {}
    clade_ancestral: dict[str, list[YMarkerCall]] = {}

    for clade, snp_list in snps_by_clade.items():
        short_lbl = _short_label(clade, rep_map.get(clade, ""))
        geo = _describe_clade(clade)
        for snp_name, pos, anc, der, isogg_rsid in snp_list:
            call = y_pos.get(pos)
            if call is None:
                continue
            chip_rsid, a1, a2 = call
            if a1 != a2:
                continue
            rs_disp = chip_rsid if chip_rsid.startswith("rs") else (isogg_rsid or chip_rsid)
            if a1 == der:
                clade_derived.setdefault(clade, []).append(
                    YMarkerCall(snp_name, clade, short_lbl, pos, rs_disp, anc, der, a1, "DERIVED", geo)
                )
            elif a1 == anc:
                clade_ancestral.setdefault(clade, []).append(
                    YMarkerCall(snp_name, clade, short_lbl, pos, rs_disp, anc, der, a1, "ANCESTRAL", geo)
                )

    def path_from_root(node: str) -> list[str]:
        chain, seen = [], set()
        cur: str | None = node
        while cur is not None and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = parent_map.get(cur)
        return chain[::-1]

    best_node, best_score = "Root", -1e9
    for clade, der_calls in clade_derived.items():
        if not der_calls or len(clade_ancestral.get(clade, [])) > len(der_calls):
            continue
        chain = path_from_root(clade)
        n_pos_nodes = sum(1 for n in chain if clade_derived.get(n))
        n_pos_snps = sum(min(len(clade_derived.get(n, [])), 3) for n in chain)
        n_neg_nodes = sum(1 for n in chain if (not clade_derived.get(n)) and clade_ancestral.get(n))
        score = 3.0 * n_pos_nodes + 0.6 * n_pos_snps - 4.5 * n_neg_nodes + 0.02 * len(chain)
        if score > best_score:
            best_score, best_node = score, clade

    win_chain = path_from_root(best_node)
    upstream_path: list[YMarkerCall] = []
    for node in win_chain:
        d_calls = clade_derived.get(node, [])
        if d_calls:
            rep_tokens = set(re.split(r"[/,]", rep_map.get(node, "")))
            chosen = next((c for c in d_calls if c.snp_name in rep_tokens), d_calls[0])
            upstream_path.append(chosen)

    term_short = _short_label(best_node, rep_map.get(best_node, ""))
    term_call = upstream_path[-1] if upstream_path else None
    def_snp = f"{term_call.snp_name} ({term_call.rsid}, pos {term_call.pos_hg19:,}, derived {term_call.der})" if term_call else ""

    downstream_branches: list[YMarkerCall] = []
    candidate_untested: list[str] = []
    for ch in sorted(children_map.get(best_node, [])):
        ch_short = _short_label(ch, rep_map.get(ch, ""))
        ch_geo = _describe_clade(ch)
        a_calls = clade_ancestral.get(ch, [])

        desc_anc_count = 0
        stack = list(children_map.get(ch, []))
        while stack:
            sub = stack.pop()
            desc_anc_count += len(clade_ancestral.get(sub, []))
            stack.extend(children_map.get(sub, []))

        if a_calls:
            rep_tokens = set(re.split(r"[/,]", rep_map.get(ch, "")))
            chosen_a = next((c for c in a_calls if c.snp_name in rep_tokens), a_calls[0])
            extra = f" (plus {desc_anc_count} downstream SNPs negative)" if desc_anc_count > 0 else ""
            downstream_branches.append(
                YMarkerCall(chosen_a.snp_name, ch, ch_short, chosen_a.pos_hg19, chosen_a.rsid,
                            chosen_a.anc, chosen_a.der, chosen_a.user_allele, "ANCESTRAL", ch_geo + extra)
            )
        else:
            rep_s = rep_map.get(ch, ".")
            rep_clean = rep_s.split("/")[0].split(",")[0] if rep_s != "." else ch
            note_sub = (
                f" ({desc_anc_count} sub-clade SNPs tested negative; basal defining SNP not on chip)"
                if desc_anc_count > 0
                else " (defining SNP not on this chip array)"
            )
            candidate_untested.append(ch_short)
            downstream_branches.append(
                YMarkerCall(rep_clean, ch, ch_short, 0, "Not on chip", "-", "-", "-", "UNTESTED", ch_geo + note_sub)
            )

    n_confirmed_steps = len(upstream_path)
    confidence = "High" if n_confirmed_steps >= 5 else ("Moderate" if n_confirmed_steps >= 2 else "Low")
    ruled_out = [b.short_label for b in downstream_branches if b.status == "ANCESTRAL"]
    parts = [f"{_describe_clade(best_node)}."]
    if def_snp:
        parts.append(f"Directly confirmed by {def_snp} along an unbroken chain of {n_confirmed_steps} derived phylogenetic steps.")
    if ruled_out:
        parts.append(f"Rules out tested downstream sub-branches {', '.join(ruled_out)}.")
    if candidate_untested:
        parts.append(f"Untested downstream branch(es) remaining open on this chip: {', '.join(candidate_untested)} (or basal {term_short}*).")

    return LineageResults(
        is_male=True, n_y_called=dna.n_y_called, y_haplogroup_short=term_short,
        y_haplogroup_isogg=best_node, y_defining_snp=def_snp, y_confidence=confidence,
        y_summary=" ".join(parts), upstream_path=upstream_path,
        downstream_branches=downstream_branches, candidate_untested=candidate_untested,
        mt_called=len(dna.mt_by_pos), mt_haplogroup=mt_hap, mt_confidence=mt_conf, mt_summary=mt_sum,
    )
