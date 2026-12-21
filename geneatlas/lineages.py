"""Paternal Y-DNA deep sub-branch analysis against the ISOGG phylogeny."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .parser import RawGenome

# Human-readable labels & geographic origins for major ISOGG clades
CLADE_CONTEXT: Dict[str, Tuple[str, str]] = {
    "R1b1a2a1a2": ("R1b-P312", "Western & Southwestern Europe (Bell Beaker expansion)"),
    "R1b1a2a1a2c": ("R1b-L21", "Atlantic Europe / Britain & Ireland"),
    "R1b1a2a1a2a": ("R1b-DF27", "Iberia & Southwestern France"),
    "R1b1a2a1a2b": ("R1b-U152", "Alpine Europe, Northern Italy, France & Central Europe"),
    "R1b1a2a1a1": ("R1b-U106", "North Sea / Germanic Europe"),
    "R1b1a2": ("R1b-M269", "Western Europe & Pontic-Caspian Steppe"),
    "R1a1a1b2": ("R1a-Z93", "South Asia, Central Asia & Indo-Iranian steppe"),
    "R1a1a1b1": ("R1a-Z282", "Eastern & Central Europe (Balto-Slavic)"),
    "R1a1a": ("R1a-M198", "Eastern Europe, Central Asia & South Asia"),
    "R2a": ("R2a-M124", "South Asia & Iranian Plateau"),
    "I1": ("I1-M253", "Scandinavia & Northern Europe"),
    "I2a": ("I2a-L460", "Southeastern, Central & Western Europe (pre-Neolithic Europe)"),
    "J1": ("J1-M267", "Middle East, Arabian Peninsula & Caucasus"),
    "J2": ("J2-M172", "Eastern Mediterranean, Anatolia, Caucasus & South Asia"),
    "G2a": ("G2a-P15", "Caucasus & Early European Neolithic farmers"),
    "E1b1b": ("E1b1b-M215", "North Africa, Horn of Africa, Middle East & Mediterranean"),
    "E1b1a": ("E1b1a-V38", "Sub-Saharan Africa (Bantu expansion)"),
    "N1c": ("N1c-Tat", "Northeastern Europe, Finland, Baltics & Siberia"),
    "O2": ("O2-M122", "East & Southeast Asia"),
    "O1": ("O1-F265", "East & Southeast Asia / Austronesian"),
    "Q1a": ("Q1a-M242", "Indigenous Americas, Siberia & Central Asia"),
    "L": ("L-M20", "South Asia, Middle East & Mediterranean"),
    "H": ("H-L901", "South Asia"),
    "C2": ("C2-M217", "Central Asia, Mongolia, Siberia & East Asia"),
    "D": ("D-CTS3946", "East Asia (Japan, Tibet, Andaman Islands)"),
    "T": ("T-M184", "Middle East, Horn of Africa & Mediterranean"),
}


@dataclass
class YDNAResult:
    applicable: bool
    reason: str
    total_y_called: int = 0
    matched_isogg_snps: int = 0
    terminal_isogg: str = ""
    terminal_label: str = ""
    terminal_snp: str = ""
    geographic_context: str = ""
    derived_chain: List[dict] = field(default_factory=list)
    ruled_out_downstream: List[dict] = field(default_factory=list)


def _load_omit_set(path: Path) -> Set[str]:
    out: Set[str] = set()
    if not path.is_file():
        return out
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.add(s.split()[0])
    return out


# Top-level ISOGG deep backbone (parent -> children) where names don't share string prefixes
BACKBONE_PARENT: Dict[str, str] = {
    "CT": "BT",
    "CF": "CT",
    "DE": "CT",
    "C": "CF",
    "F": "CF",
    "D": "DE",
    "E": "DE",
    "G": "F",
    "GHIJK": "F",
    "H": "GHIJK",
    "HIJK": "GHIJK",
    "I": "IJK",
    "J": "IJK",
    "IJK": "HIJK",
    "K": "IJK",
    "L": "K",
    "M": "K",
    "N": "K",
    "O": "K",
    "P": "K",
    "S": "K",
    "T": "K",
    "Q": "P1",
    "R": "P1",
}


def _backbone_ancestors(hg: str) -> Set[str]:
    """Return all deep backbone ancestors of an ISOGG haplogroup string."""
    out: Set[str] = set()
    # Extract leading letter cluster (e.g. "R" from "R1b1a2", "IJK" from "IJK")
    cur = hg
    # First walk string prefixes down to leading macro-clade
    root = ""
    for ch in hg:
        if ch.isalpha() and ch.isupper():
            root += ch
        else:
            break
    if root:
        out.add(root)
        c = root
        while c in BACKBONE_PARENT:
            c = BACKBONE_PARENT[c]
            out.add(c)
            if c == "P1":
                out.add("P")
                c = "P"
    return out


def _is_ancestor(parent: str, child: str) -> bool:
    """Return True if ISOGG haplogroup string `parent` is an ancestor of (or equal to) `child`."""
    if parent == child:
        return True
    if child.startswith(parent):
        if len(parent) > 0 and parent[-1].isdigit() and child[len(parent)].isdigit():
            return False
        return True
    return parent in _backbone_ancestors(child)


def _friendly_context(isogg_hg: str) -> Tuple[str, str]:
    best_match = ""
    for prefix in CLADE_CONTEXT:
        if _is_ancestor(prefix, isogg_hg) and len(prefix) > len(best_match):
            best_match = prefix
    if best_match:
        return CLADE_CONTEXT[best_match]
    return (isogg_hg, "Global ISOGG Y-DNA phylogeny")


def analyze_ydna(genome: RawGenome, ref_paths: Dict[str, Path]) -> YDNAResult:
    """Call Y-DNA haplogroup and ruled-out sibling/downstream sub-branches from ISOGG."""
    if not genome.genetic_sex.startswith("XY"):
        return YDNAResult(
            applicable=False,
            reason=f"Genetic sex detected as {genome.genetic_sex}; Y-chromosome lineage analysis applies only to XY genomes.",
            total_y_called=genome.y_called_count,
        )

    if not genome.y_by_pos:
        return YDNAResult(
            applicable=False,
            reason="No called Y-chromosome SNPs were found in this raw DNA file.",
            total_y_called=0,
        )

    omit = _load_omit_set(ref_paths["isogg.omit.bad.txt"]) | _load_omit_set(
        ref_paths["isogg.omit.branch.conflict.txt"]
    )

    isogg_path = ref_paths["isogg.2016.01.04.txt"]
    # Parse ISOGG rows matching user's Y positions
    derived_snps: List[dict] = []
    ancestral_snps: List[dict] = []

    with open(isogg_path, "r", encoding="utf-8", errors="ignore") as f:
        f.readline()  # header
        for line in f:
            parts = [x.strip() for x in line.rstrip("\r\n").split("\t")]
            if len(parts) < 6:
                continue
            snp_name, hg_raw, other, rsid_ref, pos_s, mut = parts[:6]
            if not pos_s or not mut or "->" not in mut:
                continue
            if snp_name in omit or "~" in hg_raw or "Notes" in hg_raw:
                continue
            hg = hg_raw.split()[0].strip()
            if not hg or hg[0] not in "ABCDEFGHIJKLMNOPQRST":
                continue
            try:
                pos = int(pos_s)
            except ValueError:
                continue
            user_call = genome.y_by_pos.get(pos)
            if user_call is None:
                continue
            anc, der = [x.strip().upper() for x in mut.split("->", 1)]
            if len(anc) != 1 or len(der) != 1:
                continue
            user_rsid, allele = user_call
            rec = {
                "snp": snp_name,
                "hg": hg,
                "pos": pos,
                "rsid": user_rsid or rsid_ref,
                "anc": anc,
                "der": der,
                "allele": allele,
            }
            if allele == der:
                derived_snps.append(rec)
            elif allele == anc:
                ancestral_snps.append(rec)

    matched_total = len(derived_snps) + len(ancestral_snps)
    if not derived_snps:
        return YDNAResult(
            applicable=True,
            reason="Y-SNPs were present, but none matched derived ISOGG reference alleles.",
            total_y_called=genome.y_called_count,
            matched_isogg_snps=matched_total,
        )

    # Deduplicate by (hg, pos)
    by_hg_der: Dict[str, List[dict]] = {}
    for d in derived_snps:
        by_hg_der.setdefault(d["hg"], []).append(d)
    by_hg_anc: Dict[str, List[dict]] = {}
    for a in ancestral_snps:
        by_hg_anc.setdefault(a["hg"], []).append(a)

    # Score every candidate haplogroup present in derived_snps using per-node phylogenetic support.
    # Each ancestor node along the path contributes positive support when derived SNPs are present
    # (multiple derived SNPs on a node are not vetoed by strand-flipped ancestral probes on that same node),
    # while nodes on the path with zero derived and >=1 ancestral calls incur a contradiction penalty.
    all_nodes = set(by_hg_der.keys()) | set(by_hg_anc.keys())
    best_hg = ""
    best_score = -1e9
    for cand in by_hg_der:
        # Require the terminal candidate node itself to be supported (not overwhelmingly ancestral)
        c_der = len(by_hg_der[cand])
        c_anc = len(by_hg_anc.get(cand, []))
        if c_anc > 0 and c_der < c_anc and c_der < 2:
            continue

        score = 0.0
        for node in all_nodes:
            if not _is_ancestor(node, cand):
                continue
            nd = len(by_hg_der.get(node, []))
            na = len(by_hg_anc.get(node, []))
            if nd > 0 and na == 0:
                score += 2.5 + min(nd, 4) * 0.5
            elif nd >= 2:
                score += 1.5 + min(nd, 4) * 0.3
            elif nd == 1 and na > 0:
                score += 0.2
            elif nd == 0 and na > 0:
                score -= 3.5

        # Slight depth tie-breaker so a clean child branch beats its parent
        score += len(cand) * 0.35
        if score > best_score:
            best_score = score
            best_hg = cand

    # Build confirmed derived chain from root -> best_hg
    chain_raw = [d for d in derived_snps if _is_ancestor(d["hg"], best_hg)]
    # Keep 1 representative SNP per haplogroup level, ordered topologically shallow -> deep
    seen_hg: Set[str] = set()
    derived_chain: List[dict] = []
    for d in sorted(chain_raw, key=lambda x: (x["hg"], x["snp"])):
        if d["hg"] not in seen_hg:
            seen_hg.add(d["hg"])
            derived_chain.append(d)
    derived_chain.sort(
        key=lambda d: (
            -sum(1 for other in derived_chain if _is_ancestor(d["hg"], other["hg"])),
            len(d["hg"]),
            d["hg"],
        )
    )

    # Find ruled-out downstream/child sub-branches directly under best_hg
    ruled_out_raw = [
        a for a in ancestral_snps if a["hg"] != best_hg and _is_ancestor(best_hg, a["hg"])
    ]
    seen_out: Set[str] = set()
    ruled_out: List[dict] = []
    for a in sorted(ruled_out_raw, key=lambda x: (len(x["hg"]), x["hg"], x["snp"])):
        if a["hg"] not in seen_out:
            seen_out.add(a["hg"])
            ruled_out.append(a)

    terminal_snp = derived_chain[-1]["snp"] if derived_chain else ""
    label, geo = _friendly_context(best_hg)
    if terminal_snp and terminal_snp not in label:
        display_label = f"{best_hg} ({terminal_snp})"
    else:
        display_label = label

    return YDNAResult(
        applicable=True,
        reason="OK",
        total_y_called=genome.y_called_count,
        matched_isogg_snps=matched_total,
        terminal_isogg=best_hg,
        terminal_label=display_label,
        terminal_snp=terminal_snp,
        geographic_context=geo,
        derived_chain=derived_chain,
        ruled_out_downstream=ruled_out[:18],
    )
