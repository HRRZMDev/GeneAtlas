"""Local reference dataset cache and HGDP / ISOGG metadata.

All downloaded datasets are public, non-personal academic reference files stored
locally in ~/.geneatlas_cache/ (no personal DNA data ever leaves your computer).
"""

from __future__ import annotations

import os
import shutil
import ssl
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import certifi

DEFAULT_CACHE_DIR = Path.home() / ".geneatlas_cache"

HGDP_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/hgdpGeo.txt.gz"
ISOGG_BASE = "https://raw.githubusercontent.com/23andMe/yhaplo/master/yhaplo/data"
ISOGG_FILES = [
    "isogg.2016.01.04.txt",
    "isogg.omit.bad.txt",
    "isogg.omit.branch.conflict.txt",
]

# Exact 53-population column order in UCSC hgdpGeo.txt.gz (from hgdpClick.c)
HGDP_POPS: List[Tuple[str, float, float]] = [
    ("Adygei", 44.0, 39.0),
    ("Balochi", 30.0, 73.0),
    ("BantuKenya", -3.0, 37.0),
    ("BantuSouthAfrica", -25.56926433, 24.25),
    ("Basque", 43.0, 0.0),
    ("Bedouin", 29.0, 40.0),
    ("BiakaPygmy", 4.0, 17.0),
    ("Brahui", 32.0, 63.0),
    ("Burusho", 39.0, 78.0),
    ("Cambodian", 12.0, 105.0),
    ("Colombian", 3.0, -68.0),
    ("Dai", 20.0, 97.0),
    ("Daur", 46.5, 122.0),
    ("Druze", 30.0, 30.0),
    ("French", 47.0, 1.0),
    ("Han", 31.0, 116.0),
    ("Han-NChina", 35.0, 114.0),
    ("Hazara", 37.0, 65.0),
    ("Hezhen", 47.4976192, 133.5),
    ("Italian", 46.0, 10.0),
    ("Japanese", 38.0, 138.0),
    ("Kalash", 42.0, 68.0),
    ("Karitiana", -7.0, -66.0),
    ("Lahu", 22.0, 103.0),
    ("Makrani", 26.0, 62.0),
    ("Mandenka", 12.0, -12.0),
    ("Maya", 19.0, -91.0),
    ("MbutiPygmy", 1.0, 29.0),
    ("Melanesian", -6.0, 155.0),
    ("Miao", 27.0, 110.0),
    ("Mongola", 45.0, 111.0),
    ("Mozabite", 32.0, 3.0),
    ("Naxi", 26.0, 97.0),
    ("Orcadian", 59.0, -3.0),
    ("Oroqen", 52.0, 128.0),
    ("Palestinian", 35.0, 38.0),
    ("Papuan", -4.0, 143.0),
    ("Pathan", 34.0, 77.0),
    ("Pima", 29.0, -108.0),
    ("Russian", 61.0, 40.0),
    ("San", -21.0, 20.0),
    ("Sardinian", 39.0, 7.0),
    ("She", 26.0, 120.0),
    ("Sindhi", 24.49, 69.0),
    ("Surui", -14.0, -59.0),
    ("Tu", 37.0, 100.0),
    ("Tujia", 31.4, 108.5),
    ("Tuscan", 40.5, 14.0),
    ("Uygur", 44.0, 76.5),
    ("Xibo", 43.497, 84.0),
    ("Yakut", 62.98287845, 129.5),
    ("Yi", 28.0, 103.0),
    ("Yoruba", 7.995094727, 5.0),
]

POP_NAMES: List[str] = [p[0] for p in HGDP_POPS]

# Accurate geographic coordinates (correcting UCSC's jittered South Asian/Middle East pie offsets)
TRUE_COORDS: Dict[str, Tuple[float, float]] = {
    "Pathan": (33.8, 70.5),
    "Balochi": (28.5, 65.5),
    "Brahui": (29.0, 66.5),
    "Sindhi": (25.5, 68.5),
    "Makrani": (26.0, 63.5),
    "Burusho": (36.3, 74.6),
    "Kalash": (35.7, 71.7),
    "Hazara": (33.5, 66.5),
    "French": (46.5, 2.5),
    "Basque": (43.0, -1.8),
    "Orcadian": (59.0, -3.0),
    "Italian": (45.7, 9.7),
    "Tuscan": (43.5, 11.2),
    "Sardinian": (40.0, 9.0),
    "Russian": (61.0, 40.0),
    "Adygei": (44.6, 40.1),
    "Palestinian": (31.9, 35.2),
    "Druze": (32.9, 35.4),
    "Bedouin": (30.5, 35.0),
    "Mozabite": (32.5, 3.7),
}

REGION_MAP: Dict[str, str] = {
    "French": "Europe",
    "Russian": "Europe",
    "Basque": "Europe",
    "Orcadian": "Europe",
    "Sardinian": "Europe",
    "Italian": "Europe",
    "Tuscan": "Europe",
    "Adygei": "Caucasus / Middle East",
    "Palestinian": "Caucasus / Middle East",
    "Druze": "Caucasus / Middle East",
    "Bedouin": "Caucasus / Middle East",
    "Mozabite": "Caucasus / Middle East",
    "Pathan": "Central & South Asia",
    "Balochi": "Central & South Asia",
    "Makrani": "Central & South Asia",
    "Sindhi": "Central & South Asia",
    "Brahui": "Central & South Asia",
    "Burusho": "Central & South Asia",
    "Hazara": "Central & South Asia",
    "Kalash": "Central & South Asia",
    "Uygur": "Central & South Asia",
    "Yakut": "East/SE Asia & Siberia",
    "Han": "East/SE Asia & Siberia",
    "Han-NChina": "East/SE Asia & Siberia",
    "Mongola": "East/SE Asia & Siberia",
    "Tu": "East/SE Asia & Siberia",
    "Japanese": "East/SE Asia & Siberia",
    "Cambodian": "East/SE Asia & Siberia",
    "Xibo": "East/SE Asia & Siberia",
    "Daur": "East/SE Asia & Siberia",
    "Oroqen": "East/SE Asia & Siberia",
    "Yi": "East/SE Asia & Siberia",
    "Tujia": "East/SE Asia & Siberia",
    "Hezhen": "East/SE Asia & Siberia",
    "Dai": "East/SE Asia & Siberia",
    "Miao": "East/SE Asia & Siberia",
    "Naxi": "East/SE Asia & Siberia",
    "She": "East/SE Asia & Siberia",
    "Lahu": "East/SE Asia & Siberia",
    "Mandenka": "Sub-Saharan Africa",
    "BantuKenya": "Sub-Saharan Africa",
    "Yoruba": "Sub-Saharan Africa",
    "BiakaPygmy": "Sub-Saharan Africa",
    "BantuSouthAfrica": "Sub-Saharan Africa",
    "MbutiPygmy": "Sub-Saharan Africa",
    "San": "Sub-Saharan Africa",
    "Melanesian": "Oceania",
    "Papuan": "Oceania",
    "Maya": "Americas",
    "Pima": "Americas",
    "Colombian": "Americas",
    "Karitiana": "Americas",
    "Surui": "Americas",
}

REGION_COLORS: Dict[str, str] = {
    "Europe": "#5989B8",
    "Central & South Asia": "#7B5EA7",
    "Caucasus / Middle East": "#D48A3B",
    "East/SE Asia & Siberia": "#6FA37A",
    "Sub-Saharan Africa": "#B85D53",
    "Americas": "#4E9A9A",
    "Oceania": "#8C6D5A",
}

PRETTY_NAME: Dict[str, str] = {
    "BantuKenya": "Bantu (Kenya)",
    "BantuSouthAfrica": "Bantu (S. Africa)",
    "BiakaPygmy": "Biaka Pygmy",
    "MbutiPygmy": "Mbuti Pygmy",
    "Han-NChina": "Han (N. China)",
    "Italian": "Italian (Bergamo)",
    "Orcadian": "Orcadian (Scotland)",
}

# GRCh37 chromosome lengths (bp)
CHR_LEN: Dict[str, int] = {
    "1": 249250621,
    "2": 243199373,
    "3": 198022430,
    "4": 191154276,
    "5": 180915260,
    "6": 171115067,
    "7": 159138663,
    "8": 146364022,
    "9": 141213431,
    "10": 135534747,
    "11": 135006516,
    "12": 133851895,
    "13": 115169878,
    "14": 107349540,
    "15": 102531392,
    "16": 90354753,
    "17": 81195210,
    "18": 78077248,
    "19": 59128983,
    "20": 63025520,
    "21": 48129895,
    "22": 51304566,
    "X": 155270560,
}


def get_pop_coords(name: str) -> Tuple[float, float]:
    if name in TRUE_COORDS:
        return TRUE_COORDS[name]
    for pname, lat, lon in HGDP_POPS:
        if pname == name:
            return (lat, lon)
    return (0.0, 0.0)


def _download_file(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    ctx = ssl.create_default_context(cafile=certifi.where())
    print(f"  [GeneAtlas] Downloading public reference ({label})...", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": "GeneAtlas/0.1.0"})
    with urllib.request.urlopen(req, timeout=60, context=ctx) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 256)
    os.replace(tmp, dest)


def ensure_references(cache_dir: Path | str | None = None) -> Dict[str, Path]:
    """Ensure public HGDP and ISOGG reference files exist locally in cache_dir."""
    root = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    root.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}

    hgdp_path = root / "hgdpGeo.txt.gz"
    if not hgdp_path.is_file() or hgdp_path.stat().st_size < 1_000_000:
        _download_file(HGDP_URL, hgdp_path, "UCSC HGDP 53-population allele frequencies ~55 MB")
    paths["hgdp"] = hgdp_path

    for fname in ISOGG_FILES:
        fpath = root / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            _download_file(f"{ISOGG_BASE}/{fname}", fpath, f"ISOGG Y-DNA {fname}")
        paths[fname] = fpath

    return paths
