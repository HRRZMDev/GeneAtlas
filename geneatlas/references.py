"""Public academic reference downloader & local cache (`~/.geneatlas_cache/`).

Downloads public, non-personal reference tables over HTTPS verified with `certifi`
on the very first run, and operates 100% offline thereafter:
- UCSC HGDP 53-population allele frequency table (`hgdpGeo.txt.gz`, ~55 MB) + `hgdpClick.c`
- ISOGG Y-DNA phylogeny & SNP tables (`23andMe/yhaplo`, <1 MB)
"""

from __future__ import annotations

import dataclasses
import os
import re
import ssl
import sys
import urllib.request
from pathlib import Path
from typing import Any

import certifi

USER_AGENT = "Mozilla/5.0 (compatible; GeneAtlas/0.1; +https://github.com/geneatlas/geneatlas)"

UCSC_HGDP_GZ_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/hgdpGeo.txt.gz"
UCSC_HGDP_CLICK_URL = "https://raw.githubusercontent.com/ucscGenomeBrowser/kent/master/src/hg/hgc/hgdpClick.c"
YHAPLO_BASE_URL = "https://raw.githubusercontent.com/23andMe/yhaplo/master/yhaplo/data/variants"

YHAPLO_FILES: tuple[str, ...] = (
    "isogg.2016.01.04.txt",
    "representative.SNPs.isogg.2015_tree.txt",
    "isogg.correct.mutation.txt",
    "isogg.correct.position.txt",
    "isogg.correct.name.txt",
    "isogg.omit.bad.txt",
    "isogg.omit.branch.conflict.txt",
    "isogg.omit.name.txt",
    "isogg.multiallelic.txt",
)

FALLBACK_HGDP_53_POPS: tuple[tuple[str, float, float], ...] = (
    ("Adygei", 44.0, 39.0),
    ("Balochi", 30.5, 66.5),
    ("BantuKenya", -3.0, 37.0),
    ("BantuSouthAfrica", -25.0, 27.0),
    ("Basque", 43.0, 0.0),
    ("Bedouin", 31.0, 35.0),
    ("BiakaPygmy", 4.0, 17.0),
    ("Brahui", 30.5, 66.5),
    ("Burusho", 36.5, 74.0),
    ("Cambodian", 12.0, 105.0),
    ("Colombian", 3.0, -68.0),
    ("Dai", 21.0, 100.0),
    ("Daur", 48.5, 124.0),
    ("Druze", 32.0, 35.0),
    ("French", 46.0, 2.0),
    ("Han", 32.3, 114.0),
    ("Han-NChina", 32.3, 114.0),
    ("Hazara", 33.5, 70.0),
    ("Hezhen", 47.5, 133.5),
    ("Italian", 46.0, 10.0),
    ("Japanese", 38.0, 138.0),
    ("Kalash", 36.0, 71.5),
    ("Karitiana", -10.0, -63.0),
    ("Lahu", 22.0, 100.0),
    ("Makrani", 26.0, 64.0),
    ("Mandenka", 12.0, -12.0),
    ("Maya", 19.0, -91.0),
    ("MbutiPygmy", 1.0, 29.0),
    ("Melanesian", -6.0, 155.0),
    ("Miao", 28.0, 109.0),
    ("Mongola", 45.0, 111.0),
    ("Mozabite", 32.0, 3.0),
    ("Naxi", 26.0, 100.0),
    ("Orcadian", 59.0, -3.0),
    ("Oroqen", 50.4, 126.5),
    ("Palestinian", 32.0, 35.0),
    ("Papuan", -4.0, 143.0),
    ("Pathan", 33.5, 70.5),
    ("Pima", 29.0, -108.0),
    ("Russian", 61.0, 40.0),
    ("San", -21.0, 20.0),
    ("Sardinian", 40.0, 9.0),
    ("She", 27.0, 119.0),
    ("Sindhi", 25.5, 69.0),
    ("Surui", -11.0, -62.0),
    ("Tu", 36.0, 101.0),
    ("Tujia", 29.0, 109.0),
    ("Tuscan", 43.0, 11.0),
    ("Uygur", 44.0, 81.0),
    ("Xibo", 43.5, 81.5),
    ("Yakut", 63.0, 129.5),
    ("Yi", 28.0, 103.0),
    ("Yoruba", 8.0, 5.0),
)

TRUE_COORDS: dict[str, tuple[float, float]] = {
    "Pathan": (33.8, 70.5),
    "Balochi": (28.5, 65.5),
    "Brahui": (29.0, 66.5),
    "Sindhi": (25.5, 68.5),
    "Makrani": (26.0, 63.5),
    "Burusho": (36.3, 74.6),
    "Kalash": (35.7, 71.7),
    "Hazara": (33.8, 66.8),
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
    "Han-NChina": (36.5, 116.0),
}

PRETTY_NAME: dict[str, str] = {
    "BantuKenya": "Bantu (Kenya)",
    "BantuSouthAfrica": "Bantu (S. Africa)",
    "BiakaPygmy": "Biaka Rainforest",
    "MbutiPygmy": "Mbuti Rainforest",
    "Han-NChina": "Han (N. China)",
    "Italian": "Italian (Bergamo)",
    "Orcadian": "Orcadian (Scotland)",
}

REGION_MAP: dict[str, str] = {
    "French": "Europe", "Russian": "Europe", "Basque": "Europe", "Orcadian": "Europe",
    "Sardinian": "Europe", "Italian": "Europe", "Tuscan": "Europe",
    "Adygei": "Caucasus / Middle East", "Palestinian": "Caucasus / Middle East",
    "Druze": "Caucasus / Middle East", "Bedouin": "Caucasus / Middle East",
    "Mozabite": "Caucasus / Middle East",
    "Pathan": "Central & South Asia", "Balochi": "Central & South Asia",
    "Makrani": "Central & South Asia", "Sindhi": "Central & South Asia",
    "Brahui": "Central & South Asia", "Burusho": "Central & South Asia",
    "Hazara": "Central & South Asia", "Kalash": "Central & South Asia",
    "Uygur": "Central & South Asia",
    "Yakut": "East/SE Asia & Siberia", "Han": "East/SE Asia & Siberia",
    "Han-NChina": "East/SE Asia & Siberia", "Mongola": "East/SE Asia & Siberia",
    "Tu": "East/SE Asia & Siberia", "Japanese": "East/SE Asia & Siberia",
    "Cambodian": "East/SE Asia & Siberia", "Xibo": "East/SE Asia & Siberia",
    "Daur": "East/SE Asia & Siberia", "Oroqen": "East/SE Asia & Siberia",
    "Yi": "East/SE Asia & Siberia", "Tujia": "East/SE Asia & Siberia",
    "Hezhen": "East/SE Asia & Siberia", "Dai": "East/SE Asia & Siberia",
    "Miao": "East/SE Asia & Siberia", "Naxi": "East/SE Asia & Siberia",
    "She": "East/SE Asia & Siberia", "Lahu": "East/SE Asia & Siberia",
    "Mandenka": "Sub-Saharan Africa", "BantuKenya": "Sub-Saharan Africa",
    "Yoruba": "Sub-Saharan Africa", "BiakaPygmy": "Sub-Saharan Africa",
    "BantuSouthAfrica": "Sub-Saharan Africa", "MbutiPygmy": "Sub-Saharan Africa",
    "San": "Sub-Saharan Africa",
    "Melanesian": "Oceania", "Papuan": "Oceania",
    "Maya": "Americas", "Pima": "Americas", "Colombian": "Americas",
    "Karitiana": "Americas", "Surui": "Americas",
}

REGION_ORDER: tuple[str, ...] = (
    "Europe",
    "Central & South Asia",
    "Caucasus / Middle East",
    "East/SE Asia & Siberia",
    "Sub-Saharan Africa",
    "Americas",
    "Oceania",
)

REGION_COLORS: dict[str, str] = {
    "Europe": "#5989B8",
    "Central & South Asia": "#7B5EA7",
    "Caucasus / Middle East": "#D48A3B",
    "East/SE Asia & Siberia": "#6FA37A",
    "Sub-Saharan Africa": "#B85D53",
    "Americas": "#4E9A9A",
    "Oceania": "#8C6D5A",
}

CONTINENT_ORDER: tuple[str, ...] = ("EUR", "SAS", "EAS", "AFR", "AMR")

CONTINENT_LABELS: dict[str, str] = {
    "EUR": "European-like",
    "SAS": "South Asian-like",
    "EAS": "East Asian-like",
    "AFR": "Sub-Saharan African-like",
    "AMR": "Indigenous American-like",
}

CONTINENT_COLORS: dict[str, str] = {
    "EUR": "#5989B8",
    "SAS": "#5E3C8A",
    "EAS": "#6FA37A",
    "AFR": "#B85D53",
    "AMR": "#4E9A9A",
}

CONTINENT_POPS: dict[str, tuple[str, ...]] = {
    "EUR": ("Orcadian", "French", "Basque", "Italian", "Tuscan", "Sardinian", "Russian"),
    "SAS": ("Pathan", "Sindhi", "Balochi", "Brahui", "Makrani", "Kalash", "Burusho"),
    "EAS": (
        "Han", "Han-NChina", "Japanese", "Cambodian", "Dai", "Tujia", "Miao", "Yi",
        "Naxi", "She", "Lahu", "Daur", "Mongola", "Oroqen", "Xibo", "Hezhen", "Tu", "Yakut",
    ),
    "AFR": ("Yoruba", "Mandenka", "BantuKenya", "BantuSouthAfrica", "BiakaPygmy", "MbutiPygmy", "San"),
    "AMR": ("Maya", "Pima", "Colombian", "Karitiana", "Surui"),
}

REGION_NATURAL_EARTH: dict[str, dict[str, Any]] = {
    "Europe": {
        "strong_pops": {
            "French": {"adm0": {"France", "Belgium", "Switzerland", "Luxembourg"}},
            "Orcadian": {"adm0": {"United Kingdom", "Ireland"}},
            "Basque": {"adm0": {"Spain", "France", "Andorra"}},
            "Italian": {"adm0": {"Italy", "Switzerland"}},
            "Tuscan": {"adm0": {"Italy"}},
            "Sardinian": {"adm0": {"Italy"}},
            "Russian": {"adm1": {("Russia", n) for n in ("Vologda", "Arkhangel'sk", "Yaroslavl'", "Kostroma", "Kirov", "Ivanovo", "Vladimir", "Nizhegorod", "Moskovskaya", "Tver'", "Novgorod", "Leningrad", "Pskov", "Smolensk", "Karelia")}},
        },
        "broad_adm0": {
            "United Kingdom", "Ireland", "France", "Spain", "Portugal", "Belgium",
            "Netherlands", "Luxembourg", "Switzerland", "Germany", "Italy", "Austria",
            "Denmark", "Norway", "Sweden", "Poland", "Czechia",
        },
        "strong_color": "#5989B8",
        "broad_color": "#96B7D7",
        "anchor_lonlat": (-1.5, 46.8),
    },
    "Central & South Asia": {
        "strong_pops": {
            "Pathan": {
                "adm1": {
                    ("Pakistan", "K.P."), ("Pakistan", "F.A.T.A."), ("Pakistan", "F.C.T."),
                    ("Afghanistan", "Nangarhar"), ("Afghanistan", "Kunar"), ("Afghanistan", "Laghman"),
                    ("Afghanistan", "Khost"), ("Afghanistan", "Paktya"), ("Afghanistan", "Paktika"),
                    ("Afghanistan", "Zabul"), ("Afghanistan", "Kandahar"), ("Afghanistan", "Hilmand"),
                    ("Afghanistan", "Nimroz"), ("Afghanistan", "Logar"), ("Afghanistan", "Kabul"),
                    ("Afghanistan", "Ghazni"), ("Afghanistan", "Wardak"), ("Afghanistan", "Uruzgan"),
                }
            },
            "Balochi": {"adm1": {("Pakistan", "Baluchistan"), ("Afghanistan", "Nimroz"), ("Afghanistan", "Hilmand")}},
            "Brahui": {"adm1": {("Pakistan", "Baluchistan")}},
            "Makrani": {"adm1": {("Pakistan", "Baluchistan")}},
            "Sindhi": {"adm1": {("Pakistan", "Sind")}},
            "Kalash": {"adm1": {("Pakistan", "K.P."), ("Pakistan", "Northern Areas")}},
            "Burusho": {"adm1": {("Pakistan", "Northern Areas"), ("Pakistan", "Azad Kashmir")}},
            "Hazara": {"adm1": {("Afghanistan", "Bamyan"), ("Afghanistan", "Daykundi"), ("Afghanistan", "Ghazni"), ("Afghanistan", "Ghor")}},
            "Uygur": {"adm1": {("China", "Xinjiang")}},
        },
        "broad_adm1": {("Pakistan", "Punjab"), ("India", "Punjab"), ("India", "Gujarat"), ("India", "Rajasthan"), ("India", "Haryana")},
        "strong_color": "#7B5EA7",
        "broad_color": "#C2B3D9",
        "anchor_lonlat": (66.8, 29.2),
    },
    "Caucasus / Middle East": {
        "strong_pops": {
            "Palestinian": {"adm0": {"Palestine", "Israel", "Jordan", "Lebanon"}},
            "Druze": {"adm0": {"Lebanon", "Syria", "Israel", "Jordan"}},
            "Bedouin": {"adm0": {"Jordan", "Saudi Arabia", "Israel", "Egypt"}},
            "Adygei": {"adm0": {"Georgia", "Armenia", "Azerbaijan"}},
            "Mozabite": {"adm0": {"Algeria", "Tunisia", "Morocco"}},
        },
        "broad_adm0": {"Turkey", "Syria", "Lebanon", "Jordan", "Iraq", "Georgia", "Armenia", "Egypt", "Tunisia", "Morocco", "Algeria"},
        "strong_color": "#D48A3B",
        "broad_color": "#E9C193",
        "anchor_lonlat": (35.3, 32.0),
    },
    "East/SE Asia & Siberia": {
        "strong_pops": {
            "Han": {"adm0": {"China", "Taiwan"}},
            "Han-NChina": {"adm0": {"China"}},
            "Japanese": {"adm0": {"Japan"}},
            "Cambodian": {"adm0": {"Cambodia", "Thailand", "Vietnam", "Laos"}},
            "Mongola": {"adm0": {"Mongolia"}},
            "Yakut": {"adm1": {("Russia", "Sakha (Yakutia)")}},
        },
        "broad_adm0": {"China", "Japan", "South Korea", "North Korea", "Taiwan", "Vietnam", "Thailand", "Cambodia", "Laos", "Myanmar", "Mongolia"},
        "strong_color": "#6FA37A",
        "broad_color": "#B3D1B9",
        "anchor_lonlat": (114.0, 32.0),
    },
    "Sub-Saharan Africa": {
        "strong_pops": {
            "Yoruba": {"adm0": {"Nigeria", "Benin", "Togo", "Ghana"}},
            "Mandenka": {"adm0": {"Senegal", "Gambia", "Mali", "Guinea", "Guinea-Bissau"}},
            "BantuKenya": {"adm0": {"Kenya", "Uganda", "Tanzania"}},
            "BantuSouthAfrica": {"adm0": {"South Africa", "Botswana", "Zimbabwe"}},
            "San": {"adm0": {"Namibia", "Botswana", "South Africa"}},
            "BiakaPygmy": {"adm0": {"Central African Republic", "Republic of the Congo", "Cameroon"}},
            "MbutiPygmy": {"adm0": {"Democratic Republic of the Congo"}},
        },
        "broad_adm0": {"Nigeria", "Ghana", "Senegal", "Mali", "Cameroon", "Kenya", "Tanzania", "Uganda", "South Africa", "Namibia", "Botswana"},
        "strong_color": "#B85D53",
        "broad_color": "#DCA6A0",
        "anchor_lonlat": (7.5, 8.5),
    },
    "Americas": {
        "strong_pops": {
            "Maya": {"adm0": {"Mexico", "Guatemala", "Belize", "Honduras"}},
            "Pima": {"adm0": {"Mexico"}},
            "Colombian": {"adm0": {"Colombia", "Ecuador", "Venezuela"}},
            "Karitiana": {"adm0": {"Brazil", "Peru", "Bolivia"}},
            "Surui": {"adm0": {"Brazil"}},
        },
        "broad_adm0": {"Mexico", "Guatemala", "Colombia", "Peru", "Bolivia", "Ecuador", "Brazil"},
        "strong_color": "#4E9A9A",
        "broad_color": "#9ECECE",
        "anchor_lonlat": (-90.0, 17.5),
    },
    "Oceania": {
        "strong_pops": {
            "Papuan": {"adm0": {"Papua New Guinea"}},
            "Melanesian": {"adm0": {"Solomon Islands", "Papua New Guinea", "Vanuatu"}},
        },
        "broad_adm0": {"Papua New Guinea", "Solomon Islands", "Vanuatu", "Fiji"},
        "strong_color": "#8C6D5A",
        "broad_color": "#C7B3A6",
        "anchor_lonlat": (145.0, -5.5),
    },
}


@dataclasses.dataclass
class ReferenceBundle:
    """Paths and parsed metadata for all cached public reference tables."""

    cache_dir: Path
    hgdp_gz_path: Path
    pop_names: list[str]
    pop_coords: dict[str, tuple[float, float]]
    yhaplo_dir: Path
    kgp_supplement_path: Path | None = None
    kgp_profiles_path: Path | None = None


def ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile=certifi.where())


def get_default_cache_dir(cache_dir: str | os.PathLike[str] | None = None) -> Path:
    if cache_dir is not None:
        p = Path(cache_dir).expanduser().resolve()
    elif os.environ.get("GENEATLAS_CACHE_DIR"):
        p = Path(os.environ["GENEATLAS_CACHE_DIR"]).expanduser().resolve()
    else:
        p = (Path.home() / ".geneatlas_cache").resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def download_file(
    url: str,
    dest: Path,
    label: str,
    timeout: int = 120,
    quiet: bool = False,
) -> Path:
    """Atomically download a public URL over certifi-verified HTTPS into `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".part")

    if not quiet:
        print(f"  [cache] Downloading {label} ...", flush=True)

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        chunk_size = 256 * 1024
        with open(tmp_path, "wb") as out_f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if not quiet and total > 4 * 1024 * 1024:
                    pct = 100.0 * downloaded / total
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    sys.stdout.write(f"\r          {mb_done:5.1f} / {mb_tot:5.1f} MB ({pct:4.0f}%)")
                    sys.stdout.flush()
        if not quiet and total > 4 * 1024 * 1024:
            sys.stdout.write("\n")
            sys.stdout.flush()

    os.replace(tmp_path, dest)
    return dest


def _parse_hgdp_click(click_path: Path) -> tuple[list[str], dict[str, tuple[float, float]]]:
    code = click_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"struct hgdpPopInfo pops\[\]\s*=\s*\{(.*?)\};", code, re.S)
    if m:
        pops = re.findall(r'\{\s*"([^"]+)"\s*,\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\}', m.group(1))
        if len(pops) == 53:
            names = [n for n, _, _ in pops]
            coords = {n: (float(lat), float(lon)) for n, lat, lon in pops}
            return names, coords
    names = [n for n, _, _ in FALLBACK_HGDP_53_POPS]
    coords = {n: (lat, lon) for n, lat, lon in FALLBACK_HGDP_53_POPS}
    return names, coords


def ensure_references(
    cache_dir: str | os.PathLike[str] | None = None,
    quiet: bool = False,
) -> ReferenceBundle:
    """Ensure HGDP 53-population allele frequencies and ISOGG Y-DNA tables exist in `~/.geneatlas_cache/`."""
    cdir = get_default_cache_dir(cache_dir)

    hgdp_gz = cdir / "hgdpGeo.txt.gz"
    if not hgdp_gz.exists() or hgdp_gz.stat().st_size < 10_000_000:
        download_file(
            UCSC_HGDP_GZ_URL,
            hgdp_gz,
            label="UCSC HGDP 53-population allele frequencies (hgdpGeo.txt.gz, ~55 MB)",
            timeout=300,
            quiet=quiet,
        )

    click_c = cdir / "hgdpClick.c"
    if not click_c.exists() or click_c.stat().st_size < 500:
        try:
            download_file(
                UCSC_HGDP_CLICK_URL,
                click_c,
                label="UCSC HGDP 53-population metadata (hgdpClick.c)",
                timeout=30,
                quiet=quiet,
            )
        except Exception:
            pass

    if click_c.exists():
        pop_names, pop_coords = _parse_hgdp_click(click_c)
    else:
        pop_names = [n for n, _, _ in FALLBACK_HGDP_53_POPS]
        pop_coords = {n: (lat, lon) for n, lat, lon in FALLBACK_HGDP_53_POPS}

    yhaplo_dir = cdir / "yhaplo"
    yhaplo_dir.mkdir(parents=True, exist_ok=True)
    for fname in YHAPLO_FILES:
        fpath = yhaplo_dir / fname
        if not fpath.exists() or fpath.stat().st_size < 10:
            download_file(
                f"{YHAPLO_BASE_URL}/{fname}",
                fpath,
                label=f"ISOGG Y-DNA table ({fname})",
                timeout=45,
                quiet=quiet,
            )

    from .supplement import PROFILES_FILENAME, SUPPLEMENT_FILENAME

    sup = cdir / SUPPLEMENT_FILENAME
    prof = cdir / PROFILES_FILENAME
    return ReferenceBundle(
        cache_dir=cdir,
        hgdp_gz_path=hgdp_gz,
        pop_names=pop_names,
        pop_coords=pop_coords,
        yhaplo_dir=yhaplo_dir,
        kgp_supplement_path=sup if sup.exists() else None,
        kgp_profiles_path=prof if prof.exists() else None,
    )


# 1000 Genomes supplement populations (used only when the optional supplement has been built).
def _register_kgp_populations() -> None:
    from .supplement import KGP_POPS

    for code, (pretty, lat, lon, region, spec) in KGP_POPS.items():
        TRUE_COORDS.setdefault(code, (lat, lon))
        PRETTY_NAME.setdefault(code, pretty)
        REGION_MAP.setdefault(code, region)
        REGION_NATURAL_EARTH.setdefault(region, {}).setdefault("strong_pops", {}).setdefault(code, spec)
    cont = {"Europe": "EUR", "Central & South Asia": "SAS", "East/SE Asia & Siberia": "EAS", "Sub-Saharan Africa": "AFR"}
    for code, (_p, _la, _lo, region, _s) in KGP_POPS.items():
        c = cont.get(region)
        if c and code not in CONTINENT_POPS[c]:
            CONTINENT_POPS[c] = tuple(CONTINENT_POPS[c]) + (code,)


_register_kgp_populations()
