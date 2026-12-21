# GeneAtlas

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2E7D32)](LICENSE)
[![Privacy: 100% Local](https://img.shields.io/badge/privacy-100%25%20local%20%C2%B7%20zero%20uploads-E1A33B)](#privacy-guarantee)
[![Report: Self-Contained HTML](https://img.shields.io/badge/output-offline%20HTML%20%2B%20Cartopy%20maps-5989B8)](#what-geneatlas-produces)

**Own your DNA analysis — 100% local, open-source cartographic ancestry, chromosome painting, ancient-DNA streams, parental lineages & non-medical traits. Zero cloud uploads.**

Most consumer DNA websites lock your genome behind recurring paywalls, give opaque continental percentages, and retain your raw genetic data on corporate servers. **GeneAtlas** runs entirely on your own computer against peer-reviewed academic reference datasets (Stanford/CEPH **HGDP** 53 global populations, **ISOGG** Y-DNA phylogeny, the **Allen Ancient DNA Resource (AADR)**, and published GWAS catalogs) to generate a single, portable, self-contained **HTML report** with publication-grade **Cartopy + Natural Earth** maps.

---

## Privacy Guarantee

- **Your DNA file never leaves your computer.** All genotype parsing, maximum-likelihood modeling, Hidden Markov Model chromosome painting, map rendering, and HTML generation run 100% locally in Python.
- On the very first run, GeneAtlas caches **public, non-personal academic reference files** in `~/.geneatlas_cache/` over `certifi`-verified HTTPS:
  - UCSC HGDP 53-population allele frequency table (`hgdpGeo.txt.gz`, ~55 MB) + `hgdpClick.c`
  - ISOGG Y-DNA phylogeny & SNP tables from `23andMe/yhaplo` (<1 MB)
  - Natural Earth 1:50m & 1:10m public-domain cartographic boundaries
  After the initial cache, GeneAtlas runs **completely offline**.
- The generated `.html` report embeds every map and chart as base64 PNGs with **zero external scripts, fonts, trackers, or network requests**.

---

## Quickstart

### 1. Install
Requires **Python 3.10 or newer**:

```bash
git clone https://github.com/HRRZMDev/GeneAtlas.git
cd GeneAtlas
pip install -e .
```

*(Alternatively, install dependencies with `pip install -r requirements.txt` and invoke `python -m geneatlas ...`)*

### 2. Generate Your Offline DNA Report

```bash
geneatlas path/to/your_raw_dna_file.txt --out my_geneatlas_report.html
```

Open `my_geneatlas_report.html` in any browser — click any map or chart to open the full-screen zoom lightbox.

**Supported raw DNA formats (auto-detected, `.txt` / `.csv` / `.gz` / `.zip`):**
- **AncestryDNA** (5-column tab-separated `.txt` or `.zip`)
- **23andMe** (4-column tab-separated `.txt` or `.zip`)
- **MyHeritage** (comma-separated `.csv` or `.zip`)
- **FamilyTreeDNA (FTDNA)** (Build 37 Family Finder `.csv` / `.csv.gz` / `.zip`)

---

## What GeneAtlas Produces

| Section | Analysis & Visualization |
| :--- | :--- |
| **1. Chip QC & Relatedness** | Auto-detects vendor format, build, SNP call rate, genetic sex (**XY** vs. **XX**), and scans autosomal **Runs of Homozygosity (ROH)** for parental relatedness. |
| **2. Global Genetic Closeness (53 Ethnicities)** | Exact diploid allele-frequency log-likelihood & RMS distance across ~300,000+ unambiguous non-palindromic SNPs against all 53 HGDP world populations, rendered on an **Equal Earth world map** + **2-column ranked bar chart**. |
| **3. Regional Affinity & 2-Way Mixture Oracle** | Screens all **1,378 population pairs** (`53 × 52 / 2`) via closed-form Gram least-squares + exact diploid maximum likelihood, auto-explains single-population *"midpoint effects"*, and renders a **dynamic regional Cartopy affinity map** highlighting your top matching countries & admin-1 provinces. |
| **4. Chromosome Painting & Maternal Chr X** | Dynamic 5-way continental (**EUR / SAS / EAS / AFR / AMR**) forward–backward **Hidden Markov Model (HMM)** karyogram across **Chromosomes 1–22 + X** (haploid 100% maternal X for XY males; diploid X for XX females). |
| **5. Paternal Y-DNA Deep Sub-Branch Caller** | Traverses all called Y-chromosome SNPs against the authoritative **ISOGG** tree (auto-skipped for XX females), reporting both your confirmed derived path and which downstream sibling sub-branches are **ruled out** vs. **open candidates**. |
| **6. Ancient DNA Streams *(Optional)*** | Estimates 7 canonical Holocene/Pleistocene streams (**Western Hunter-Gatherer**, **Anatolian Farmer**, **Steppe / Yamnaya**, **Iranian Farmer**, **AASI proxy**, **East Asian**, **Sub-Saharan African**) with a **stacked population comparison chart** + **Cartopy ancient migrations map**. |
| **7. Non-Medical Phenotypical & Sensory Traits** | Pigmentation (**HIrisPlex-S** core), **ABO blood group**, adult lactase persistence (`MCM6/LCT`), `TAS2R38` bitter taste, `OR5A1` floral/violet β-ionone scent, `OR2M7` asparagus odor, `OR6A2` cilantro, photic sun-sneeze (`ACHOO`), `CYP1A2` caffeine, `ACTN3` muscle fiber, `ABCC11` earwax, `TENM2` sound sensitivity, hair/facial morphology & circadian markers. |
| **8. Archaic Variants & Selection Sweeps** | Peer-reviewed **Neanderthal & Denisovan** introgression tag SNPs (`BNC2`, `TLR1–6–10`, `OAS1`, `STAT2`, `LZTFL1/3p21.31`, `POU2F3`, `EPAS1`) and textbook **positive-selection sweeps** (`FADS1/2`, `TRPM8`, `KITLG`, `LCT`, `SLC24A5`, `SLC45A2`, `EDAR`, `ACKR1`). |
| **9. Genome-Wide Heterozygosity** | Compares your observed genome-wide heterozygosity against the expected heterozygosity ($2pq$) of all 53 HGDP global populations. |

---

## Deep-History Ancient DNA Modes (`--with-ancient` & `--download-aadr`)

GeneAtlas supports two 100% local ways to enable the 7-stream ancient-DNA decomposition and Holocene migrations map:

### Mode A: Fast Pre-Computed Summary Table (`--with-ancient` / `--ancient-ref`)
Uses a compact (~15 MB) pre-computed 7-stream allele-frequency table (`aadr_ancient_7way.tsv.gz`, containing zero individual-level genotypes):

```bash
# Auto-fetch/use cached ~/.geneatlas_cache/aadr_ancient_7way.tsv.gz
geneatlas your_raw_dna.txt --with-ancient --out my_report.html

# Or point directly to a local .tsv.gz file
geneatlas your_raw_dna.txt --ancient-ref path/to/aadr_ancient_7way.tsv.gz --out my_report.html
```

### Mode B: Full Reproducible Local Build from Harvard Dataverse AADR (`--download-aadr`)
Downloads the public **Allen Ancient DNA Resource (AADR)** archive directly from Harvard Dataverse (`doi:10.7910/DVN/FFIDCW`, Mallick et al. 2024) and compiles `aadr_ancient_7way.tsv.gz` locally on your machine:

```bash
# One-command build + report generation
geneatlas your_raw_dna.txt --download-aadr --out my_report.html

# Or build the compact ancient reference table standalone via scripts/build_ancient_ref.py:
python scripts/build_ancient_ref.py --download --panel compatibility_HO
```

*(If neither flag is passed, GeneAtlas runs using the core HGDP + ISOGG references and includes an informational note in Section 6 explaining how to enable ancient-DNA streams.)*

---

## Extra Reference Populations: 1000 Genomes (`--aadr-prefix`)

HGDP has no samples from several large populations (for example England, Ireland, Pakistani Punjab, Bangladesh or South India), so people from those backgrounds get matched to the nearest stand-in. The AADR release also contains the **1000 Genomes Project** genomes, so GeneAtlas can add **20 unadmixed 1000 Genomes populations** from Europe, South Asia, East Asia and Africa (British, NW European, Finnish, Iberian, Tuscan, Punjabi, Gujarati, Bengali, Telugu, Sri Lankan Tamil, Han, Southern Han, Dai, Kinh, Japanese, Yoruba, Esan, Luhya, Gambian, Mende):

```bash
geneatlas your_raw_dna.txt --aadr-prefix ~/Downloads/v66.p1_1240K.aadr.patch.PUB --out report.html
```

This builds, locally and once, a per-SNP allele-frequency table for the 20 populations (no individual genotypes) and each population's ancient-stream profile. The closeness ranking, mixture models and maps then use all 73 populations, and the ancient-ancestry comparison bars show the 1000 Genomes populations closest to *you* rather than a fixed list. The migrations map likewise draws only the routes relevant to your own ancestry streams.

---

## CLI Reference

```text
usage: geneatlas [-h] [-o OUT] [--with-ancient] [--ancient-ref PATH]
                 [--download-aadr] [--cache-dir DIR] [--export-figures DIR]
                 [-q] [-V]
                 raw_file
```

| Flag | Description |
| :--- | :--- |
| `raw_file` | Path to raw DNA file (`.txt`, `.csv`, `.gz`, or `.zip`). |
| `-o`, `--out <file>` | Output path for the self-contained HTML report (default: `geneatlas_report.html`). |
| `--with-ancient` | Enable 7-stream ancient-DNA analysis using the compact (~15 MB) AADR summary table. |
| `--ancient-ref <path>` | Path to a local compact 7-stream ancient allele-frequency `.tsv.gz` table. |
| `--download-aadr` | Download public AADR files from Harvard Dataverse and build the compact ancient table locally. |
| `--aadr-prefix <prefix>` | Build the ancient table **and** the 1000 Genomes reference supplement from AADR files you already downloaded (`<prefix>.ind/.snp/.geno`). One-off; results are cached. |
| `--cache-dir <dir>` | Custom cache directory for public academic datasets (default: `~/.geneatlas_cache/`). |
| `--export-figures <dir>` | Also export standalone high-DPI `.png` copies of all generated maps and charts. |
| `-q`, `--quiet` | Suppress terminal progress output. |

---

## Architecture & Repository Layout

```mermaid
flowchart LR
    A["Raw DNA File<br/>(.txt / .csv / .zip)"] --> B["geneatlas.parser<br/>Auto-format, Sex & ROH"]
    C["~/.geneatlas_cache/<br/>HGDP 53 · ISOGG · AADR"] --> D["geneatlas.ancestry<br/>53 Pops · 1,378 Pairs · Het"]
    B --> D
    D --> E["geneatlas.chromosome_painting<br/>5-Way Diploid/Haploid HMM"]
    B --> F["geneatlas.lineages & traits<br/>ISOGG Y-DNA · Traits · Sweeps"]
    B --> G["geneatlas.ancient<br/>7-Stream Ancient MLE"]
    D & E & F & G --> H["geneatlas.plots<br/>Cartopy + Natural Earth"]
    H --> I["geneatlas.report<br/>Offline HTML + Lightbox"]
```

```text
GeneAtlas/
├── geneatlas/
│   ├── __init__.py              # Package metadata & version
│   ├── __main__.py              # `python -m geneatlas` entry point
│   ├── cli.py                   # CLI argument parser & 7-stage pipeline runner
│   ├── parser.py                # Auto-detect AncestryDNA, 23andMe, MyHeritage, FTDNA + sex & ROH
│   ├── references.py            # Certifi-verified local cache (~/.geneatlas_cache/) & metadata
│   ├── ancestry.py              # 53-pop closeness, 1,378-pair mixture oracle & heterozygosity
│   ├── chromosome_painting.py   # 5-way continental (EUR/SAS/EAS/AFR/AMR) HMM + Chr X analysis
│   ├── ancient.py               # 7-stream ancient ancestry estimator & AADR GENO/TGENO builder
│   ├── supplement.py            # Optional 1000 Genomes reference supplement built from AADR
│   ├── lineages.py              # ISOGG Y-DNA phylogenetic caller & sub-branch elimination
│   ├── traits.py                # Non-medical traits, archaic tag SNPs & positive-selection sweeps
│   ├── plots.py                 # Cartopy Equal Earth maps, karyogram & Matplotlib charts
│   └── report.py                # Self-contained Georgia editorial HTML builder with lightbox
├── scripts/
│   └── build_ancient_ref.py     # Standalone Harvard Dataverse AADR -> compact .tsv.gz builder
├── tests/
│   └── test_geneatlas.py        # Offline synthetic test suite (zero personal data)
├── .github/workflows/ci.yml     # Automated multi-Python CI test workflow
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## How to Download Your Raw DNA File

### AncestryDNA
1. Sign in at **ancestry.com** and open **DNA → Settings** (gear icon, top right).
2. Scroll to **Actions → Download DNA Data** and click **Download**.
3. Confirm your password and email verification link, then pass the downloaded `.zip` (or unzipped `.txt`) directly to `geneatlas`.

### 23andMe
1. Sign in at **23andme.com** and open **Settings → 23andMe Data → View**.
2. Request your raw data download, complete verification, and pass the downloaded `.zip` / `genome_*.txt` file to `geneatlas`.

### MyHeritage
1. Sign in at **myheritage.com** and go to **DNA → Manage DNA kits**.
2. Click `⋯` next to your kit → **Download kit**, follow the email link, and pass the `.zip` / `.csv` to `geneatlas`.

### FamilyTreeDNA (FTDNA)
1. Sign in at **familytreedna.com** and open **Family Finder → Download Raw Data**.
2. Download **Build 37 Raw Data Concatenated** (`.csv` or `.csv.gz`) and pass it to `geneatlas`.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Scientific & Legal Disclaimer

- **Non-medical & educational use only:** GeneAtlas is an open-source educational and population-genetics tool for exploring ancestry, human evolutionary history, and non-clinical traits. It does **not** analyze disease risk, clinical diagnostics, or medical variants, and is not a substitute for professional medical or genetic counseling.
- **No affiliation:** GeneAtlas is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Ancestry.com, 23andMe, MyHeritage, or FamilyTreeDNA.
- **Academic attribution:** Reference analyses build on public allele-frequency data from the Stanford/CEPH Human Genome Diversity Project (Li et al. 2008; UCSC Genome Browser `hgdpGeo`), Y-DNA phylogeny curation from ISOGG and `23andMe/yhaplo` (Poznik 2016), the Allen Ancient DNA Resource (Mallick et al. 2024, `doi:10.7910/DVN/FFIDCW`), and public-domain vector cartography from Natural Earth.
