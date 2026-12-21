# GeneAtlas

**Own your DNA analysis — 100% local, open-source, cartographic ancestry, chromosome painting, lineages & non-medical traits. Zero cloud uploads.**

Most consumer DNA websites lock your genome behind paywalls, give vague continental percentages, and store your raw genetic data on corporate servers. **GeneAtlas** runs entirely on your own computer against public academic reference datasets (Stanford/CEPH HGDP 53 global populations, ISOGG Y-DNA phylogeny, and peer-reviewed GWAS catalogs) and builds a single, portable, self-contained HTML report with publication-grade **Cartopy + Natural Earth** maps.

---

## Privacy Guarantee

- **Your DNA file never leaves your computer.** All genotype parsing, statistical modeling, map rendering, and HTML generation run 100% locally in Python.
- On the very first run, GeneAtlas downloads **public, non-personal academic reference files** into `~/.geneatlas_cache/` (the UCSC HGDP 53-population allele frequency table ~55 MB, the ISOGG Y-DNA tree <1 MB, and Natural Earth base map shapefiles). After that, it works completely offline.
- The generated HTML report embeds all maps and charts as offline images with **zero external scripts, trackers, or network requests**.

---

## What GeneAtlas Produces

1. **Global Genetic Closeness Map & Ranked Chart (53 World Ethnicities)** — Computes your exact diploid allele-frequency likelihood across ~300,000+ unambiguous autosomal SNPs against all 53 HGDP populations and renders an Equal Earth world map + full ranked bar chart.
2. **2-Way Ancestry Mixture Oracle (1,378 Population Pairs)** — Tests every pair of the 53 HGDP ethnicities to identify your best-fitting 2-way mixtures and explains single-population "midpoint" effects.
3. **Chromosome Painting (Chromosomes 1–22 + X)** — Runs a local-ancestry Hidden Markov Model (HMM) across your chromosomes to visualize continental ancestry tracts (and for XY males, separately inspects the 100% maternal X chromosome).
4. **Paternal Y-DNA Deep Sub-Branch Analysis** — Automatically detects genetic sex; for males, checks all called Y-SNPs against the ISOGG tree to identify your haplogroup and rule out tested sibling sub-branches.
5. **Non-Medical Phenotypical & Sensory Traits** — Pigmentation (HIrisPlex-S core), ABO blood group, adult lactase persistence, bitter/PTC tasting (`TAS2R38`), floral/violet scent (`OR5A1`), asparagus odor (`OR2M7`), photic sneeze reflex ("ACHOO"), caffeine metabolism (`CYP1A2`), muscle fiber type (`ACTN3`), earwax (`ABCC11`), and more — each labeled with honest scientific confidence.
6. **Archaic (Neanderthal & Denisovan) Tag Variants & Evolutionary Sweeps** — Checks peer-reviewed archaic introgression markers (`BNC2`, `TLR1–6–10`, `OAS1`, `STAT2`, `3p21.31`, `EPAS1`) and famous positive-selection sweeps (`FADS1/FADS2`, `TRPM8`, `KITLG`, `LCT`, `SLC24A5`, `SLC45A2`).
7. **Genome-Wide Genetic Diversity (Heterozygosity)** — Compares your observed heterozygosity across ~300k+ SNPs against all 53 HGDP global populations.
8. **Interactive Offline HTML Report** — Clean editorial layout with a 2-column Table of Contents and click-to-zoom lightbox on every map and chart.

---

## How to Install & Use

### 1. Prerequisites
- Python **3.10 or newer** ([python.org](https://www.python.org/downloads/))

### 2. Install GeneAtlas
```bash
git clone https://github.com/<your-username>/GeneAtlas.git
cd GeneAtlas
pip install -e .
```
*(Or `pip install -r requirements.txt` and run `python -m geneatlas ...`)*

### 3. Run on Your Raw DNA File
```bash
geneatlas path/to/your_raw_dna_file.txt --out my_geneatlas_report.html
```
Then double-click `my_geneatlas_report.html` to open it in any web browser!

**Supported raw DNA formats (auto-detected):**
- **AncestryDNA** (`.txt` or `.zip` containing `.txt`, 5-column tab-separated)
- **23andMe** (`.txt` or `.zip`, 4-column tab-separated)
- **MyHeritage** (`.csv` or `.zip`, comma-separated)
- **FamilyTreeDNA (FTDNA)** (`.csv` or `.zip`, comma-separated)

---

## How to Download Your Raw DNA File

If you haven't exported your raw DNA data yet, here is how to download it from the major consumer testing services:

### AncestryDNA
1. Sign in at **ancestry.com** (or your regional Ancestry site) and go to **DNA → Settings** (gear icon, top right).
2. Scroll down to **Actions → Download DNA Data** and click **Download**.
3. Re-enter your password and confirm the verification email they send you.
4. Click the link in the email to download the `.zip` archive, and unzip it (or pass the `.zip` directly to `geneatlas`).

### 23andMe
1. Sign in at **23andme.com** and click your profile name in the top right → **Settings**.
2. Scroll to **23andMe Data** and click **View** (or **Request Your Raw Data**).
3. Complete the identity verification step and wait for the email notification that your download is ready.
4. Download the `.zip` file containing your `genome_*.txt` file.

### MyHeritage
1. Sign in at **myheritage.com** and go to **DNA → Manage DNA kits**.
2. Click the three dots (`⋯`) next to your kit and choose **Download kit**.
3. Accept the prompt and click the download link sent to your email to get your `.csv` (inside a `.zip`).

### FamilyTreeDNA (FTDNA)
1. Sign in at **familytreedna.com** and open **Family Finder → Download Raw Data**.
2. Choose **Build 37 Raw Data Concatenated** (`.csv.gz` or `.csv`) and save it locally.

---

## Scientific & Legal Disclaimer

- **Non-medical & educational use only:** GeneAtlas is an open-source educational and research tool for exploring ancestry, population genetics, and non-clinical traits. It does **not** analyze disease risk, clinical diagnostics, or medical variants, and is not a substitute for professional medical or genetic counseling.
- **No affiliation:** GeneAtlas is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Ancestry.com, 23andMe, MyHeritage, or FamilyTreeDNA. All third-party product names are trademarks of their respective owners and are referenced solely to describe compatible raw-file export formats.
- **Reference attribution:** Uses public allele frequency data from the Stanford/CEPH Human Genome Diversity Project (HGDP) via UCSC Genome Browser, Y-DNA phylogeny data from ISOGG / `23andMe/yhaplo`, and public-domain cartographic boundaries from Natural Earth.
