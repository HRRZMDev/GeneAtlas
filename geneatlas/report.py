"""Self-contained offline editorial HTML report generator for GeneAtlas.

Produces a single portable `.html` file with Georgia editorial typography,
embedded base64 PNG figures, a 2-column Table of Contents, and an offline
click-to-zoom lightbox — with zero external scripts, fonts, or network requests.
"""

from __future__ import annotations

import datetime as dt
import html
import os
from pathlib import Path

from . import __version__
from .ancestry import AncestryResults
from .ancient import ANCIENT_LABELS, ANCIENT_STREAMS, AncientResults
from .chromosome_painting import ChromosomePaintingResults
from .lineages import LineageResults
from .parser import ParsedDNA
from .plots import ReportFigures
from .references import CONTINENT_LABELS
from .traits import TraitsAndArchaicResults

REPORT_CSS = """
body{font-family:Georgia,serif;max-width:870px;margin:40px auto;padding:0 22px;line-height:1.58;color:#222;background:#fff}
h1{font-size:28px;margin-bottom:0.25em;color:#181818}
h2{margin-top:2.2em;border-bottom:1px solid #ddd;padding-bottom:5px;font-size:21px;color:#1d1d1d}
h3{margin-top:1.3em;font-size:17px;color:#2a2a2a}
table{border-collapse:collapse;margin:1em 0;font-size:14.8px;width:100%}
td,th{border:1px solid #ddd;padding:7px 10px;text-align:left;vertical-align:top}
th{background:#f4f3ef;font-weight:bold}
code{font-family:Consolas,Menlo,Monaco,monospace;font-size:13.2px;background:#f5f4f0;padding:1px 5px;border-radius:3px}
img{max-width:100%;margin:1em 0;cursor:zoom-in;border-radius:3px;transition:box-shadow .15s ease}
img:hover{box-shadow:0 2px 12px rgba(0,0,0,.13)}
.box{background:#f7f5ee;border-left:4px solid #E1A33B;padding:13px 17px;margin:1.1em 0}
.box-muted{background:#f6f8fa;border-left:4px solid #5989B8;padding:13px 17px;margin:1.1em 0}
.small{font-size:13.8px;color:#555}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12.2px;font-family:system-ui,-apple-system,sans-serif;background:#eef2f7;color:#244363;font-weight:600}
.toc{background:#faf9f5;border:1px solid #e4e0d5;border-radius:6px;padding:14px 20px;margin:1.4em 0}
.toc b{display:block;margin-bottom:6px;font-size:15px;color:#333}
.toc ol{margin:0;padding-left:22px;columns:2;column-gap:28px;font-size:14.2px;line-height:1.68}
.toc a{color:#2c5680;text-decoration:none}
.toc a:hover{text-decoration:underline}
footer{margin-top:3em;padding-top:1.2em;border-top:1px solid #e4e0d5;font-size:13.2px;color:#666}
#lb{display:none;position:fixed;inset:0;background:rgba(15,18,22,.88);z-index:9999;align-items:center;justify-content:center;padding:24px;cursor:zoom-out}
#lb.open{display:flex}
#lb img{max-width:95vw;max-height:93vh;background:#fff;padding:8px;border-radius:6px;cursor:zoom-out;box-shadow:0 8px 36px rgba(0,0,0,.45)}
@media (max-width:660px){.toc ol{columns:1}table{font-size:13.5px}}
""".strip()

LIGHTBOX_HTML = """
<div id="lb" onclick="this.classList.remove('open')"><img id="lb-img" alt="Zoomed figure"></div>
<script>
document.querySelectorAll('img[src^="data:image"]').forEach(function(el){
  if(el.id==='lb-img')return;
  el.title='Click to zoom';
  el.addEventListener('click',function(){
    document.getElementById('lb-img').src=this.src;
    document.getElementById('lb').classList.add('open');
  });
});
document.addEventListener('keydown',function(e){if(e.key==='Escape')document.getElementById('lb').classList.remove('open');});
</script>
""".strip()


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _img_tag(b64_data: str, alt: str) -> str:
    return f'<img src="data:image/png;base64,{b64_data}" alt="{_esc(alt)}">'


def _build_executive_summary(
    dna: ParsedDNA,
    ancestry: AncestryResults,
    painting: ChromosomePaintingResults,
    lineages: LineageResults,
    ancient: AncientResults,
) -> str:
    bp = ancestry.top_2way_pairs[0]
    parts: list[str] = []

    if ancestry.is_admixed_midpoint or (bp.region1 != bp.region2 and bp.weight2_pct >= 12.0):
        parts.append(
            f"Across {ancestry.n_snps:,} unambiguous autosomal SNPs compared against {len(ancestry.closeness_53)} reference populations ({'HGDP + 1000 Genomes' if len(ancestry.closeness_53) > 53 else 'HGDP'}), "
            f"your genome is best modeled as a <b>two-way mixture of ≈{bp.weight1_pct:.0f}% {_esc(bp.region1)}-like</b> "
            f"(closest reference: <b>{_esc(bp.pretty1)}</b>) and <b>≈{bp.weight2_pct:.0f}% {_esc(bp.region2)}-like</b> "
            f"(closest reference: <b>{_esc(bp.pretty2)}</b>)."
        )
    else:
        top1 = ancestry.closeness_53[0]
        top2 = ancestry.closeness_53[1]
        parts.append(
            f"Across {ancestry.n_snps:,} unambiguous autosomal SNPs compared against {len(ancestry.closeness_53)} reference populations ({'HGDP + 1000 Genomes' if len(ancestry.closeness_53) > 53 else 'HGDP'}), "
            f"your genome clusters most closely with <b>{_esc(top1.region)}</b> populations "
            f"(closest references: <b>{_esc(top1.pretty_name)}</b> and <b>{_esc(top2.pretty_name)}</b>)."
        )

    if lineages.is_male:
        mt_clause = (
            f", and your direct maternal mtDNA indicator matches <b>{_esc(lineages.mt_haplogroup)}</b>"
            if lineages.mt_haplogroup and "Not" not in lineages.mt_haplogroup and "Unresolved" not in lineages.mt_haplogroup
            else ""
        )
        parts.append(
            f"Your direct paternal Y-DNA lineage is <b>{_esc(lineages.y_haplogroup_short)}</b> "
            f"(<code>{_esc(lineages.y_haplogroup_isogg)}</code>){mt_clause}."
        )
        if len(painting.active_continents) >= 2 and painting.x_delta_ll_vs_pure >= 10.0:
            x_mix = ", ".join(
                f"{painting.x_continent_pcts[c]:.0f}% {CONTINENT_LABELS[c]}"
                for c in painting.active_continents
                if painting.x_continent_pcts.get(c, 0.0) >= 3.0
            )
            parts.append(
                f"Because you are genetically male (XY), your single X chromosome comes 100% from your mother — "
                f"and local-ancestry painting shows your maternal X is mixed ({_esc(x_mix)})."
            )
    else:
        if lineages.mt_haplogroup and "Not" not in lineages.mt_haplogroup and "Unresolved" not in lineages.mt_haplogroup:
            parts.append(f"Your direct maternal mtDNA backbone indicator matches <b>{_esc(lineages.mt_haplogroup)}</b>.")

    if ancient.available:
        top_anc = [
            f"≈{ancient.proportions_pct[s]:.0f}% {ANCIENT_LABELS[s]}"
            for s in sorted(ANCIENT_STREAMS, key=lambda k: -ancient.proportions_pct.get(k, 0.0))
            if ancient.proportions_pct.get(s, 0.0) >= 5.0
        ]
        if top_anc:
            parts.append(f"In deep Holocene time, your autosomal ancestry decomposes into {_esc(', '.join(top_anc))}.")

    return " ".join(parts)


def build_html_report(
    dna: ParsedDNA,
    ancestry: AncestryResults,
    painting: ChromosomePaintingResults,
    lineages: LineageResults,
    traits_bundle: TraitsAndArchaicResults,
    ancient: AncientResults,
    figures: ReportFigures,
    out_path: str | os.PathLike[str],
) -> Path:
    """Assemble and write the complete self-contained offline HTML report."""
    today_str = dt.date.today().strftime("%d %B %Y").lstrip("0")
    exec_summary = _build_executive_summary(dna, ancestry, painting, lineages, ancient)

    sections: list[tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # Section 1: Your Data & Quality Control
    # -------------------------------------------------------------------------
    sex_disp = (
        f"Male / XY (non-PAR Chr X heterozygosity {dna.x_het_pct:.2f}%; {dna.n_y_called:,} Chr Y SNPs called)"
        if dna.genetic_sex == "XY"
        else f"Female / XX (non-PAR Chr X heterozygosity {dna.x_het_pct:.2f}%; {dna.n_y_called:,} Chr Y calls)"
    )
    roh = dna.roh_summary
    sec1 = f"""
<table>
  <tr><th>Item</th><th>Result</th></tr>
  <tr><td>Input file</td><td><code>{_esc(dna.source_name)}</code> ({_esc(dna.vendor_format)}, {_esc(dna.array_version)}, {_esc(dna.build)})</td></tr>
  <tr><td>Genotyped markers</td><td><b>{dna.called_snps:,}</b> called SNPs out of {dna.total_rows:,} rows ({dna.call_rate_pct:.2f}% call rate; {dna.missing_snps:,} no-calls)</td></tr>
  <tr><td>Genetic sex</td><td><b>{_esc(sex_disp)}</b></td></tr>
  <tr><td>Runs of homozygosity (ROH &ge;1.5 Mb)</td><td>{roh['n_segments']} segments, {roh['total_mb']:.1f} Mb total (longest {roh['max_mb']:.1f} Mb): {_esc(roh['interpretation'])}</td></tr>
  <tr><td>Reference-panel overlap</td><td><b>{ancestry.n_snps:,}</b> unambiguous non-palindromic autosomal SNPs ({ancestry.n_flipped:,} minus-strand alleles auto-aligned)</td></tr>
</table>
""".strip()
    sections.append(("Your data & quality checks", sec1))

    # -------------------------------------------------------------------------
    # Section 2: Global Genetic Closeness (53 HGDP World Ethnicities)
    # -------------------------------------------------------------------------
    top5_rows = "".join(
        f"<tr><td>#{r.rank}</td><td><b>{_esc(r.pretty_name)}</b></td><td>{_esc(r.region)}</td>"
        f"<td><b>{r.closeness_score:.1f}</b> / 100</td><td><code>{r.mean_ll:.5f}</code></td><td><code>{r.rms_dist:.5f}</code></td></tr>"
        for r in ancestry.closeness_53[:10]
    )
    sec2 = f"""
{_img_tag(figures.map_global_closeness_b64, "Equal Earth world map of genetic closeness across reference populations")}
<p>Every genotyped non-palindromic autosomal SNP in your raw file was compared locally against the published allele frequencies of the <b>53 Stanford/CEPH Human Genome Diversity Project (HGDP)</b> world populations (plus 20 <b>1000 Genomes</b> populations when the optional supplement is built), computing both exact diploid Hardy&ndash;Weinberg log-likelihood and root-mean-square (RMS) allele-frequency distance.</p>
{_img_tag(figures.chart_53_ethnicities_b64, "Ranked horizontal bar chart of genetic closeness across all reference populations")}
<table>
  <tr><th>Rank</th><th>HGDP Population</th><th>World Region</th><th>Closeness Score</th><th>Mean Log-Likelihood</th><th>RMS Distance</th></tr>
  {top5_rows}
</table>
""".strip()
    sections.append(("Global genetic closeness across world populations", sec2))

    # -------------------------------------------------------------------------
    # Section 3: Regional Ancestry & 2-Way Mixture Oracle
    _n_pairs = len(ancestry.closeness_53) * (len(ancestry.closeness_53) - 1) // 2
    # -------------------------------------------------------------------------
    reg_rows = "".join(
        f"<tr><td><b>{_esc(reg)}</b></td><td><b>{pct:.1f}%</b></td>"
        f"<td>{ancestry.region_ci_95_pct[reg][0]:.1f}% &ndash; {ancestry.region_ci_95_pct[reg][1]:.1f}%</td></tr>"
        for reg, pct in sorted(ancestry.region_proportions_pct.items(), key=lambda kv: -kv[1])
        if pct >= 0.5 or ancestry.region_ci_95_pct[reg][1] >= 1.5
    )
    oracle_source = ancestry.top_cross_region_pairs[:8] if ancestry.is_admixed_midpoint else ancestry.top_2way_pairs[:8]
    pair_rows = "".join(
        f"<tr><td>#{f.rank}</td><td><b>{f.weight1_pct:.1f}% {_esc(f.pretty1)}</b> + <b>{f.weight2_pct:.1f}% {_esc(f.pretty2)}</b></td>"
        f"<td>{_esc(f.region1)} + {_esc(f.region2)}</td>"
        f"<td><b>{f.delta_ll_vs_best_single:+,.0f}</b></td><td><code>{f.rms_dist:.5f}</code></td></tr>"
        for f in oracle_source
    )
    sec3 = f"""
{_img_tag(figures.map_regional_affinity_b64, "Regional cartographic affinity map highlighting best-fitting populations")}
<div class="box"><b>2-Way Mixture Insight.</b> {_esc(ancestry.midpoint_explanation)}</div>
<h3>Global regional ancestry proportions (constrained maximum likelihood)</h3>
<table>
  <tr><th>World Region</th><th>Estimated Share</th><th>95% Block-Jackknife CI</th></tr>
  {reg_rows}
</table>
<h3>Top 2-way population mixture models (out of all {_n_pairs:,} population pairs tested)</h3>
<table>
  <tr><th>Rank</th><th>2-Way Mixture Model</th><th>Regions</th><th>&Delta; Log-Likelihood vs. Best Single Pop</th><th>RMS Distance</th></tr>
  {pair_rows}
</table>
""".strip()
    sections.append((f"Regional affinity & 2-way mixture oracle ({_n_pairs:,} pairs)", sec3))

    # -------------------------------------------------------------------------
    # Section 4: Chromosome Painting & Maternal X-Chromosome Ancestry
    # -------------------------------------------------------------------------
    dip_bullets = "".join(
        f"<li><b>{_esc(st['label'])}:</b> {st['pct']:.1f}% of painted autosomal length</li>"
        for st in painting.diploid_state_pcts
        if st["pct"] >= 0.4
    )
    if painting.x_is_haploid and painting.n_x_aims > 0:
        x_parts = [
            f"<b>{painting.x_continent_pcts[c]:.1f}% {CONTINENT_LABELS[c]}</b>"
            for c in painting.active_continents
            if painting.x_continent_pcts.get(c, 0.0) >= 1.0
        ]
        if painting.x_delta_ll_vs_pure >= 10.0:
            x_note = (
                f"<li><b>Maternal X-chromosome finding (XY male):</b> Because men inherit their single X chromosome "
                f"<b>100% from their mother</b> (and zero from their father), Chr X directly tests your maternal side. "
                f"Your X chromosome paints as {', '.join(x_parts)}, beating a pure 100% "
                f"{_esc(CONTINENT_LABELS[painting.x_best_pure_continent])} X model by <b>+{painting.x_delta_ll_vs_pure:.1f} log-likelihood units</b> "
                f"&mdash; strong statistical evidence that your mother's side carries mixed ancestry.</li>"
            )
        else:
            x_note = (
                f"<li><b>Maternal X-chromosome finding (XY male):</b> Your 100% maternal X chromosome paints predominantly as "
                f"{', '.join(x_parts)} (&Delta;LL vs. single-origin {_esc(CONTINENT_LABELS[painting.x_best_pure_continent])}: "
                f"{painting.x_delta_ll_vs_pure:+.1f} units).</li>"
            )
    else:
        x_parts = [
            f"<b>{painting.x_continent_pcts[c]:.1f}% {CONTINENT_LABELS[c]}</b>"
            for c in painting.active_continents
            if painting.x_continent_pcts.get(c, 0.0) >= 1.0
        ]
        x_note = f"<li><b>X-chromosome summary (XX diploid):</b> Across {painting.n_x_aims:,} Chr X AIMs, your two X chromosomes paint as {', '.join(x_parts) or 'consistent with autosomes'}.</li>"

    tract_note = ""
    if painting.minor_continent and painting.n_minor_tracts_ge2mb > 0:
        mc_lbl = CONTINENT_LABELS[painting.minor_continent]
        timing = (
            "consistent with relatively recent admixture within the last few generations"
            if painting.max_minor_tract_mb >= 25.0
            else "consistent with multi-generational recombination"
        )
        tract_note = (
            f"<li><b>Tract lengths &amp; timing:</b> Detected {painting.n_minor_tracts_ge2mb} unbroken {_esc(mc_lbl)}-carrying tracts "
            f"&ge;2 Mb across your autosomes (median <b>{painting.median_minor_tract_mb:.1f} Mb</b>, longest <b>{painting.max_minor_tract_mb:.1f} Mb</b>), {_esc(timing)}.</li>"
        )

    sec4 = f"""
{_img_tag(figures.chart_chromosome_painting_b64, "Chromosome painting karyogram across chromosomes 1 to 22 and X")}
<p>Using <b>{painting.n_auto_aims:,}</b> LD-thinned autosomal and <b>{painting.n_x_aims:,}</b> X-chromosome ancestry-informative markers (AIMs, &ge;60 kb spacing) from the 5-way HGDP continental pools, GeneAtlas ran an unphased forward&ndash;backward Hidden Markov Model across all 22 autosomes and Chromosome X:</p>
<ul>
  {dip_bullets}
  {x_note}
  {tract_note}
</ul>
""".strip()
    sections.append(("Chromosome painting & X-chromosome inheritance", sec4))

    # -------------------------------------------------------------------------
    # Section 5: Parental Lineages (ISOGG Y-DNA Deep Sub-Branch & mtDNA)
    # -------------------------------------------------------------------------
    if lineages.is_male:
        up_chain = " &rarr; ".join(
            f"<b>{_esc(c.short_label)}</b> (<code>{_esc(c.snp_name)}+</code>)"
            for c in lineages.upstream_path[-7:]
        )
        sub_rows = "".join(
            f"<tr><td><b>{_esc(b.short_label)}</b> (<code>{_esc(b.clade)}</code>)</td>"
            f"<td><code>{_esc(b.snp_name)}</code>"
            + (f" ({_esc(b.rsid)}, {b.pos_hg19:,})" if b.pos_hg19 > 0 else " <i>(not on chip)</i>")
            + "</td>"
            + (
                f"<td>Ancestral (<b>&minus;</b>, <code>{_esc(b.user_allele)}</code>)</td>"
                if b.status == "ANCESTRAL"
                else "<td><b>Unresolved (candidate)</b></td>"
            )
            + f"<td>{_esc(b.geography)}</td></tr>"
            for b in lineages.downstream_branches
        )
        sub_table = (
            f"<h3>Downstream sub-branch check under {_esc(lineages.y_haplogroup_short)}</h3>"
            f"<table><tr><th>Sub-branch</th><th>Defining SNP (GRCh37)</th><th>Your Chip Call</th><th>Typical Geographic / Historical Context</th></tr>{sub_rows}</table>"
            if sub_rows
            else ""
        )
        y_html = f"""
<table>
  <tr><th>Parental Line</th><th>Haplogroup</th><th>Confidence</th><th>Interpretation</th></tr>
  <tr>
    <td><b>Paternal (Y-DNA)</b><br><span class="small">father's father's father&hellip;</span></td>
    <td><b>{_esc(lineages.y_haplogroup_short)}</b><br><code>{_esc(lineages.y_haplogroup_isogg)}</code></td>
    <td>{_esc(lineages.y_confidence)}<br><span class="small">({lineages.n_y_called:,} Y SNPs read)</span></td>
    <td>{_esc(lineages.y_summary)}</td>
  </tr>
  <tr>
    <td><b>Maternal (mtDNA)</b><br><span class="small">mother's mother's mother&hellip;</span></td>
    <td><b>{_esc(lineages.mt_haplogroup)}</b></td>
    <td>{_esc(lineages.mt_confidence)}</td>
    <td>{_esc(lineages.mt_summary)}</td>
  </tr>
</table>
<p class="small"><b>Confirmed Y-DNA phylogenetic path:</b> {up_chain}</p>
{sub_table}
""".strip()
    else:
        y_html = f"""
<table>
  <tr><th>Parental Line</th><th>Haplogroup</th><th>Confidence</th><th>Interpretation</th></tr>
  <tr>
    <td><b>Paternal (Y-DNA)</b></td>
    <td><i>Not applicable (XX)</i></td>
    <td>N/A</td>
    <td>{_esc(lineages.y_summary)}</td>
  </tr>
  <tr>
    <td><b>Maternal (mtDNA)</b><br><span class="small">mother's mother's mother&hellip;</span></td>
    <td><b>{_esc(lineages.mt_haplogroup)}</b></td>
    <td>{_esc(lineages.mt_confidence)}</td>
    <td>{_esc(lineages.mt_summary)}</td>
  </tr>
</table>
""".strip()
    sections.append(("Parental lineages (Y-DNA & mtDNA)", y_html))

    # -------------------------------------------------------------------------
    # Section 6: Ancient Ancestry Streams & Holocene Migrations
    # -------------------------------------------------------------------------
    if ancient.available and figures.chart_ancient_sources_b64 and figures.map_ancient_migrations_b64:
        anc_rows = "".join(
            f"<tr><td><b>{_esc(ANCIENT_LABELS[s])}</b></td>"
            f"<td><b>{ancient.proportions_pct[s]:.1f}%</b></td>"
            f"<td>{ancient.ci_95_pct[s][0]:.1f}% &ndash; {ancient.ci_95_pct[s][1]:.1f}%</td></tr>"
            for s in ANCIENT_STREAMS
        )
        sec6 = f"""
{_img_tag(figures.chart_ancient_sources_b64, "Stacked bar chart of 7 ancient ancestry streams compared against reference populations")}
<p>{_esc(ancient.status_note)}</p>
<table>
  <tr><th>Ancient / Basal Stream</th><th>Estimated Share</th><th>95% Block-Jackknife CI</th></tr>
  {anc_rows}
</table>
{_img_tag(figures.map_ancient_migrations_b64, "Cartopy Equal Earth map of ancient ancestry streams and Holocene migrations")}
<p class="small">Calibration note: microarray SNP ascertainment and proxy reference panels (such as South Indian tribal populations standing in for unsampled Pleistocene AASI) introduce ~3&ndash;6% baseline noise in minor columns even in single-origin reference samples (Lazaridis et al. 2014; Haak et al. 2015; Narasimhan et al. 2019; Mallick et al. 2024).</p>
""".strip()
    else:
        sec6 = f"""
<div class="box-muted">
  <b>Optional Deep-History Ancient DNA Module.</b> {_esc(ancient.status_note)}
  <ul style="margin:0.5em 0 0.2em 0">
    <li><code>geneatlas &lt;your_raw_dna.txt&gt; --with-ancient --out report.html</code> &mdash; fast mode using a compact (~15 MB) pre-computed 7-stream AADR allele-frequency table.</li>
    <li><code>geneatlas &lt;your_raw_dna.txt&gt; --download-aadr --out report.html</code> &mdash; full reproducible mode that downloads the public Allen Ancient DNA Resource (Harvard Dataverse <code>doi:10.7910/DVN/FFIDCW</code>) and builds the summary table locally via <code>scripts/build_ancient_ref.py</code>.</li>
  </ul>
</div>
""".strip()
    sections.append(("Ancient ancestry streams & deep history", sec6))

    # -------------------------------------------------------------------------
    # Section 7: Non-Medical Phenotypical & Sensory Traits
    # -------------------------------------------------------------------------
    trait_rows = "".join(
        f"<tr><td>{_esc(t.category)}</td><td><b>{_esc(t.trait_name)}</b><br><span class=\"small\"><i>{_esc(t.genes)}</i></span></td>"
        f"<td><code>{_esc(t.snps_display)}</code></td><td>{_esc(t.interpretation)}</td><td><span class=\"badge\">{_esc(t.confidence)}</span></td></tr>"
        for t in traits_bundle.traits
    )
    sec7 = f"""
<p>All genotypes below were read directly from your raw forward-strand chip calls. High-penetrance Mendelian or oligogenic loci (such as <i>HERC2</i> eye color, <i>ABO</i> blood group, <i>MCM6/LCT</i> lactase persistence, <i>TAS2R38</i> bitter tasting, <i>ACTN3</i>, and <i>ABCC11</i>) carry strong predictive weight; polygenic GWAS markers represent gentle statistical nudges rather than deterministic outcomes.</p>
<table>
  <tr><th>Category</th><th>Trait &amp; Gene</th><th>Called Genotype(s)</th><th>Biological Interpretation</th><th>Confidence</th></tr>
  {trait_rows}
</table>
""".strip()
    sections.append(("Non-medical phenotypical & sensory traits", sec7))

    # -------------------------------------------------------------------------
    # Section 8: Archaic (Neanderthal & Denisovan) Introgression Variants
    # -------------------------------------------------------------------------
    arch_rows = "".join(
        f"<tr><td><b><i>{_esc(a.locus)}</i></b></td><td><code>{_esc(a.rsid)}</code></td>"
        f"<td><b>{_esc(a.genotype)}</b> ({a.copies} {'copy' if a.copies == 1 else 'copies'})</td>"
        f"<td>{_esc(a.origin)}</td><td>{_esc(a.description)}</td></tr>"
        for a in traits_bundle.archaic_markers
    )
    sec8 = f"""
<p>Most non-African genomes carry roughly <b>1.5&ndash;2.2% Neanderthal DNA</b> (and Oceanian, East Asian, and South Asian populations carry additional Denisovan traces) inherited from Paleolithic admixture ~45,000&ndash;60,000 years ago. Consumer microarrays cannot measure total whole-genome archaic percentage accurately, but directly assay famous peer-reviewed archaic introgression tag variants:</p>
<table>
  <tr><th>Locus</th><th>Tag SNP</th><th>Your Genotype</th><th>Archaic Source</th><th>Functional &amp; Evolutionary Context</th></tr>
  {arch_rows}
</table>
""".strip()
    sections.append(("Archaic (Neanderthal & Denisovan) tag variants", sec8))

    # -------------------------------------------------------------------------
    # Section 9: Evolutionary Positive-Selection Sweeps
    # -------------------------------------------------------------------------
    sweep_rows = "".join(
        f"<tr><td><b><i>{_esc(sw.locus)}</i></b></td><td><code>{_esc(sw.snps_display)}</code></td>"
        f"<td>{_esc(sw.sweep_context)}</td><td><b>{_esc(sw.status)}</b></td></tr>"
        for sw in traits_bundle.selection_sweeps
    )
    sec9 = f"""
<p>Over the past 10,000&ndash;50,000 years, human populations adapted rapidly to agricultural diets, UV light levels, cold climates, and local pathogens. Here is your genotype profile across classic textbook positive-selection sweeps:</p>
<table>
  <tr><th>Gene / Locus</th><th>SNP &amp; Genotype</th><th>Selective Sweep</th><th>Your Status</th></tr>
  {sweep_rows}
</table>
""".strip()
    sections.append(("Evolutionary positive-selection sweeps", sec9))

    # -------------------------------------------------------------------------
    # Section 10: Genome-Wide Genetic Diversity (Heterozygosity)
    # -------------------------------------------------------------------------
    het_cmp_text = (
        "higher than the expected heterozygosity of every single one of the reference populations &mdash; a classic signature of <b>admixture heterozygosity</b> when parents trace back to distinct regional gene pools"
        if ancestry.user_het_rank == 1
        else f"ranking <b>#{ancestry.user_het_rank} out of {len(ancestry.closeness_53) + 1}</b> (your genome + all {len(ancestry.closeness_53)} reference populations)"
    )
    sec10 = f"""
{_img_tag(figures.chart_heterozygosity_b64, "Genome-wide heterozygosity compared against HGDP global populations")}
<p>Across the {ancestry.n_snps:,} non-palindromic autosomal SNPs shared with the HGDP panel, your observed heterozygosity (fraction of sites where your maternal and paternal chromosome copies carry different alleles) is <b>{ancestry.user_het_pct:.2f}%</b>, {het_cmp_text}.</p>
<p class="small">Technical note: consumer genotyping arrays (such as AncestryDNA, 23andMe, MyHeritage, and FTDNA) were designed primarily around variants common in Eurasian cohorts, so Sub-Saharan African populations appear lower in chip-SNP heterozygosity than they truly are in whole-genome sequencing.</p>
""".strip()
    sections.append(("Genetic diversity (heterozygosity) vs. global populations", sec10))

    # -------------------------------------------------------------------------
    # Section 11: Methods, Privacy & Scientific Disclaimers
    # -------------------------------------------------------------------------
    sec11 = f"""
<ul>
  <li><b>100% Local Privacy Architecture:</b> Generated locally by <b>GeneAtlas v{_esc(__version__)}</b> in Python. Your raw genotype file was parsed in memory on your own machine and was never uploaded to any external server. All maps and charts are embedded directly in this file with zero external scripts or network calls.</li>
  <li><b>Reference Datasets:</b> Stanford/CEPH Human Genome Diversity Project (HGDP-CEPH, 53 global populations, Li et al. 2008 / Cavalli-Sforza 2005) via UCSC Genome Browser (<code>hgdpGeo</code>); optionally 20 1000 Genomes Project populations (The 1000 Genomes Project Consortium 2015) taken from the AADR release; International Society of Genetic Genealogy (ISOGG) Y-DNA phylogeny curated by <code>23andMe/yhaplo</code> (Poznik 2016); Allen Ancient DNA Resource (AADR, Mallick et al. 2024) when ancient decomposition is enabled; and public-domain vector cartography from Natural Earth (1:50m &amp; 1:10m).</li>
  <li><b>Statistical Models:</b> Exact diploid Hardy&ndash;Weinberg allele-frequency log-likelihood and RMS distance across non-palindromic autosomal SNPs; closed-form Gram-matrix screening across all {_n_pairs:,} population pairs followed by bounded maximum-likelihood mixture optimization; leave-one-chromosome-out block-jackknife 95% confidence intervals; and a 15-state diploid / 5-state haploid forward&ndash;backward Hidden Markov Model for local-ancestry chromosome painting.</li>
  <li><b>Non-Medical Educational Use Only:</b> GeneAtlas analyzes ancestry, population genetics, and non-clinical traits only. It does not evaluate disease risk, pharmacogenomics, or clinical diagnostics, and is not medical advice.</li>
</ul>
""".strip()
    sections.append(("Methods, privacy & scientific disclaimers", sec11))

    # Assemble TOC + numbered sections
    toc_links = "".join(
        f'<li><a href="#sec-{idx}">{idx}. {_esc(title)}</a></li>'
        for idx, (title, _) in enumerate(sections, 1)
    )
    toc_html = f'<nav class="toc"><b>Contents</b><ol>{toc_links}</ol></nav>'

    body_sections = "\n\n".join(
        f'<h2 id="sec-{idx}">{idx}. {_esc(title)}</h2>\n{content}'
        for idx, (title, content) in enumerate(sections, 1)
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeneAtlas DNA Report &mdash; {_esc(dna.source_name)}</title>
<style>{REPORT_CSS}</style>
</head>
<body>
<h1>Your DNA: ancestry, chromosome painting, lineages &amp; traits</h1>
<p class="small">Generated {_esc(today_str)} by <b>GeneAtlas v{_esc(__version__)}</b> &middot; Computed 100% locally on your computer (zero cloud uploads, zero trackers). Raw genotypes are not embedded in this file. Non-medical &amp; educational analysis only.</p>
<div class="box"><b>In one paragraph.</b> {exec_summary}</div>
{toc_html}

{body_sections}

<footer>
  Generated offline with <b>GeneAtlas v{_esc(__version__)}</b> &middot; Click any map or chart to zoom full-screen (press <code>Esc</code> to close).
</footer>
{LIGHTBOX_HTML}
</body>
</html>
"""

    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(full_html, encoding="utf-8")
    return target
