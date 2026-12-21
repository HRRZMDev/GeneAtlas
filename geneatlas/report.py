"""Self-contained, offline interactive HTML report generator for GeneAtlas."""

from __future__ import annotations

import datetime as _dt
import html
from typing import Dict

from . import __version__
from .ancestry import AncestryResults
from .lineages import YDNAResult
from .parser import RawGenome
from .traits import TraitsAndSweeps


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _badge(conf: str) -> str:
    low = conf.lower()
    if low.startswith("high"):
        cls = "b-high"
    elif low.startswith("mod"):
        cls = "b-mod"
    else:
        cls = "b-low"
    return f'<span class="badge {cls}">{_esc(conf)}</span>'


def build_html_report(
    genome: RawGenome,
    anc: AncestryResults,
    ydna: YDNAResult,
    ts: TraitsAndSweeps,
    figures: Dict[str, str],
    title: str = "GeneAtlas DNA Report",
) -> str:
    now_str = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    top3 = anc.pop_results[:3]
    top_str = ", ".join(f"{r['pretty']} ({r['closeness_score']:.1f})" for r in top3)

    if anc.two_way_top:
        best_pair = anc.two_way_top[0]
        pair_sentence = (
            f"Testing all 1,378 pairs of HGDP populations finds your best 2-way mixture at "
            f"<b>{best_pair['w1_pct']:.0f}% {_esc(best_pair['pop1_pretty'])}</b> + "
            f"<b>{best_pair['w2_pct']:.0f}% {_esc(best_pair['pop2_pretty'])}</b> "
            f"(log-likelihood gain +{best_pair['delta_vs_single']:.5f}/SNP over the best single population)."
        )
    else:
        pair_sentence = ""

    ydna_sentence = ""
    if ydna.applicable and ydna.terminal_label:
        ydna_sentence = (
            f" Your paternal Y-DNA lineage resolves to <b>{_esc(ydna.terminal_label)}</b> "
            f"({_esc(ydna.geographic_context)})."
        )

    p = anc.painting
    paint_sentence = (
        f"Local-ancestry chromosome painting ({_esc(p['region_a'])} vs. {_esc(p['region_b'])}) "
        f"estimates <b>{p['total_a_pct']:.1f}% {_esc(p['region_a'])}-like</b> and "
        f"<b>{p['total_b_pct']:.1f}% {_esc(p['region_b'])}-like</b> autosomal ancestry."
    )

    # Section 3: 2-way mixture table
    oracle_rows = ""
    for rank, item in enumerate(anc.two_way_top[:12], 1):
        oracle_rows += (
            f"<tr><td>{rank}</td>"
            f"<td><b>{item['w1_pct']:.0f}% {_esc(item['pop1_pretty'])}</b> ({_esc(item['pop1_region'])}) + "
            f"<b>{item['w2_pct']:.0f}% {_esc(item['pop2_pretty'])}</b> ({_esc(item['pop2_region'])})</td>"
            f"<td><code>{item['mean_ll']:.5f}</code></td>"
            f"<td><code>+{item['delta_vs_single']:.5f}</code></td></tr>\n"
        )

    # Section 5: Y-DNA
    if ydna.applicable and ydna.terminal_label:
        chain_rows = "".join(
            f"<tr><td><code>{_esc(d['snp'])}</code></td><td><b>{_esc(d['hg'])}</b></td>"
            f"<td><code>{_esc(d['pos'])}</code></td><td><code>{_esc(d['anc'])}&rarr;{_esc(d['der'])}</code></td>"
            f"<td><b>{_esc(d['allele'])} (+)</b></td></tr>\n"
            for d in ydna.derived_chain
        )
        ruled_rows = "".join(
            f"<tr><td><code>{_esc(a['snp'])}</code></td><td>{_esc(a['hg'])}</td>"
            f"<td><code>{_esc(a['pos'])}</code></td><td><code>{_esc(a['anc'])}&rarr;{_esc(a['der'])}</code></td>"
            f"<td>{_esc(a['allele'])} (Ancestral &minus;)</td></tr>\n"
            for a in ydna.ruled_out_downstream
        )
        ruled_block = (
            f"<h3>Tested downstream / sibling sub-branches ruled out (Ancestral &minus;)</h3>"
            f"<table><tr><th>SNP</th><th>ISOGG Branch</th><th>GRCh37 Pos</th><th>Mutation</th><th>Your Call</th></tr>"
            f"{ruled_rows}</table>"
            if ruled_rows
            else "<p class='small'>No downstream child SNPs under your terminal branch were present on this chip.</p>"
        )
        ydna_html = f"""
        <div class="callout">
          <b>Terminal Y-DNA Call:</b> {_esc(ydna.terminal_label)} &nbsp;&bull;&nbsp;
          <b>ISOGG Clade:</b> <code>{_esc(ydna.terminal_isogg)}</code> &nbsp;&bull;&nbsp;
          <b>Geographic Context:</b> {_esc(ydna.geographic_context)}<br>
          <span class="small">Matched {ydna.matched_isogg_snps:,} ISOGG Y-SNPs out of {ydna.total_y_called:,} called Y-chromosome markers.</span>
        </div>
        <h3>Confirmed derived phylogenetic path (Root &rarr; Terminal Branch)</h3>
        <table>
          <tr><th>SNP</th><th>ISOGG Branch</th><th>GRCh37 Pos</th><th>Mutation</th><th>Your Call</th></tr>
          {chain_rows}
        </table>
        {ruled_block}
        """
    else:
        ydna_html = f"<p>{_esc(ydna.reason)}</p>"

    # Section 6: Traits + ABO
    abo = ts.abo_summary
    abo_html = (
        f"<div class='callout'><b>Predicted ABO Blood Group (non-clinical tag-SNP proxy):</b> "
        f"{_esc(abo['prediction'])} &nbsp; "
        f"<span class='small'>({_esc(abo['markers'])} &bull; {_esc(abo['confidence'])})</span></div>"
    )
    trait_rows = "".join(
        f"<tr><td>{_esc(t['category'])}</td><td><b><i>{_esc(t['gene'])}</i></b><br>"
        f"<span class='small'><code>{_esc(t['rsid'])}</code> &bull; {_esc(t['trait'])}</span></td>"
        f"<td><code><b>{_esc(t['gt'])}</b></code></td>"
        f"<td>{_esc(t['interpretation'])}</td>"
        f"<td>{_badge(t['confidence'])}</td></tr>\n"
        for t in ts.traits
    )

    # Section 7: Archaic + Sweeps
    archaic_rows = "".join(
        f"<tr><td><b><i>{_esc(a['locus'])}</i></b></td><td>{_esc(a['source'])}</td>"
        f"<td><code>{_esc(a['rsid'])}</code> <b>{_esc(a['gt'])}</b></td>"
        f"<td><b>{_esc(a['status'])}</b></td><td>{_esc(a['description'])}</td></tr>\n"
        for a in ts.archaic
    )
    sweep_rows = "".join(
        f"<tr><td><b><i>{_esc(s['locus'])}</i></b></td>"
        f"<td><code>{_esc(s['rsid'])}</code> <b>{_esc(s['gt'])}</b></td>"
        f"<td><b>{_esc(s['status'])}</b></td><td>{_esc(s['description'])}</td></tr>\n"
        for s in ts.sweeps
    )

    # Section 8: Heterozygosity top note
    het_rank_note = (
        "<b>higher than the expected heterozygosity of every single one of the 53 HGDP populations</b>"
        if anc.user_het_rank == 1
        else f"ranked <b>#{anc.user_het_rank} of 54</b> (53 HGDP global populations + you)"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
  body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:#222;background:#fdfcf9;margin:0;padding:0;line-height:1.6}}
  .wrap{{max-width:960px;margin:0 auto;padding:34px 26px 72px}}
  h1{{font-family:Georgia,"Times New Roman",serif;font-size:32px;margin:0 0 6px;color:#1b2631;letter-spacing:-0.3px}}
  .subtitle{{color:#5a6570;font-size:14px;margin-bottom:22px}}
  h2{{font-family:Georgia,"Times New Roman",serif;font-size:22px;color:#1b2631;border-bottom:1px solid #e2ddd2;padding-bottom:6px;margin-top:40px}}
  h3{{font-size:16px;color:#2c3e50;margin-top:22px;margin-bottom:8px}}
  .summary-box{{background:#f4f1ea;border-left:4px solid #3c6e9c;padding:16px 20px;border-radius:4px;margin:18px 0;font-size:15px}}
  .callout{{background:#f7f5ef;border:1px solid #e4dfd3;border-radius:6px;padding:12px 16px;margin:14px 0}}
  .toc{{background:#faf9f5;border:1px solid #e4e0d5;border-radius:6px;padding:14px 20px;margin:20px 0}}
  .toc b{{display:block;margin-bottom:6px;font-size:15px;color:#333}}
  .toc ol{{margin:0;padding-left:20px;columns:2;column-gap:28px;font-size:14px;line-height:1.7}}
  .toc a{{color:#2c5680;text-decoration:none}}.toc a:hover{{text-decoration:underline}}
  .kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin:16px 0}}
  .kpi{{background:#fff;border:1px solid #e6e2d8;border-radius:6px;padding:12px 14px}}
  .kpi .k-lbl{{font-size:11.5px;text-transform:uppercase;letter-spacing:0.4px;color:#6c757d}}
  .kpi .k-val{{font-size:19px;font-weight:700;color:#1b2631;margin-top:3px}}
  table{{width:100%;border-collapse:collapse;margin:14px 0 22px;font-size:13.8px;background:#fff}}
  th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #eae6dc;vertical-align:top}}
  th{{background:#f5f3ec;color:#333;font-weight:600;border-bottom:2px solid #ded8ca}}
  tr:hover td{{background:#fcfbf8}}
  code{{background:#f1efe9;padding:1px 5px;border-radius:3px;font-size:12.6px;color:#2c3e50}}
  .small{{font-size:12.5px;color:#666}}
  .badge{{display:inline-block;padding:2px 7px;border-radius:10px;font-size:11.5px;font-weight:600;white-space:nowrap}}
  .b-high{{background:#e4f2e8;color:#1f6835}}
  .b-mod{{background:#fcf1db;color:#8a5a00}}
  .b-low{{background:#f0edf5;color:#5c4678}}
  figure{{margin:18px 0 24px;text-align:center}}
  figure img{{max-width:100%;height:auto;border:1px solid #e6e2d8;border-radius:4px;cursor:zoom-in;transition:box-shadow .15s ease;background:#fff}}
  figure img:hover{{box-shadow:0 3px 14px rgba(0,0,0,.13)}}
  figcaption{{font-size:12.5px;color:#666;margin-top:6px}}
  .footer{{margin-top:48px;padding-top:16px;border-top:1px solid #e2ddd2;font-size:12.5px;color:#666}}
  #lb{{display:none;position:fixed;inset:0;background:rgba(15,18,22,.88);z-index:9999;align-items:center;justify-content:center;padding:24px;cursor:zoom-out}}
  #lb.open{{display:flex}}
  #lb img{{max-width:95vw;max-height:93vh;background:#fff;padding:8px;border-radius:6px;cursor:zoom-out;box-shadow:0 8px 36px rgba(0,0,0,.45)}}
  @media (max-width:640px){{.toc ol{{columns:1}}}}
</style>
</head>
<body>
<div class="wrap">
  <h1>{_esc(title)}</h1>
  <div class="subtitle">
    Generated 100% locally by <b>GeneAtlas v{_esc(__version__)}</b> on {_esc(now_str)} &bull;
    Source: <code>{_esc(genome.filename)}</code> ({_esc(genome.source_format)}) &bull; Zero cloud uploads
  </div>

  <div class="summary-box">
    <b>In one paragraph.</b> Across <b>{anc.n_snps:,}</b> unambiguous autosomal SNPs matched to the Stanford/CEPH HGDP 53-population panel,
    your closest single reference populations are <b>{_esc(top_str)}</b>. {pair_sentence} {paint_sentence}{ydna_sentence}
    Your genome-wide heterozygosity is <b>{anc.user_het_pct:.2f}%</b> (rank #{anc.user_het_rank} of 54).
  </div>

  <nav class="toc">
    <b>Contents</b>
    <ol>
      <li><a href="#sec-1">Genome Summary &amp; Quality Metrics</a></li>
      <li><a href="#sec-2">Global Genetic Closeness (53 HGDP Populations)</a></li>
      <li><a href="#sec-3">2-Way Ancestry Mixture Oracle (1,378 Pairs)</a></li>
      <li><a href="#sec-4">Chromosome Painting (Chromosomes 1–22 + X)</a></li>
      <li><a href="#sec-5">Paternal Y-DNA Deep Sub-Branch Analysis</a></li>
      <li><a href="#sec-6">Non-Medical Phenotypical &amp; Sensory Traits</a></li>
      <li><a href="#sec-7">Archaic Tag Variants &amp; Evolutionary Sweeps</a></li>
      <li><a href="#sec-8">Genome-Wide Genetic Diversity (Heterozygosity)</a></li>
    </ol>
  </nav>

  <h2 id="sec-1">1. Genome Summary &amp; Quality Metrics</h2>
  <div class="kpi-grid">
    <div class="kpi"><div class="k-lbl">Detected Format</div><div class="k-val">{_esc(genome.source_format)}</div></div>
    <div class="kpi"><div class="k-lbl">Called SNPs</div><div class="k-val">{genome.called_rows:,}</div></div>
    <div class="kpi"><div class="k-lbl">HGDP Autosomal Overlap</div><div class="k-val">{anc.n_snps:,}</div></div>
    <div class="kpi"><div class="k-lbl">Genetic Sex</div><div class="k-val">{_esc(genome.genetic_sex)}</div></div>
    <div class="kpi"><div class="k-lbl">Observed Heterozygosity</div><div class="k-val">{anc.user_het_pct:.2f}%</div></div>
    <div class="kpi"><div class="k-lbl">No-Call / Failed Rows</div><div class="k-val">{genome.failed_rows:,}</div></div>
  </div>
  <p class="small">Non-PAR Chr X heterozygosity rate: {genome.x_het_rate * 100:.2f}% &bull; Called Y-chromosome SNPs: {genome.y_called_count:,} &bull; Strand-aligned HGDP markers: {anc.n_flipped:,} (A/T and C/G palindromes excluded to prevent strand ambiguity).</p>

  <h2 id="sec-2">2. Global Genetic Closeness (53 HGDP World Ethnicities)</h2>
  <p>Exact diploid allele-frequency log-likelihood computed across all <b>{anc.n_snps:,}</b> matched autosomal SNPs against the 53 global populations in the Stanford/CEPH Human Genome Diversity Project (HGDP). Click any figure to zoom.</p>
  <figure>
    <img src="data:image/png;base64,{figures['map_global_closeness']}" alt="Global genetic closeness world map">
    <figcaption>Equal Earth projection (Natural Earth 1:50m) showing relative genetic closeness (0–100) across 53 HGDP populations.</figcaption>
  </figure>
  <figure>
    <img src="data:image/png;base64,{figures['chart_53_ethnicities']}" alt="Ranked closeness chart of all 53 HGDP populations">
    <figcaption>Complete ranking of all 53 HGDP populations colored by macro-region.</figcaption>
  </figure>

  <h2 id="sec-3">3. 2-Way Ancestry Mixture Oracle (1,378 Population Pairs)</h2>
  <p>A single-population ranking can place admixed individuals near geographically intermediate groups ("midpoint effect"). To separate true single-population affinity from two-way admixture, GeneAtlas evaluates every pair of the 53 HGDP populations (1,378 pairs) across mixture proportions:</p>
  <table>
    <tr><th>Rank</th><th>2-Way Mixture Model</th><th>Mean Log-Likelihood</th><th>Gain vs. Best Single Pop</th></tr>
    {oracle_rows}
  </table>

  <h2 id="sec-4">4. Chromosome Painting (Chromosomes 1–22 + X)</h2>
  <p>A local-ancestry Hidden Markov Model (HMM) across thinned ancestry-informative markers (<b>{p['n_auto_aims']:,}</b> autosomal AIMs, <b>{p['n_x_aims']:,}</b> Chr X AIMs) separates your chromosomes into <b>{_esc(p['region_a'])}-like</b> and <b>{_esc(p['region_b'])}-like</b> ancestry tracts:</p>
  <figure>
    <img src="data:image/png;base64,{figures['chromosome_painting']}" alt="Chromosome painting karyogram">
    <figcaption>Chromosomes 1–22 + X local-ancestry karyogram ({_esc(p['region_a'])} vs. {_esc(p['region_b'])}).</figcaption>
  </figure>

  <h2 id="sec-5">5. Paternal Y-DNA Deep Sub-Branch Analysis</h2>
  {ydna_html}

  <h2 id="sec-6">6. Non-Medical Phenotypical &amp; Sensory Traits</h2>
  <p>Peer-reviewed non-medical markers for pigmentation, taste, smell, metabolism, and physical traits. Each call is labeled with its scientific confidence level.</p>
  {abo_html}
  <table>
    <tr><th>Category</th><th>Gene &amp; Marker</th><th>Genotype</th><th>Interpretation</th><th>Confidence</th></tr>
    {trait_rows}
  </table>

  <h2 id="sec-7">7. Archaic Tag Variants &amp; Evolutionary Sweeps</h2>
  <h3>Archaic (Neanderthal &amp; Denisovan) Introgression Tag SNPs</h3>
  <table>
    <tr><th>Locus</th><th>Source</th><th>SNP &amp; Genotype</th><th>Your Status</th><th>Published Context</th></tr>
    {archaic_rows}
  </table>

  <h3>Famous Human Positive-Selection Sweeps</h3>
  <table>
    <tr><th>Locus</th><th>SNP &amp; Genotype</th><th>Your Status</th><th>Evolutionary Sweep</th></tr>
    {sweep_rows}
  </table>

  <h2 id="sec-8">8. Genome-Wide Genetic Diversity (Heterozygosity)</h2>
  <p>Across the {anc.n_snps:,} autosomal HGDP SNPs, your observed heterozygosity is <b>{anc.user_het_pct:.2f}%</b> — {het_rank_note}. Combining two distinct ancestral populations typically elevates heterozygosity (admixture heterozygosity), whereas prolonged isolation or close parental relatedness lowers it.</p>
  <figure>
    <img src="data:image/png;base64,{figures['chart_heterozygosity']}" alt="Heterozygosity comparison chart">
    <figcaption>Your observed heterozygosity compared to the expected heterozygosity (2pq) of global HGDP populations.</figcaption>
  </figure>

  <div class="footer">
    <b>Scientific &amp; Legal Disclaimer:</b> GeneAtlas is an open-source, 100% local educational and population-genetics tool. It does <b>not</b> provide medical advice, clinical diagnostics, or disease-risk testing. Reference data: Stanford/CEPH HGDP via UCSC Genome Browser, ISOGG / <code>23andMe/yhaplo</code> Y-DNA phylogeny, and public-domain Natural Earth cartography.
  </div>
</div>

<div id="lb" onclick="this.classList.remove('open')"><img id="lb-img" alt="Zoomed figure"></div>
<script>
document.querySelectorAll('figure img').forEach(function(el){{
  el.title='Click to zoom';
  el.addEventListener('click',function(){{
    document.getElementById('lb-img').src=this.src;
    document.getElementById('lb').classList.add('open');
  }});
}});
document.addEventListener('keydown',function(e){{if(e.key==='Escape')document.getElementById('lb').classList.remove('open');}});
</script>
</body>
</html>
"""
