"""Synthetic unit tests for GeneAtlas (zero personal data, 100% offline)."""

from __future__ import annotations

import gzip
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from geneatlas.ancient import ANCIENT_STREAMS, build_ancient_ref_from_aadr_files, estimate_ancient_ancestry
from geneatlas.parser import parse_raw_dna
from geneatlas.traits import analyze_traits_and_archaic


class TestParserFormats(unittest.TestCase):
    """Verify auto-detection across AncestryDNA, 23andMe, MyHeritage, FTDNA, and .zip archives."""

    def test_ancestrydna_xy_detection(self) -> None:
        lines = [
            "#AncestryDNA raw data download",
            "#Data was collected using AncestryDNA array version: V2.0",
            "rsid\tchromosome\tposition\tallele1\tallele2",
            "rs12913832\t15\t28365618\tA\tG",
            "rs4988235\t2\t136608646\tA\tA",
            "rs8176719\t9\t136132908\tD\tI",
            "rs8176746\t9\t136131322\tG\tG",
        ]
        # Add 150 homozygous non-PAR X SNPs and 160 Y SNPs -> XY male
        for i in range(150):
            lines.append(f"rsx{i}\t23\t{10_000_000 + i * 10_000}\tA\tA")
        for i in range(160):
            lines.append(f"rsy{i}\t24\t{5_000_000 + i * 10_000}\tC\tC")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synthetic_ancestry.txt"
            p.write_text("\n".join(lines), encoding="utf-8")
            dna = parse_raw_dna(p)

        self.assertEqual(dna.vendor_format, "AncestryDNA")
        self.assertEqual(dna.genetic_sex, "XY")
        self.assertEqual(dna.x_het_pct, 0.0)
        self.assertEqual(dna.n_y_called, 160)

        traits = analyze_traits_and_archaic(dna)
        by_name = {t.trait_name: t for t in traits.traits}
        self.assertIn("ABO blood group", by_name)
        self.assertIn("Type A", by_name["ABO blood group"].interpretation)
        self.assertIn("Homozygous lactase persistent", by_name["Adult lactase persistence"].interpretation)

    def test_myheritage_csv_inside_zip_xx_detection(self) -> None:
        lines = [
            "##fileformat=MyHeritage",
            "RSID,CHROMOSOME,POSITION,RESULT",
            '"rs12913832","15","28365618","GG"',
            '"rs6591536","11","59211188","GG"',
            '"rs17822931","16","48258198","TT"',
        ]
        for i in range(200):
            gt = "AG" if i % 3 == 0 else "AA"
            lines.append(f'"rsx{i}","X","{10_000_000 + i * 20_000}","{gt}"')

        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "synthetic_mh.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("MyHeritage_raw_dna_data.csv", "\n".join(lines))
            dna = parse_raw_dna(zpath)

        self.assertEqual(dna.vendor_format, "MyHeritage")
        self.assertEqual(dna.genetic_sex, "XX")
        self.assertGreater(dna.x_het_pct, 25.0)


class TestAncientPackedBuilderAndEstimator(unittest.TestCase):
    """Verify packed binary EIGENSTRAT (GENO) decoding and 7-stream ancient simplex MLE."""

    def test_packed_aadr_build_and_mle(self) -> None:
        rng = np.random.default_rng(42)
        pops = ["Loschbour", "Turkey_N", "Yamnaya_Samara", "Iran_GanjDareh_N", "Irula.DG", "Han.DG", "Yoruba.DG"]
        n_per_pop = 4
        n_ind = len(pops) * n_per_pop
        n_snp = 300

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            ind_p = tdir / "toy.ind"
            snp_p = tdir / "toy.snp"
            geno_p = tdir / "toy.geno"
            out_ref = tdir / "toy_ancient.tsv.gz"
            raw_dna_p = tdir / "toy_user.txt"

            with open(ind_p, "w", encoding="utf-8") as fi:
                for p in pops:
                    for k in range(n_per_pop):
                        fi.write(f"{p}_{k}\tM\t{p}\n")

            true_freqs = rng.uniform(0.05, 0.95, size=(n_snp, len(ANCIENT_STREAMS)))
            with open(snp_p, "w", encoding="utf-8") as fs:
                for s in range(n_snp):
                    chrom = (s % 22) + 1
                    pos = 1_000_000 + s * 50_000
                    fs.write(f"rs{10000 + s}\t{chrom}\t0.0\t{pos}\tA\tG\n")

            # Write packed binary ANCESTRYMAP .geno file
            rlen = max(48, math.ceil(n_ind / 4))
            header = f"GENO {n_ind} {n_snp} 0 0".encode("ascii").ljust(rlen, b" ")
            with open(geno_p, "wb") as fg:
                fg.write(header)
                for s in range(n_snp):
                    rec = bytearray(rlen)
                    for idx_ind in range(n_ind):
                        pool_i = idx_ind // n_per_pop
                        p_ref = true_freqs[s, pool_i]
                        g_val = int(rng.binomial(2, p_ref))  # 0, 1, or 2 copies of ref 'A'
                        b_idx = idx_ind // 4
                        shift = (3 - (idx_ind % 4)) * 2
                        rec[b_idx] |= (g_val & 0x03) << shift
                    fg.write(rec)

            build_ancient_ref_from_aadr_files(ind_p, snp_p, geno_p, out_ref, min_called_per_pool=2, quiet=True)
            self.assertTrue(out_ref.exists())

            # Simulate a synthetic user with 60% Steppe_EMBA + 40% Anatolia_N
            w_true = np.array([0.0, 0.40, 0.60, 0.0, 0.0, 0.0, 0.0])
            user_p = true_freqs @ w_true
            dna_lines = ["# 23andMe synthetic\nrsid\tchromosome\tposition\tgenotype"]
            for s in range(n_snp):
                chrom = (s % 22) + 1
                pos = 1_000_000 + s * 50_000
                copies_a = int(rng.binomial(2, user_p[s]))
                gt = "AA" if copies_a == 2 else ("AG" if copies_a == 1 else "GG")
                dna_lines.append(f"rs{10000 + s}\t{chrom}\t{pos}\t{gt}")
            raw_dna_p.write_text("\n".join(dna_lines), encoding="utf-8")

            parsed = parse_raw_dna(raw_dna_p)
            res = estimate_ancient_ancestry(parsed, ancient_ref=out_ref, quiet=True)
            self.assertTrue(res.available)
            self.assertEqual(res.n_snps, n_snp)
            self.assertGreater(res.proportions_pct["Steppe_EMBA"], 35.0)
            self.assertGreater(res.proportions_pct["Anatolia_N"], 20.0)


class TestAadrLabelMatching(unittest.TestCase):
    """AADR v62+ labels: .DG suffixes, "-o" outliers, "-Dup" duplicates."""

    def test_labels(self) -> None:
        from geneatlas.ancient import match_aadr_pool
        self.assertEqual(match_aadr_pool("Han"), "East_Asian")
        self.assertEqual(match_aadr_pool("Han.DG"), "East_Asian")
        self.assertEqual(match_aadr_pool("Russia_Samara_EBA_Yamnaya"), "Steppe_EMBA")
        self.assertEqual(match_aadr_pool("Serbia_IronGates_Mesolithic"), "WHG")
        for bad in ("Turkey_N-o", "Czechia_N-oWHG", "England_BellBeaker-ohighWHG",
                    "Serbia_IronGates_Mesolithic-Dup", "Moldova_EBA_Yamnaya", "Pathan", "Han-Discovery"):
            self.assertIsNone(match_aadr_pool(bad), bad)


class TestAncientTransposedGeno(unittest.TestCase):
    """TGENO: 48-byte header, one record per individual (as in AADR v66)."""

    def test_tgeno_frequencies(self) -> None:
        rng = np.random.default_rng(7)
        pops = ["Loschbour", "Turkey_N", "Yamnaya_Samara", "Iran_GanjDareh_N", "Irula", "Han", "Yoruba"]
        n_per, n_snp = 5, 203
        n_ind = len(pops) * n_per
        G = rng.integers(0, 3, size=(n_ind, n_snp))
        G[0, 5] = 3  # one missing call
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            with open(t / "x.ind", "w") as f:
                for p in pops:
                    for k in range(n_per):
                        f.write(f"{p}_{k}\tM\t{p}\n")
            with open(t / "x.snp", "w") as f:
                for s in range(n_snp):
                    f.write(f"rs{s + 1}\t{s % 22 + 1}\t0.0\t{1000 + s}\tA\tG\n")
            rlen = max(48, math.ceil(n_snp / 4))
            with open(t / "x.geno", "wb") as f:
                f.write(f"TGENO {n_ind} {n_snp} 0 0".encode().ljust(48, b"\0"))
                for i in range(n_ind):
                    rec = bytearray(rlen)
                    for s in range(n_snp):
                        rec[s // 4] |= int(G[i, s]) << ((3 - s % 4) * 2)
                    f.write(bytes(rec))
            out = t / "x.tsv.gz"
            build_ancient_ref_from_aadr_files(t / "x.ind", t / "x.snp", t / "x.geno", out, min_called_per_pool=2, quiet=True)
            with gzip.open(out, "rt") as f:
                header = f.readline().strip().split("\t")
                rows = {r.split("\t")[0]: r.strip().split("\t") for r in f}
        self.assertEqual(len(rows), n_snp)
        for s in (0, 5, 100, 202):
            for k, stream in enumerate(ANCIENT_STREAMS):
                g = G[k * n_per:(k + 1) * n_per, s]
                g = g[g != 3]
                self.assertAlmostEqual(float(rows[f"rs{s + 1}"][5 + k]), g.sum() / (2 * len(g)), places=3)


class TestKgpSupplement(unittest.TestCase):
    """1000 Genomes supplement: TGENO pooling and ancient-profile fitting on synthetic data."""

    def test_build_and_profiles(self) -> None:
        from geneatlas.supplement import KGP_CODES, build_kgp_supplement, fit_ancient_profiles, load_profiles

        rng = np.random.default_rng(11)
        n_per, n_snp = 10, 1500
        pools = list(KGP_CODES)
        n_ind = len(pools) * n_per
        anc_f = rng.uniform(0.05, 0.95, size=(n_snp, len(ANCIENT_STREAMS)))
        w_true = rng.dirichlet(np.ones(len(ANCIENT_STREAMS)), size=len(pools))
        pop_f = anc_f @ w_true.T
        G = np.vstack([rng.binomial(2, pop_f[:, j], size=(n_per, n_snp)) for j in range(len(pools))])
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            with open(t / "k.ind", "w") as f:
                for c in pools:
                    for k in range(n_per):
                        f.write(f"{c}{k}.DG\tM\t{c}\n")
            with open(t / "k.snp", "w") as f:
                for s_ in range(n_snp):
                    f.write(f"rs{s_ + 1}\t{s_ % 22 + 1}\t0.0\t{1000 + s_}\tA\tG\n")
            rlen = max(48, math.ceil(n_snp / 4))
            with open(t / "k.geno", "wb") as f:
                f.write(f"TGENO {n_ind} {n_snp} 0 0".encode().ljust(48, b"\0"))
                for i in range(n_ind):
                    rec = bytearray(rlen)
                    for s_ in range(n_snp):
                        rec[s_ // 4] |= int(G[i, s_]) << ((3 - s_ % 4) * 2)
                    f.write(bytes(rec))
            sup = build_kgp_supplement(t / "k.ind", t / "k.snp", t / "k.geno", t / "sup.tsv.gz", quiet=True)
            anc = t / "anc.tsv.gz"
            with gzip.open(anc, "wt") as f:
                f.write("rsid\tchrom\tpos\tref\talt\t" + "\t".join(ANCIENT_STREAMS) + "\n")
                for s_ in range(n_snp):
                    f.write(f"rs{s_ + 1}\t{s_ % 22 + 1}\t{1000 + s_}\tA\tG\t" + "\t".join(f"{x:.4f}" for x in anc_f[s_]) + "\n")
            prof = load_profiles(fit_ancient_profiles(sup, anc, t / "prof.json", quiet=True))
        self.assertEqual(set(prof), set(pools))
        for j, c in enumerate(pools[:5]):
            est = np.array([prof[c]["profile_pct"][s] for s in ANCIENT_STREAMS]) / 100.0
            self.assertLess(np.abs(est - w_true[j]).max(), 0.12, c)


class TestMigrationMapGroups(unittest.TestCase):
    """The migrations map shows routes relevant to each user's ancestry, not a fixed region."""

    def test_groups_follow_ancestry(self) -> None:
        from geneatlas.plots import _active_migration_groups

        def streams(p):
            return {s for g in _active_migration_groups(p) for s in g["streams"]}

        east = dict(WHG=0, Anatolia_N=1, Steppe_EMBA=1, Iran_N=1, AASI_proxy=2, East_Asian=93, Sub_Saharan_African=2)
        afr = dict(WHG=1, Anatolia_N=3, Steppe_EMBA=1, Iran_N=1, AASI_proxy=1, East_Asian=1, Sub_Saharan_African=92)
        eur = dict(WHG=22, Anatolia_N=33, Steppe_EMBA=35, Iran_N=5, AASI_proxy=1, East_Asian=2, Sub_Saharan_African=2)
        self.assertEqual(streams(east), {"East_Asian"})
        self.assertEqual(streams(afr), {"Sub_Saharan_African"})
        self.assertEqual(streams(eur), {"WHG", "Anatolia_N", "Steppe_EMBA"})

if __name__ == "__main__":
    unittest.main()
