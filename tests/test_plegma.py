"""Tests for the optional plegma aligner backend (`--aligner plegma`)."""
import contextlib
import gzip
import io
import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest

from pgrealign import cli, memory, pipeline, realign, star


def pkg(pid, alleles, fragments=(), ref=None):
    return {'id': pid, 'status': 'ok', 'ref': ref,
            'alleles': [{'id': a, 'weight': w, 'seq': s} for a, s, w in alleles],
            'fragments': [{'id': f, 'side': side, 'seq': s} for f, s, side in fragments]}


class TestPlegmaUnit(unittest.TestCase):
    """Tests that require neither plegma nor vg/abPOA."""

    def test_flags(self):
        p = star.Plegma()
        self.assertEqual(
            p.flags(),
            ['ref', '-r', '1', '--preset', 'pgrealign', '--no-fallback', *star.SCORES.flags()],
        )
        p2 = star.Plegma(scores=star.Scores(match=2, mismatch=4, gap_open=(4, 24), gap_ext=(2, 1)),
                         max_cells=100_000, threads=4)
        self.assertEqual(
            p2.flags(),
            ['ref', '-r', '1', '--preset', 'pgrealign', '--no-fallback',
             '-M', '2', '-X', '4', '-O', '4,24', '-E', '2,1', '--max-cells', '100000', '-t', '4'],
        )

    def test_invalid_aligner_rejected(self):
        p = pkg('R', [('a1', 'ACGT', 1), ('a2', 'ACGA', 1)], ref='a1')
        with self.assertRaises(ValueError):
            realign.realign_package(p, aligner='unknown')
        with self.assertRaises(ValueError):
            realign.refusal(p, aligner='unknown')
        with self.assertRaises(ValueError):
            realign.peak_bytes(p, aligner='unknown')

    def test_plegma_bytes_capped_by_max_cells(self):
        c = memory.PLEGMA_CELL_BYTES
        self.assertEqual(memory.plegma_bytes(100, 200, max_cells=None), c * 20_000)
        self.assertEqual(memory.plegma_bytes(100, 200, max_cells=5_000), c * 5_000)
        self.assertEqual(memory.plegma_bytes(10, 20, max_cells=5_000), c * 200)
        self.assertLess(memory.plegma_bytes(10_000, 10_000, 100_000_000),
                        memory.pair_bytes(10_000, 10_000, 100_000_000))

    def test_drop_gap_columns_fast_matches_naive(self):
        def naive(rows):
            names = list(rows)
            if not names:
                return rows
            L = len(rows[names[0]])
            keep = [i for i in range(L) if any(rows[n][i] != '-' for n in names)]
            return {n: ''.join(rows[n][i] for i in keep) for n in names}

        self.assertEqual(star.drop_gap_columns({}), {})
        self.assertEqual(star.drop_gap_columns({'a': '', 'b': ''}), {'a': '', 'b': ''})
        for rows in (
            {'a': 'ACGT', 'b': 'AC-T'},
            {'a': '-A--C-G-', 'b': '-A--T---'},
            {'a': '----', 'b': '----'},
            {'a': 'A' * 65535 + '-' + 'C' * 100, 'b': '-' * 65536 + 'T' * 100},
            {'a': 'A' * 65535 + '-' + 'C' * 70000, 'b': 'G' * 65535 + '-' + 'T' * 70000},
        ):
            self.assertEqual(star.drop_gap_columns(rows), naive(rows))

    def test_place_fragment_fast_matches_naive(self):
        def naive(frag, side, alleles, rows):
            for aid, seq in alleles:
                if side == 'left':
                    pos = 0 if seq.startswith(frag) else -1
                elif side == 'right':
                    pos = len(seq) - len(frag) if seq.endswith(frag) else -1
                else:
                    pos = seq.find(frag)
                if pos < 0:
                    continue
                out, k = [], 0
                for ch in rows[aid]:
                    if ch == '-':
                        out.append('-')
                    else:
                        out.append(ch if pos <= k < pos + len(frag) else '-')
                        k += 1
                return ''.join(out)
            return None

        alleles = [('a1', 'ACGTACGT'), ('a2', 'TTTTGGGG')]
        rows = {'a1': '--AC-GT--ACGT-', 'a2': 'TTTT--GG--GG--'}
        for frag, side in (
            ('ACG', 'left'),
            ('CGT', 'right'),
            ('GTAC', 'internal'),
            ('TGG', 'internal'),
            ('', 'left'),
            ('ZZZZ', 'internal'),
            ('ACG', 'right'),
        ):
            self.assertEqual(star.place_fragment(frag, side, alleles, rows), naive(frag, side, alleles, rows))

    def test_realign_run_plegma_lpt_preserves_output_order(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        pk = os.path.join(d, 'packages.jsonl.gz')
        mock_exe = os.path.join(d, 'mock_plegma')
        with open(mock_exe, 'w') as f:
            f.write(
                '#!/usr/bin/env python3\n'
                'import sys\n'
                'if "--version" in sys.argv:\n'
                '    print("plegma 0.0.0-mock")\n'
                '    sys.exit(0)\n'
                'with open(sys.argv[-1]) as fh:\n'
                '    for l in fh:\n'
                '        print(l.rstrip("\n"))\n'
            )
        os.chmod(mock_exe, 0o755)
        pkgs = [
            pkg('small', [('a1', 'ACGT' * 5, 1), ('a2', 'ACGA' * 5, 1)], ref='a1'),
            pkg('big', [('a1', 'ACGT' * 80, 1), ('a2', 'ACGA' * 80, 1)], ref='a1'),
            pkg('med', [('a1', 'ACGT' * 30, 1), ('a2', 'ACGA' * 30, 1)], ref='a1'),
        ]
        with gzip.open(pk, 'wt') as f:
            for p in pkgs:
                f.write(json.dumps(p) + '\n')
        out = os.path.join(d, 'msas.jsonl.gz')
        realign.run(pk, out, aligner='plegma', plegma=mock_exe, jobs=2, min_share=0.0)
        got = [json.loads(l)['id'] for l in gzip.open(out, 'rt')]
        self.assertEqual(got, ['small', 'big', 'med'])

    def test_realign_package_failure_and_homology(self):
        rng = random.Random(9)
        rand = lambda n: ''.join(rng.choice('ACGT') for _ in range(n))
        centre = rand(300)
        unrelated = pkg('U', [('a1', centre, 3), ('a2', centre[:150] + 'T' + centre[150:], 1),
                              ('a3', rand(300), 1)])
        r = realign.realign_package(unrelated, aligner='plegma', plegma='false')
        self.assertEqual(r['status'], 'not_homologous', r)
        r2 = realign.realign_package(unrelated, aligner='plegma', plegma='false', min_share=0)
        self.assertEqual(r2['status'], 'aligner_failed', r2)

    def test_plan_and_cli_options(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        pk = os.path.join(d, 'packages.jsonl.gz')
        with gzip.open(pk, 'wt') as f:
            f.write(json.dumps(pkg('R', [('a1', 'ACGT' * 30, 1), ('a2', 'ACGT' * 29, 1)], ref='a1')) + '\n')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(['realign', '--plan', '--packages', pk, '--aligner', 'plegma', '--aligner-threads', '2'])
        self.assertEqual(json.loads(buf.getvalue())['admitted'], 1)

        # Mock executable records manifest with tool='plegma' and aligner='plegma'
        mock_exe = os.path.join(d, 'mock_plegma')
        with open(mock_exe, 'w') as f:
            f.write(
                '#!/usr/bin/env python3\n'
                'import sys\n'
                'if "--version" in sys.argv:\n'
                '    print("plegma 0.0.0-mock")\n'
                '    sys.exit(0)\n'
                'with open(sys.argv[-1]) as fh:\n'
                '    lines = [l.rstrip("\\n") for l in fh]\n'
                'for l in lines:\n'
                '    print(l)\n'
            )
        os.chmod(mock_exe, 0o755)
        out = os.path.join(d, 'msas.jsonl.gz')
        with contextlib.redirect_stdout(io.StringIO()):
            cli.main(['realign', '--packages', pk, '-o', out, '--aligner', 'plegma',
                      '--plegma', mock_exe, '--aligner-threads', '2'])
        with open(out + '.manifest.json') as f:
            man = json.load(f)
        self.assertEqual(man['params']['aligner'], 'plegma')
        self.assertEqual(man['params']['aligner_threads'], 2)
        self.assertIn('plegma', man['tools'])
        self.assertEqual(man['tools']['plegma']['version'], 'plegma 0.0.0-mock')

    def test_load_libplegma_disabled_when_false(self):
        self.assertIsNone(star._load_libplegma('plegma', lib=False))


@unittest.skipUnless(shutil.which('plegma'), 'plegma not on PATH')
class TestPlegmaIntegration(unittest.TestCase):
    """End-to-end tests with real plegma binary (and sibling libplegma.so when present)."""

    def test_cli_and_ctypes_match(self):
        seqs = ['GATTACAACGTACGTACGTCCGG', 'GATTACAACGTACGTTCGTCCGG', 'GATTACAACGTACGTCCGG']
        with star.Plegma(lib=False) as cli_al:
            cli_rows = cli_al.star(seqs)
        with star.Plegma() as auto_al:
            self.assertIsNotNone(auto_al._cdll)
            auto_rows = auto_al.star(seqs)
        self.assertEqual(cli_rows, auto_rows)
        self.assertEqual(len({len(r) for r in cli_rows}), 1)
        for s, r in zip(seqs, cli_rows):
            self.assertEqual(r.replace('-', ''), s)

    def test_star_msa_features(self):
        alleles = [
            ('a1', 'ACGTTGCAAGT' * 3, 2),
            ('a2', 'ACGTTGCAAGT' * 2 + 'ACGTTACAAGT' + 'ACGTTGCAAGT', 1),
            ('a3', 'acgttgcaagt' * 2 + 'R' + 'acgttgcaagt', 1),
            ('a4', '', 1),
        ]
        fragments = [
            ('f1', 'ACGTTGCAAG', 'left'),
            ('f2', 'TTTTACGTTGCAAGT', 'internal'),
        ]
        with star.Plegma() as align:
            msa = star.star_msa(alleles, fragments, align=align, centre='a1', max_cells=100_000, min_share=0.0)
        self.assertEqual(msa.centre, 'a1')
        self.assertEqual(msa.fragments_exact, 1)
        self.assertEqual(msa.fragments_aligned, 1)
        self.assertEqual(msa.rows['a4'].replace('-', ''), '')
        self.assertEqual(msa.rows['a3'].replace('-', ''), alleles[2][1].upper())
        self.assertEqual(msa.rows['f2'].replace('-', ''), 'TTTTACGTTGCAAGT')

        # Empty centre edge case
        with star.Plegma() as align:
            msa_empty = star.star_msa([('e', '', 1), ('x', 'ACGT', 1)], align=align, centre='e', min_share=0.0)
        self.assertEqual(msa_empty.rows['e'], '----')
        self.assertEqual(msa_empty.rows['x'], 'ACGT')

    def test_realign_run_resume_and_qc(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        pk = os.path.join(d, 'packages.jsonl.gz')
        pkgs = [pkg('R%d' % i, [('a1', 'ACGTACGT' * (i + 2), 1), ('a2', 'ACGTTCGT' * (i + 2), 1)], ref='a1')
                for i in range(4)]
        with gzip.open(pk, 'wt') as f:
            for p in pkgs:
                f.write(json.dumps(p) + '\n')
        out = os.path.join(d, 'msas.jsonl.gz')
        s = realign.run(pk, out, jobs=2, aligner='plegma', aligner_threads=2)
        self.assertEqual(s['realigned'], {'ok': 4})
        first = [json.loads(l) for l in gzip.open(out, 'rt')]
        with open(out + '.partial', 'wb') as f:
            for r in first[:2]:
                f.write(gzip.compress((json.dumps(r) + '\n').encode()))
        os.remove(out)
        s2 = realign.run(pk, out, jobs=1, aligner='plegma')
        self.assertEqual((s2['resumed'], s2['realigned']), (2, {'ok': 4}))

    @unittest.skipUnless(shutil.which('vg'), 'vg needed')
    def test_pipeline_run_contig_with_plegma(self):
        from tests.test_run import FLANK_L, UNIT, genome_gfa
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        gfa, gbz = os.path.join(d, 'genome.gfa'), os.path.join(d, 'genome.gbz')
        genome_gfa(gfa)
        subprocess.run(['vg', 'gbwt', '-G', gfa, '--gbz-format', '-g', gbz], check=True, capture_output=True)
        targets = os.path.join(d, 'targets.bed')
        with open(targets, 'w') as f:
            f.write('chrT1\t%d\t%d\tTR1\n' % (len(FLANK_L), len(FLANK_L) + 3 * len(UNIT)))
        out_dir = os.path.join(d, 'out')
        s = pipeline.run_contig(gbz, 'chrT1', targets, out_dir, jobs=1, threads=2, aligner='plegma',
                                aligner_threads=2, log=lambda m: None)
        self.assertTrue(s['verify']['ok'])
        self.assertTrue(s['verify']['metadata_identical'])
        with open(os.path.join(out_dir, 'chrT1', 'msas.jsonl.gz.manifest.json')) as f:
            man = json.load(f)
        self.assertEqual(man['params']['aligner'], 'plegma')
        self.assertIn('plegma', man['tools'])
