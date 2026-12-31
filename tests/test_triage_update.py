"""Offline checks for update boundaries, invalid logs and exact operator controls."""
import csv
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import compare_view
import plan_capture
import regression
import screen_compare


class UpdateBoundary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_missing_loss_is_not_nan_and_zero_counters_are_not_success(self):
        log = ''.join(
            f'iteration {i}/3 | consumed samples: {i} | global batch size: 1 | '
            'learning rate: 0.1 | lm loss: 2 | grad norm: 3 | '
            'number of skipped iterations: 0 | number of nan iterations: 0 |\n'
            for i in range(1, 4)
        )
        a, b = self.root / 'nv', self.root / 'hcu'
        a.write_text(log)
        lines = log.splitlines(True)
        lines[1] = lines[1].replace('norm: 3', 'norm: nan')
        lines[2] = lines[2].replace('lm loss: 2 | ', '')
        b.write_text(''.join(lines))
        with self.assertRaises(ValueError):
            regression.read(b)
        out = self.root / 'out'
        with patch.object(sys, 'argv', ['regression', str(a), str(b), '--out', str(out)]), redirect_stderr(StringIO()):
            self.assertEqual(regression.main(), 1)
        record = json.loads((out / 'metric_issues.json').read_text())['A']
        self.assertEqual(record['last_clean_step_before_issue'], 1)
        self.assertEqual(record['first_issue_step'], 2)
        self.assertEqual(record['issues'][0]['problems'], {'grad norm': 'nonfinite'})
        self.assertEqual(record['issues'][1]['problems'], {'lm loss': 'missing'})
        self.assertIsNone(record['issues'][1]['values']['lm loss'])
        self.assertFalse((out / 'report.json').exists())

    def table(self, norm='inf', ref='1', other='[2]'):
        path = self.root / 'stats.csv'
        name = 'Module.layers.0.proj.Linear.forward.0.'
        with path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['NPU Name', 'Bench Name', 'NPU Tensor Shape', 'Bench Tensor Shape',
                             'NPU Dtype', 'Bench Dtype', 'NPU l2norm', 'Bench l2norm',
                             'NPU min', 'Bench min', 'NormRelativeErr', 'Result'])
            for port, a, b in [('input.0', '1', '1'), ('output.0', '9', '1'),
                               ('parameters.weight', norm, ref)]:
                param = port.startswith('parameters')
                writer.writerow([name + port, name + port, '[2]', other if param else '[2]',
                                 'float32', 'float32', a, b, '-1', '-1', 'inf' if param else '0', 'pass'])
        return path

    def test_weight_pass_with_infinite_norm_precedes_downstream_plan(self):
        path = self.table()
        result = screen_compare.screen(path, '', None, 1)
        self.assertEqual(result['probe_results']['pass'], 3)
        self.assertEqual(result['nonfinite_examples'][0]['fields'], {'NPU l2norm': 'inf'})
        report = compare_view.analyze(path)
        self.assertEqual(report['modules'][0]['action'], '核对参数写入')
        self.assertEqual(report['modules'][0]['gain'], 800)
        compare_view.write_csv(self.root / 'view.csv', report)
        with (self.root / 'view.csv').open(encoding='utf-8-sig') as stream:
            self.assertEqual([(r['方向'], r['端口']) for r in csv.DictReader(stream)],
                             [('input', '0'), ('parameters', 'weight'), ('output', '0')])
        with patch.object(sys, 'argv', ['plan', str(path)]), redirect_stdout(StringIO()) as out:
            self.assertEqual(plan_capture.main(), 2)
        plan = json.loads(out.getvalue())
        self.assertEqual(plan['status'], 'inspect_nonfinite_first')
        self.assertNotIn('selected', plan)
        self.assertEqual(plan['source']['parameter_alerts'][0]['record'], 4)

    def test_ratio_alone_and_unpaired_weight_are_not_raw_overflow(self):
        for kwargs in [dict(norm='1', ref='0'), dict(other='[5]')]:
            path = self.table(**kwargs)
            self.assertEqual(screen_compare.screen(path, '', None, 2)['nonfinite_summary_rows'], 0)
            self.assertNotEqual(compare_view.analyze(path)['modules'][0]['action'], '核对参数写入')
            self.assertFalse(plan_capture.read_table(path, 0)[1]['parameter_alerts'])

    def test_identity_and_distinct_addresses(self):
        import repro_baddbmm
        result = repro_baddbmm.run('cpu', size=8)
        self.assertTrue(result['passed'])
        cases = {row['case']: row for row in result['results']}
        self.assertTrue(cases['view']['same_pointer'])
        self.assertFalse(cases['view']['same_object'])
        self.assertTrue(cases['offset']['same_storage'])
        self.assertFalse(cases['offset']['same_pointer'])
        self.assertFalse(cases['clone_right']['same_storage'])

    def test_controlled_bad_write_is_detected_without_a_gpu(self):
        import torch
        import repro_baddbmm
        original = torch.baddbmm

        def faulty(addend, left, right, **kw):
            out = original(addend, left, right, **kw)
            if left.data_ptr() == right.data_ptr():
                out[0, 0, 0] = float('nan')
            return out

        with patch.object(torch, 'baddbmm', faulty):
            result = repro_baddbmm.run('cpu', size=8)
        self.assertFalse(result['passed'])
        json.dumps(result, allow_nan=False)
        self.assertEqual({r['case'] for r in result['results'] if r['different']},
                         {'shared', 'view', 'restored'})


if __name__ == '__main__':
    unittest.main()
