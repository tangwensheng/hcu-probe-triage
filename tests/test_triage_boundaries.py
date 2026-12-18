import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import trace_events


class Boundaries(unittest.TestCase):
    def pair(self, a, b, ranks=1):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / s for s in ('left', 'right')]
            for folder, data in zip(dirs, (a, b)):
                folder.mkdir()
                (folder / 'r0.jsonl').write_text('\n'.join(map(json.dumps, data)))
            return trace_events.compare(*dirs, ranks)

    def test_call(self):
        a = [[0, 'x', 'a'], [0, 'x', 'b']]
        b = [[0, 'x', 'a'], [0, 'x', 'c']]
        self.assertEqual(self.pair(a,b)[0]['first'], (0,'x',1))
        self.assertEqual(self.pair(a,a)[0]['status'], 'observed_equal')
        self.assertEqual(self.pair(a,b,2)[1]['status'], 'missing_or_invalid')

    def test_unaligned(self):
        a = [[0, 'x', 'a'], [0, 'y', 'b']]
        for b in (a[::-1], a[:1]):
            self.assertEqual(self.pair(a,b)[0]['status'], 'unaligned')
        self.assertEqual(self.pair([],[])[0]['status'], 'missing_or_invalid')


class Permutations(unittest.TestCase):
    def setUp(self):
        try:
            import torch
            from check_tensor import axis_matches
        except ImportError:
            self.skipTest('requires torch')
        self.axes = axis_matches
        self.x = torch.arange(48).reshape(6,1,8).to(torch.bfloat16)

    def test_roll(self):
        for axis in (0,2):
            result = self.axes(self.x.roll(-1,axis), self.x)
            match, = [r for r in result if r['status']=='exact_permutation']
            self.assertEqual(match['axis'],axis)
            self.assertEqual(match['roll_shift_mod_size'],self.x.size(axis)-1)

    def test_noncyclic(self):
        order=[0,2,1,3,4,5]
        match = self.axes(self.x[order],self.x)[0]
        self.assertEqual(match['target_to_golden'],order)
        self.assertNotIn('roll_shift_mod_size',match)

    def test_corrupt_holdout(self):
        y = self.x.roll(1,-1)
        y[-1,0,-1] += 1
        self.assertEqual(self.axes(y,self.x)[-1]['status'],'full_check_failed')

    def test_repeat(self):
        self.x[:,:,0] = self.x[:,:,1]
        self.assertEqual(self.axes(self.x.roll(1,-1),self.x)[-1]['status'],'ambiguous_fit')

    def test_not_bijective(self):
        self.assertEqual(self.axes(self.x[[0,0,2,3,4,5]],self.x)[0]['status'],'not_bijective')


if __name__ == '__main__':
    unittest.main()
