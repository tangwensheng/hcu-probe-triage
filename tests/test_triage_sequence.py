import hashlib
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_sequence as seq
import trace_events as events


class SequenceTests(unittest.TestCase):
    def test_all_short_binary_patterns(self):
        for n in range(1, 6):
            for x, y in itertools.product(itertools.product(range(2), repeat=n), repeat=2):
                self.assertEqual(seq.shifts(x, y), {i for i in range(n) if x == y[-i:] + y[:-i]})

    def test_row_boundaries(self):
        a = torch.tensor([[1,2,3],[4,5,6]])
        self.assertFalse(seq.inspect(a.roll(1), a)["per_row_multiset_equal"])
        self.assertEqual(seq.inspect(a.roll(-1, 1).T, a.T, 0)["exact_right_shift_mod_length"], 2)
        b = a.clone()
        b[0] = b[0].roll(1)
        self.assertEqual(seq.inspect(b,a)["candidate_count"],0)

    def test_periodic_and_partial(self):
        a = torch.tensor([1,2,1,2])
        self.assertEqual(seq.inspect(a.roll(1),a)["candidate_count"],2)
        self.assertEqual(seq.inspect(a,a)["status"],"equal")
        self.assertEqual(seq.inspect(a.sort().values,a)["candidate_count"],0)

    def test_masks(self):
        a = torch.tensor([-100,1,2])
        m = torch.tensor([1,1,0])
        report = seq.inspect(a.roll(1),a,masks=[m,m],ignore=-100)
        self.assertEqual((report["validity_changes"],report["changed_jointly_valid"]), (2,0))
        self.assertEqual(seq.inspect(a,a,masks=[m,1-m])["mask_changes"],3)
        with self.assertRaises(ValueError):
            seq.inspect(a,a,masks=[m,m*2])
        with self.assertRaises(ValueError):
            seq.inspect(a,a.float())

    def test_flat_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"0.jsonl"
            for step in [-1,0]:
                p.write_text(json.dumps([step,"x",[2],"torch.int64","0"*64]))
                row = events.compare(p.parent,p.parent,1,True,"entry")[0]
                self.assertEqual(row["status"],"missing_or_invalid")

    def test_real_archive(self):
        root = ROOT / "experiments/blind1217_K8x92"
        if not (root/"Ad/0.jsonl").exists():
            self.skipTest("requires local Case1")
        a,b,c = [root/name for name in ("Ad","Bd","Cd")]
        runs = events.compare(b,a,8,True,"batch.kw.input_ids")
        self.assertTrue(all(r["first"] == (0,"batch.kw.labels",0) for r in runs))
        rc = events.compare(c,a,8,True)
        residuals = [k for r in rc for k in r.get("changed_events",[])]
        self.assertEqual(len(residuals),29)
        self.assertTrue(all("dy" in k[1].split(".") for k in residuals))
        total = [0,0]
        for r in range(8):
            target,golden = [seq.load(d/f"{r}.ce.labels.pt") for d in (b,a)]
            masks = [seq.load(d/f"{r}.batch.kw.loss_mask.pt") for d in (b,a)]
            result = seq.inspect(target,golden,masks=masks)
            self.assertEqual(result["mask_changes"],0)
            delta = result["exact_right_shift_mod_length"]
            self.assertEqual(delta,1)
            logs = [dict(events.records(d/f"{r}.jsonl",True)) for d in (a,b)]
            self.assertEqual(logs[0][0,"ce.logits",0],logs[1][0,"ce.logits",0])
            for step in range(2):
                raw,other = [seq.load(d/f"raw{r}.{step}.pt") for d in (a,b)]
                self.assertEqual(raw.keys(),other.keys())
                self.assertTrue(all(torch.equal(raw[k],other[k]) for k in raw))
                x = raw["labels"]
                y = x.roll(delta,-1)
                total[step] += int((x!=y).sum())
                for log,t in zip(logs,[x,y]):
                    digest = hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
                    for key in ["ce.labels","batch.kw.labels"]:
                        self.assertEqual(log[step,key,0],[list(t.shape),str(t.dtype),digest])
        self.assertEqual(total,[1018,1023])
        z = seq.load(a/"sample.ce.logits.pt").double()[:154880]
        for d in (a,b):
            y = int(seq.load(d/"0.ce.labels.pt").flatten()[0])
            loss = float(seq.load(d/"0.ce.loss.pt").flatten()[0])
            self.assertLess(abs(float(z.logsumexp(0)-z[y])-loss),1e-6)


if __name__ == "__main__":
    unittest.main()
