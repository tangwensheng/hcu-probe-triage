import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "scripts" if (base / "SKILL.md").exists()
                       else base / "docs/skills/hcu-probe-triage/scripts"))
import native_round as nr


class NativeRoundTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = [self.root/s/'step0/rank0/dump.json' for s in ('H','N')]
        for p in (self.a,self.b):
            p.parent.mkdir(parents=True)
            nr.save(p,dict(task='statistics',level='L0',framework='pytorch',data={'layer':{}}))

    def test_paired(self):
        def fake(cmd, **kwargs):
            self.assertEqual(cmd[cmd.index('-tp')+1],str(self.a.resolve()))
            self.assertIn('from hcuprobe.cli import main; main()', cmd)
            self.table(Path(cmd[-1])/'compare_result_1.csv')
            return nr.subprocess.CompletedProcess(cmd,0)
        out=self.root/'result'
        with patch.object(nr.subprocess,'run',fake),patch.object(sys,'argv',[
                'native_round',str(self.a),str(self.b),'--out',str(out),'--wheel-entry']):
            self.assertEqual(nr.main(),0)
        r=json.loads((out/'native.json').read_text())
        self.assertEqual(r['usable_rows'],1)
        self.assertFalse(r['root_cause_confirmed'])

    def table(self,p):
        with p.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['NPU Name','Bench Name','NPU Dtype','Bench Dtype','NPU Tensor Shape',
                        'Bench Tensor Shape','NormRelativeErr','Result'])
            for name,other,val in [('a','a','0%'),('b','x','10%'),('c','c','N/A')]:
                w.writerow([name,other,'float','float','[2]','[2]',val,'pass'])

    def test_missing_and_unpaired(self):
        t=self.root/'a.csv'
        self.table(t)
        for k in ('missing','b','c'):
            self.assertEqual(nr.usable(t,k,False),0)
        with self.assertRaises(ValueError):
            nr.usable(t,'',True)

    def test_tensor(self):
        nr.save(self.a,dict(task='tensor',level='L0',framework='pytorch',
                            data={'m':{'output':[{'data_name':'a.pt'}]}}))
        with self.assertRaises(ValueError):
            nr.prepare(self.a)
        p=self.a.parent/'dump_tensor_data'
        p.mkdir()
        (p/'a.pt').write_bytes(b'example')
        self.assertEqual(nr.prepare(self.a)[1]['tensor_files'],1)

    def test_mismatch(self):
        other=self.b.parent.with_name('rank1')
        self.b.parent.rename(other)
        with patch.object(nr.subprocess,'run') as cli,patch.object(sys,'argv',[
                'native_round',str(self.a),str(other/'dump.json'),'--out',str(self.root/'out')]):
            self.assertEqual(nr.main(),2)
            cli.assert_not_called()
