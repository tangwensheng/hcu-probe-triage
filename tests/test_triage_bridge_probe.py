import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bridge_probe as bp

BASE = b"""def run_config(mode, config, step_func):
    train_func = _load_train_function(mode)
    train_func(config=config, forward_step_func=step_func)
"""


class Probe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.copy = [Path(tmp.name)/x for x in ('src','copy')]
        for d in [self.root,self.copy]:
            (d/bp.RUNNER).parent.mkdir(parents=True)
            (d/bp.RUNNER).write_bytes(BASE)
            api = d/"src/megatron/bridge/training"
            api.mkdir(parents=True)
            (api/"pretrain.py").write_text("def pretrain(config, callbacks=None): pass")
            hooks = ["on_train_start","on_train_step_start","on_train_step_end","on_train_end"]
            (api/"callbacks.py").write_text("class Callback:\n"+"".join(
                f"    def {name}(self, context): pass\n" for name in hooks))

    def test_incompatible(self):
        (self.copy/"src/megatron/bridge/training/pretrain.py").write_text("def pretrain(config): pass")
        self.assertEqual(bp.plan(self.root,self.copy)["action"], "review_callback_api")
        self.assertEqual((self.copy/bp.RUNNER).read_bytes(), BASE)

    def test_cycle(self):
        self.assertEqual(bp.plan(self.root)['action'],'insert_candidate')
        self.assertEqual(bp.plan(self.root,self.copy)['action'],'inserted')
        self.assertEqual(bp.plan(self.root,self.copy)['action'],'reuse_candidate')
        self.assertEqual((self.root/bp.RUNNER).read_bytes(),BASE)
        bp.plan(self.root,self.copy,True)
        self.assertEqual((self.copy/bp.RUNNER).read_bytes(),BASE)

    def test_guards(self):
        with self.assertRaises(ValueError):
            bp.plan(self.root,self.root)
        bp.plan(self.root,self.copy)
        with (self.copy/bp.RUNNER).open('ab') as f:
            f.write(b'# custom change')
        with self.assertRaises(ValueError):
            bp.plan(self.root,self.copy,True)
        for code in (BASE+b'import hcuprobe', BASE.replace(b'step_func)',b'step_func,callbacks=cb)'),
                     BASE.replace(b'mode)',b'other_mode)')):
            self.assertTrue(bp.inspect(code)[0]['action'].startswith('review'))

    def test_real_runner_copy(self):
        original = Path(__file__).resolve().parents[1]/"Megatron-Bridge"
        if not (original/bp.RUNNER).exists():
            self.skipTest("no local upstream")
        raw = (original/bp.RUNNER).read_bytes()
        (self.copy/bp.RUNNER).write_bytes(raw)
        for file in ("pretrain.py", "callbacks.py"):
            relative=Path("src/megatron/bridge/training")/file
            (self.copy/relative).write_bytes((original/relative).read_bytes())
        self.assertEqual(bp.plan(original,self.copy)["action"], "inserted")
        self.assertEqual(bp.plan(original,self.copy)["action"], "reuse_candidate")
        bp.plan(original,self.copy,True)
        self.assertEqual((self.copy/bp.RUNNER).read_bytes(), raw)

    def test_monitor(self):
        seen=[]
        class Monitor:
            def __init__(self, path, fr):seen.append(fr)
            def start(self, model, optimizer, grad_acc_steps):seen.append(grad_acc_steps)
            def step(self):seen.append("step")
            def stop(self):seen.append("stop")
        class C:
            model="model"
            optimizer="opt"
        def train(config,forward_step_func,callbacks):
            cb,=callbacks
            cb.on_train_start(C())
            cb.on_train_step_start(C())
            cb.on_train_step_end(C())
            cb.on_train_end(C())
        scope={"_load_train_function":lambda m:train,"__name__":"test"}
        exec(bp.inspect(BASE)[1],scope)
        mods={k:ModuleType(k) for k in ("hcuprobe.core.monitor_v2",
            "megatron.core.num_microbatches_calculator","megatron.bridge.training.callbacks")}
        mods["hcuprobe.core.monitor_v2"].TrainerMonitorV2=Monitor
        mods["megatron.core.num_microbatches_calculator"].get_num_microbatches=lambda:4
        mods["megatron.bridge.training.callbacks"].Callback=object
        cfg=self.copy/"monitor.json"
        with patch.dict(sys.modules,mods), patch.dict(os.environ,{"HCU_BRIDGE_MONITOR_CONFIG":str(cfg)},clear=True):
            cfg.write_text("{}")
            with self.assertRaises(ValueError):
                scope["run_config"]("pretrain",None,None)
            cfg.write_text(bp.json.dumps(dict(output_dir=str(self.copy),patch_optimizer_step=False)))
            scope["run_config"]("pretrain",None,None)
        self.assertEqual(seen,["pytorch",4,"step","stop"])

    def test_lifecycle(self):
        seen=[]
        class Debug:
            def __init__(self, config_path):seen.append(config_path)
            def start(self,model):seen.append(model)
            def stop(self):seen.append('stop')
            def step(self):seen.append('step')
        class C: model='model'
        def train(config,forward_step_func,callbacks=None):
            if not callbacks:
                seen.append('plain')
                return
            cb,=callbacks
            cb.on_train_start(C())
            cb.on_train_step_start(C())
            if config:raise RuntimeError('interrupted')
            cb.on_train_step_end(C())
            cb.on_train_end(C())
        scope={'_load_train_function':lambda m:train,'__name__':'trial'}
        exec(bp.inspect(BASE)[1],scope)
        with patch.dict(os.environ,{},clear=True):
            scope['run_config']('pretrain',False,None)
            os.environ['HCU_BRIDGE_DUMP_CONFIG']='cfg'
            scope['run_config']('finetune',False,None)
            mods={name:ModuleType(name) for name in ('hcuprobe','hcuprobe.pytorch','megatron.bridge.training.callbacks')}
            mods['hcuprobe.pytorch'].PrecisionDebugger=Debug
            mods['megatron.bridge.training.callbacks'].Callback=object
            with patch.dict(sys.modules,mods):
                scope['run_config']('pretrain',False,None)
                with self.assertRaises(RuntimeError):
                    scope['run_config']('pretrain',True,None)
        self.assertEqual(seen,['plain','plain','cfg','model','stop','step','cfg','model','stop'])


if __name__=='__main__':
    unittest.main()
