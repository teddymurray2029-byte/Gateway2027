import tempfile, unittest, sys, subprocess
from pathlib import Path
from unittest.mock import patch
import run, tasks
from models import Tiny

class Tests(unittest.TestCase):
    def test_disjoint(self):
        tasks.validate()
    def test_gate(self):
        fails=[False]*48
        good=[True]*48
        guards=[True]*8
        self.assertEqual(run.gate(fails,good,guards,guards)['result'],'ACCEPT')
        self.assertEqual(run.gate(good,good,guards,guards)['result'],'REJECT')
        self.assertEqual(run.gate(fails,good,guards,[False]*8)['result'],'REJECT')
        self.assertEqual(run.gate([True]*12+[False]*36,[False]*12+[True]*36,guards,guards)['result'],'REJECT')
    def test_reload(self):
        with tempfile.TemporaryDirectory() as d:
            m=Tiny(None)
            m.fit(tasks.train(1),Path(d))
            n=Tiny(Path(d))
            self.assertTrue(n.a)
            self.assertEqual([n.predict(q) for q,_ in tasks.exam(0)],[m.predict(q) for q,_ in tasks.exam(0)])
    def test_promote_then_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'fixture'
            # Exercise state transitions with a forced pass, independently of the real gate.
            with patch.object(run,'gate',return_value={'result':'ACCEPT'}):
                run.cycle(root,None,None)
            db=run.connect(root)
            self.assertEqual(run.active(db),1)
            run.checkpoint(root,db,1)
            subprocess.run([sys.executable,run.__file__,'rollback','--fixture','--state',d],check=True)
            self.assertEqual(run.active(db),0)
            (root/'1/tiny.json').write_text('broken')
            with self.assertRaises(RuntimeError): run.checkpoint(root,db,1)
    def test_failure_keeps_parent(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(Tiny,'fit',side_effect=ArithmeticError):
                with self.assertRaises(ArithmeticError): run.cycle(Path(d),None,None)
            self.assertEqual(run.active(run.connect(Path(d))),0)

if __name__=='__main__': unittest.main()
