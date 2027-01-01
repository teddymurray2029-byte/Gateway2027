import io, json, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import lab as l

class Tests(unittest.TestCase):
    def test_gate(self):
        pairs={"a":[([1,0],[0,1],1)]*4,"b":[([0,1],[1,0],1)]}
        self.assertFalse(l.promote(l.report(pairs,2)))
        self.assertEqual(l.select({"a":pairs["b"]}),0)
        self.assertEqual(l.select({"a":pairs["a"]}),2)
    def test_paired(self):
        stats=l.report({"a":[([1,0],[0,1],1)]*6},2)
        self.assertEqual(stats["one_sided_p"],1/64)
        self.assertTrue(l.promote(stats))
    def test_domains(self):
        groups=l.transfer()
        self.assertEqual(groups,l.transfer())
        self.assertEqual(sum(map(len,groups.values())),24)
        for _,q,n,y in groups["math"]:
            import re
            a,b=map(int,re.findall(r"\d+",q.splitlines()[0]))
            self.assertIn(y+". "+str(a*b-3),q)
    def test_workflow(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            eng=p/"LLM2EXE/build"/("l2e_run"+l.b.EXE)
            eng.parent.mkdir(parents=True)
            eng.write_bytes(b"GF_DRAFT")
            gw=p/"Gateway/target/release"/("gateway"+l.b.EXE)
            gw.parent.mkdir(parents=True)
            gw.touch()
            (p/"qwen35-397b-base.gguf").touch()
            for i in range(1,7): (p/f"qwen35-397b-{i:05}-of-00006.l2ex").touch()
            hashes={}
            for s in ("train","validation","test"):
                f=p/(s+".json")
                l.b.save(f,{"easy":[[str(i),s+str(i),2,"B"] for i in range(20)]})
                hashes[s]=l.b.digest(f)
            l.b.save(p/"manifest.json",dict(hashes=hashes))
            def mock(engine,model,q,cache,limit,draft):
                return ([0,1] if draft else [1,0])+[-1]*3
            def call(action):
                with patch("sys.argv",["lab",action,"--model",str(p)]): l.main()
            with patch.object(l,"ROOT",p),patch.object(l.b,"BASE",p),patch.object(l.b.subprocess,"run"),patch.object(l.b,"infer",side_effect=mock) as m,redirect_stdout(io.StringIO()):
                call("pilot")
                self.assertEqual(m.call_count,1)
                call("develop")
                self.assertFalse(any(x.args[2].startswith("test") for x in m.call_args_list))
                call("audit")
                calls=m.call_count
                call("audit")
                self.assertEqual(m.call_count,calls)
                self.assertEqual(json.loads((p/"audit.json").read_text())["candidate"]["easy"],[16,16])
                (p/"policy.json").write_text('{"threshold":4}')
                with self.assertRaises(RuntimeError): call("audit")

if __name__=="__main__": unittest.main()
