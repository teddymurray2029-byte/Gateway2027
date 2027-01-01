import unittest,tempfile
from pathlib import Path
import bench as b

class Checks(unittest.TestCase):
    def test_gate(self):
        self.assertFalse(b.compare({"a":[0,0],"b":[1]},{"a":[1,1],"b":[0]})["accepted"])
    def test_labels(self):
        r=dict(question_stem="why",choices=dict(text=list("abcd"),label=list("1234")),answerKey="3")
        self.assertEqual(b.encode(r)[3],"C")
    def test_overlap(self):
        x=b.partition(dict(test={"a":["a"]},validation={"a":["a","b"]},train={"a":["a","b","c"]}))
        self.assertEqual(x["train"]["a"],["c"])
    def test_learning(self):
        train={"a":[([0.1,0],1)]}
        r=b.evolve(train,train,3)
        self.assertTrue(r["validation_perfect"])
        self.assertEqual(r["baseline"]["a"][0],0)
    def test_reject(self):
        train={"a":[([0.1,0],1)]}
        r=b.evolve(train,{"a":[([0.1,0],0),([4.,0],1)]},3)
        self.assertEqual(r["offsets"],[0]*5)
        self.assertEqual(len(r["trials"]),2)
    def test_workflow(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            model=root/"model"
            model.mkdir()
            (model/"qwen35-397b-base.gguf").touch()
            for i in range(1,7):
                (model/f"qwen35-397b-{i:05}-of-00006.l2ex").touch()
            build=root/"LLM2EXE/build"
            build.mkdir(parents=True)
            (build/("l2e_run"+b.EXE)).write_bytes(b"GF_MC1")
            hashes={}
            for split in ("train","validation","test"):
                f=root/(split+".json")
                b.save(f,{"easy":[[split,split,2,"B"]]})
                hashes[split]=b.digest(f)
            b.save(root/"manifest.json",dict(hashes=hashes))
            args=["--root",d,"--model",str(model)]
            with patch.object(b,"BASE",root),patch.object(b.subprocess,"run"),patch.object(b,"infer",return_value=[0.1,0,0,0,0]) as call:
                b.main(["pilot"]+args)
                b.main(["train"]+args)
                self.assertEqual(call.call_count,2)
                b.main(["final"]+args)
                b.main(["final"]+args)
                self.assertEqual(call.call_count,3)
                self.assertTrue(b.json.loads((root/"final.json").read_text())["all_correct"])
                with self.assertRaises(RuntimeError): b.freeze(root/"final.lock",{})
    def test_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            b.save(p/"manifest.json",{"hashes":{"test":"wrong"}})
            b.save(p/"test.json",{})
            with self.assertRaises(ValueError): b.read(p,"test")
if __name__=="__main__": unittest.main()
