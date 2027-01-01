"""Gateway science QA experiment. Model updates never consume test scores."""
import argparse, hashlib, json, os, random, re
from pathlib import Path
import subprocess, math, time, tempfile

SUITES = {"easy": ("allenai/ai2_arc", "ARC-Easy"),
          "challenge": ("allenai/ai2_arc", "ARC-Challenge"),
          "openbook": ("allenai/openbookqa", "main")}
LETTERS = "ABCDE"

def encode(row):
    stem = (row.get("question") or row["question_stem"]).strip()
    c = row["choices"]
    labels = [str(x).strip() for x in c["label"]]
    choices = c["text"]
    if not (2 <= len(labels) <= 5 and len(labels)==len(choices)==len(set(labels)) and stem):
        raise ValueError("Unsupported question layout")
    gold = LETTERS[labels.index(str(row["answerKey"]).strip())]
    q = stem+"\n"+"\n".join(f"{a}. {s}" for a,s in zip(LETTERS, choices))
    return (re.sub(r"\W+", "", stem.casefold()), q, len(labels), gold)

def prompt(q):
    return "Choose the best answer. Return only its letter.\n"+q

def partition(raw):
    # Test has priority. Remove overlapping question stems from earlier splits.
    occupied=set()
    result={}
    for split in ("test","validation","train"):
        out={}
        for name,rows in raw[split].items():
            out[name]=[r for r in rows if r[0] not in occupied]
            if not out[name]:
                raise ValueError("Empty split: "+name+" "+split)
        occupied.update(r[0] for rows in out.values() for r in rows)
        result[split]=out
    return result

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2),encoding="utf8")
    tmp.replace(p)

def prepare(root):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    raw={s:{} for s in ("train","validation","test")}
    revisions={}
    for name,(repo,config) in SUITES.items():
        if repo not in revisions:
            revisions[repo]=HfApi().dataset_info(repo).sha
        ds=load_dataset(repo,config,revision=revisions[repo])
        for split in raw:
            raw[split][name]=[encode(r) for r in ds[split]]
    data=partition(raw)
    root.mkdir(parents=True,exist_ok=False)
    for split,group in data.items():
        save(root/(split+".json"),group)
    manifest={"revisions":revisions,"counts":{s:{k:len(v) for k,v in g.items()} for s,g in data.items()},
              "hashes":{s:digest(root/(s+".json")) for s in data}}
    save(root/"manifest.json",manifest)
    print(json.dumps(manifest,indent=2))

def read(root,split):
    p=root/(split+".json")
    if digest(p)!=json.loads((root/"manifest.json").read_text())["hashes"][split]:
        raise ValueError("Dataset changed")
    return json.loads(p.read_text())

BASE=Path(__file__).resolve().parents[2]
EXE=".exe" if os.name=="nt" else ""

def infer(engine,model,question,cache,seconds,evidence=0):
    env=dict(os.environ,GF_MC_SCORES="1")
    env.pop("GF_EVIDENCE",None)
    if evidence: env["GF_EVIDENCE"]=str(evidence)
    env.pop("GF_PROFILE",None)
    env.pop("GF_PACK",None)
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/"input.txt"
        instruction=("Give one short decisive fact, calculation or counterexample. Do not name the answer letter yet.\n"+question if evidence else prompt(question))
        f.write_bytes(instruction.encode())
        cmd=[engine,model/"qwen35-397b-base.gguf","--experts",
             model/"qwen35-397b-00001-of-00006.l2ex","--cache",str(cache),
             "--prefetch","0","-t","4","-b","32","-c","2048","--chat","-f",f,"-n","1"]
        proc=subprocess.run(cmd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,
                            timeout=seconds,encoding="utf8",errors="replace")
    lines=[x for x in proc.stderr.splitlines() if x.startswith("GF_MC1 ")]
    if proc.returncode or len(lines)!=1:
        raise RuntimeError("Score readout failed. Rebuild the included backend. "+proc.stderr[-600:])
    if evidence and "GF_DRAFT tokens=" not in proc.stderr:
        raise RuntimeError("Missing evidence pass")
    v=list(map(float,lines[0].split()[1:]))
    if len(v)!=5 or not all(map(math.isfinite,v)): raise ValueError("Invalid logits")
    return v

def best(v,b):
    return max(range(len(v)),key=lambda i:v[i]+b[i])

def evaluate(group,b):
    return {k:[best(v,b)==y for v,y in rows] for k,rows in group.items()}

def counts(scores):
    return {k:[sum(v),len(v)] for k,v in scores.items()}

def perfect(scores):
    return all(all(v) for v in scores.values())

def compare(before,after):
    gains={k:sum(after[k])-sum(before[k]) for k in before}
    wins=sum(not x and y for k in before for x,y in zip(before[k],after[k]))
    losses=sum(x and not y for k in before for x,y in zip(before[k],after[k]))
    return dict(wins=wins,losses=losses,gains=gains,accepted=min(gains.values())>=0 and wins>losses)

def update(group,parent,rate):
    # Fit bounded position biases on training logits with a regularized softmax loss.
    b=parent.copy()
    rows=[pair for suite in group.values() for pair in suite]
    for _ in range(12):
        gradient=[0.]*5
        for v,y in rows:
            z=[x+b[i] for i,x in enumerate(v)]
            weights=[math.exp(x-max(z)) for x in z]
            for i,w in enumerate(weights):
                gradient[i]+=(int(i==y)-w/sum(weights))
        b=[max(-1.5,min(1.5,x+rate*(g/len(rows)-0.04*x))) for x,g in zip(b,gradient)]
    return b

def evolve(train,val,rounds):
    b=[0.]*5
    scores=evaluate(val,b)
    baseline=counts(scores)
    trials=[]
    misses=0
    for i in range(rounds):
        if perfect(scores) or misses>=2: break
        candidate=update(train,b,0.6/(1+misses))
        after=evaluate(val,candidate)
        t=compare(scores,after)
        trials.append(dict(t,validation=counts(after),offsets=candidate))
        if t["accepted"]:
            b,scores,misses=candidate,after,0
        else: misses+=1
    return dict(baseline=baseline,selected=counts(scores),offsets=b,trials=trials,
                validation_perfect=perfect(scores))

def freeze(file,obj):
    if file.exists():
        if json.loads(file.read_text())!=obj: raise RuntimeError("Frozen settings changed")
    else:
        with file.open("x") as f: json.dump(obj,f,indent=2)

def main(argv):
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["prepare","pilot","train","final","status","ask"])
    ap.add_argument("--root",type=Path,default=BASE/"science-state")
    ap.add_argument("--model",type=Path,default=os.getenv("GATEWAY_MODEL_DIR",
        ("D:/Gateway" if EXE else "/mnt/d/Gateway")+"/models/Qwen3.5-397B-LLM2EXE"))
    ap.add_argument("--cache",type=int,default=24)
    ap.add_argument("--minutes",type=int,default=45)
    ap.add_argument("--samples",type=int,default=16,help="per suite per development split, 0 for all")
    ap.add_argument("--rounds",type=int,choices=range(1,13),default=3)
    ap.add_argument("--question")
    ap.add_argument("--choices",nargs="+")
    a=ap.parse_args(argv)
    r=a.root
    if a.action=="prepare": return prepare(r)
    if a.action=="status":
        for n in ("manifest","settings","pilot","policy","final"):
            if (r/(n+".json")).exists(): print((r/(n+".json")).read_text())
        print("Cached items",len(list((r/"cache").glob("*.json"))))
        return
    if a.samples<0 or a.minutes<1 or not 8<=a.cache<=40: ap.error("Invalid limits")
    engine=BASE/"LLM2EXE/build"/("l2e_run"+EXE)
    gw=BASE/"Gateway/target/release"/("gateway"+EXE)
    subprocess.run([gw,"l2e-check",a.model],check=True)
    if b"GF_MC1" not in engine.read_bytes(): ap.error("Rebuild with the new build scripts")
    deadline=time.monotonic()+60*a.minutes
    manifest=r/"manifest.json"
    if not manifest.exists(): ap.error("Run prepare first")
    files=[a.model/"qwen35-397b-base.gguf"]+[a.model/f"qwen35-397b-{i:05}-of-00006.l2ex" for i in range(1,7)]
    freeze(r/"identity.json",dict(engine=digest(engine),worker=digest(Path(__file__)),manifest=digest(manifest),
        files=[[str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns] for p in files]))
    cache=r/"cache"
    cache.mkdir(exist_ok=True)
    def collect(split,count):
        group={}
        for name,rows in read(r,split).items():
            random.Random(42).shuffle(rows)
            group[name]=[]
            for i,(_,q,n,gold) in enumerate(rows[:count or None]):
                f=cache/(hashlib.sha256(q.encode()).hexdigest()+".json")
                if not f.exists():
                    remaining=deadline-time.monotonic()
                    if remaining<1: raise TimeoutError
                    print(split,name,i+1,"scoring with Qwen3.5-397B",flush=True)
                    save(f,infer(engine,a.model,q,a.cache,remaining))
                v=json.loads(f.read_text())
                group[name].append((v[:n],LETTERS.index(gold)))
            if a.action=="pilot": break
        return group
    policy=r/"policy.json"
    if a.action=="pilot":
        result=counts(evaluate(collect("train",1),[0]*5))
        save(r/"pilot.json",result)
        print("Single training example only",result)
        return
    if a.action=="train":
        if (r/"final.lock").exists(): ap.error("Final evaluation started. Training is closed.")
        freeze(r/"settings.json",dict(samples=a.samples,rounds=a.rounds))
        if not policy.exists():
            freeze(policy,evolve(collect("train",a.samples),collect("validation",a.samples),a.rounds))
        print(policy.read_text())
        return
    b=json.loads(policy.read_text())["offsets"]
    if a.action=="ask":
        if not a.question or not a.choices or not 2<=len(a.choices)<=5: ap.error("Use --question and --choices with 2-5 answers")
        q=a.question+"\n"+"\n".join(f"{x}. {s}" for x,s in zip(LETTERS,a.choices))
        v=infer(engine,a.model,q,a.cache,60*a.minutes)[:len(a.choices)]
        print("Gateway selected",LETTERS[best(v,b)])
        return
    freeze(r/"final.lock",dict(policy=digest(policy)))
    if not (r/"final.json").exists():
        test=collect("test",0)
        before,after=evaluate(test,[0]*5),evaluate(test,b)
        freeze(r/"final.json",dict(baseline=counts(before),selected=counts(after),
                 all_correct=perfect(after),gains=compare(before,after)["gains"]))
    print((r/"final.json").read_text())

if __name__=="__main__":
    import sys
    main(sys.argv[1:])
