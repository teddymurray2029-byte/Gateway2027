"""Paired 397B evidence trials. No gold answer is sent to the inference engine."""
import argparse, hashlib, json, math, os, random, subprocess, time
from pathlib import Path
import bench as b

ROOT=b.BASE/"lab-state"
PLAN={"seed":397,"train":8,"validation":8,"test":16,"draft_tokens":24,
      "thresholds":[0,0.5,1,2,4,100000],"transfer_per_domain":8}

def transfer():
    rng=random.Random(327)
    groups={"math":[],"code":[],"logic":[]}
    def add(k,stem,truth,choices):
        rng.shuffle(choices)
        assert len(set(choices))==4 and truth in choices
        q=stem+"\n"+"\n".join(f"{a}. {x}" for a,x in zip(b.LETTERS,choices))
        groups[k].append(["local",q,4,b.LETTERS[choices.index(truth)]])
    for i in range(PLAN["transfer_per_domain"]):
        a=9+3*i
        n=5+i
        x=a*n-3
        add("math",f"A shop has {n} boxes of {a} pens each. It sells three pens. How many remain?",x,[x,x+6,x+3,x-3])
        v=sum(range(1,n,2))
        add("code",f"What does Python print?\nprint(sum(range(1, {n}, 2)))",v,[v,v-1,v+2,v+n])
        names=list("ABCD")
        rng.shuffle(names)
        facts=[f"{p} precedes {q}." for p,q in zip(names,names[1:])]
        rng.shuffle(facts)
        j=i%4
        add("logic"," ".join(facts)+f" Which item occupies position {j+1}, counting from 1?",names[j],list("ABCD"))
    return groups

def margin(v):
    x,y=sorted(v,reverse=True)[:2]
    return x-y

def hits(data,t):
    return {name:[max(range(len(d)),key=(h if margin(d)<t else d).__getitem__)==gold
                  for d,h,gold in rows] for name,rows in data.items()}

def report(data,t):
    before,after=hits(data,0),hits(data,t)
    delta=b.compare(before,after)
    delta.pop("accepted")
    w,l=delta["wins"],delta["losses"]
    delta.update(direct=b.counts(before),candidate=b.counts(after),
                 extra_passes=sum(margin(d)<t for rows in data.values() for d,_,_ in rows),
                 one_sided_p=sum(math.comb(w+l,i) for i in range(w,w+l+1))/2**(w+l))
    return delta

def select(data):
    def merit(t):
        r=report(data,t)
        return (r["wins"]-r["losses"],-r["extra_passes"],-t)
    return max(PLAN["thresholds"],key=merit)

def promote(r):
    return r["wins"]-r["losses"]>=2 and min(r["gains"].values())>=0

def pick(data,split):
    out={}
    for k,rows in data.items():
        rows=sorted(rows,key=lambda x:hashlib.sha256((str(PLAN["seed"])+x[1]).encode()).digest())
        out[k]=rows[:PLAN[split]]
    return out

class Runner:
    def __init__(self,a):
        self.model=a.model.resolve()
        self.cache=a.cache
        self.end=time.monotonic()+a.minutes*60
        self.engine=b.BASE/"LLM2EXE/build"/("l2e_run"+b.EXE)
        gw=b.BASE/"Gateway/target/release"/("gateway"+b.EXE)
        subprocess.run([gw,"l2e-check",self.model],check=True)
        if b"GF_DRAFT" not in self.engine.read_bytes(): raise RuntimeError("Build the new backend first")
        paths=[self.model/"qwen35-397b-base.gguf"]+[self.model/f"qwen35-397b-{i:05}-of-00006.l2ex" for i in range(1,7)]
        fingerprint=dict(files=[[str(p),p.stat().st_size,p.stat().st_mtime_ns] for p in paths],
                         cli=b.digest(gw),engine=b.digest(self.engine),cache=self.cache)
        if a.action!="pilot":
            b.freeze(ROOT/"runtime.json",fingerprint)
        self.folder=ROOT/("pilot-cache" if a.action=="pilot" else "scores")
        self.folder.mkdir(exist_ok=True)
        self.key=json.dumps(fingerprint,sort_keys=True)

    def score(self,q,n,draft,refresh=False):
        key=hashlib.sha256(json.dumps([self.key,q,n,draft]).encode()).hexdigest()
        f=self.folder/(key+".json")
        if refresh or not f.exists():
            start=time.monotonic()
            left=self.end-start
            if left<=1: raise TimeoutError
            v=b.infer(self.engine,self.model,q,self.cache,left,draft)
            b.save(f,dict(scores=v[:n],seconds=round(time.monotonic()-start,2)))
        record=json.loads(f.read_text())
        v=record["scores"]
        if len(v)!=n or not all(map(math.isfinite,v)): raise ValueError("Bad cached result")
        return record

    def pair(self,groups,t):
        data={}
        for k,rows in groups.items():
            data[k]=[]
            for i,(_,q,n,y) in enumerate(rows,1):
                print(k,i,"of",len(rows),flush=True)
                d=self.score(q,n,0)["scores"]
                h=self.score(q,n,PLAN["draft_tokens"])["scores"] if margin(d)<t else d
                data[k].append((d,h,b.LETTERS.index(y)))
        return data

def emit(x):
    print(json.dumps(x,indent=2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["prepare","pilot","develop","audit","status","ask"])
    ap.add_argument("--model",type=Path,default=os.getenv("GATEWAY_MODEL_DIR",
        ("D:/Gateway" if b.EXE else "/mnt/d/Gateway")+"/models/Qwen3.5-397B-LLM2EXE"))
    ap.add_argument("--cache",type=int,default=24)
    ap.add_argument("--minutes",type=int,default=45)
    ap.add_argument("--question")
    ap.add_argument("--choices",nargs="+")
    a=ap.parse_args()
    if a.action=="status":
        for name in ("manifest","pilot","proposal","policy","audit"):
            p=ROOT/(name+".json")
            if p.exists(): print(name,p.read_text())
        print("Completed development/audit passes",len(list((ROOT/"scores").glob("*.json"))))
        return
    if a.action=="prepare":
        import prepare_locked
        prepare_locked.prepare(ROOT)
    if not (ROOT/"manifest.json").exists(): ap.error("Run prepare first")
    if a.minutes<1 or not 8<=a.cache<=40: ap.error("Use 8 to 40 GiB and positive minutes")
    fingerprint=dict(plan=PLAN,manifest=b.digest(ROOT/"manifest.json"),source=b.digest(Path(__file__)),
                     scoring=b.digest(Path(b.__file__)))
    b.freeze(ROOT/"plan.json",fingerprint)
    if a.action=="prepare": return
    runner=Runner(a)
    if a.action=="pilot":
        row=min(b.read(ROOT,"train")["easy"],key=lambda x:len(x[1]))
        print("Running one short ARC-Easy training item. No validation or test items.",flush=True)
        rec=runner.score(row[1],row[2],0,True)
        pred=b.LETTERS[max(range(row[2]),key=rec["scores"].__getitem__)]
        receipt=dict(question_id=hashlib.sha256(row[1].encode()).hexdigest(),model=str(runner.model),
                     seconds=rec["seconds"],correct=pred==row[3],cache=a.cache)
        b.save(ROOT/"pilot.json",receipt)
        emit(receipt)
        return
    proposal=ROOT/"proposal.json"
    policy=ROOT/"policy.json"
    if a.action=="develop":
        if not proposal.exists():
            train=runner.pair(pick(b.read(ROOT,"train"),"train"),max(PLAN["thresholds"]))
            t=select(train)
            b.freeze(proposal,dict(threshold=t,training=report(train,t)))
        if not policy.exists():
            t=json.loads(proposal.read_text())["threshold"]
            if t:
                validation=runner.pair(pick(b.read(ROOT,"validation"),"validation"),t)
                r=report(validation,t)
                b.freeze(policy,dict(threshold=t if promote(r) else 0,validation=r))
            else: b.freeze(policy,dict(threshold=0,reason="No training gain"))
        emit(json.loads(policy.read_text()))
        return
    if not policy.exists(): ap.error("Run develop first")
    t=json.loads(policy.read_text())["threshold"]
    if a.action=="ask":
        if not a.question or not a.choices or not 2<=len(a.choices)<=5: ap.error("Use --question and --choices with 2 to 5 possible answers")
        q=a.question+"\n"+"\n".join(f"{x}. {y}" for x,y in zip(b.LETTERS,a.choices))
        v=runner.score(q,len(a.choices),0)["scores"]
        if margin(v)<t: v=runner.score(q,len(a.choices),PLAN["draft_tokens"])["scores"]
        print(b.LETTERS[max(range(len(v)),key=v.__getitem__)])
        return
    if not t:
        print("STOP. Direct baseline retained. No holdout consumed.")
        return
    b.freeze(ROOT/"audit.lock",dict(policy=b.digest(policy),plan=b.digest(ROOT/"plan.json")))
    audit=ROOT/"audit.json"
    if not audit.exists():
        groups=pick(b.read(ROOT,"test"),"test")
        groups.update(transfer())
        r=report(runner.pair(groups,t),t)
        r["decision"]="PROMISING" if promote(r) and r["one_sided_p"]<=0.05 else "INCONCLUSIVE OR REGRESSION"
        b.freeze(audit,r)
    emit(json.loads(audit.read_text()))

if __name__=="__main__":
    try: main()
    except (TimeoutError,subprocess.TimeoutExpired):
        raise SystemExit("Time limit reached. Completed passes saved. Repeat this command to resume or increase --minutes.")
