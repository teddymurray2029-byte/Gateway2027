"""Gateway experimental student. All state is local. No network downloads."""
import argparse, hashlib, json, math, os, sqlite3, subprocess, sys, time
from pathlib import Path
import tasks
from models import Tiny, Student

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'student-state'
def signature(paths):
    h=hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        with p.open('rb') as f:
            for block in iter(lambda:f.read(4<<20),b''): h.update(block)
    return h.hexdigest()

def identity(base):
    files=list(HERE.glob('*.py'))
    if base:
        cfg=json.loads((base/'config.json').read_text())
        if cfg.get('model_type')!='qwen3_5' or cfg.get('text_config',{}).get('hidden_size')!=2048:
            raise ValueError("Expected original Qwen3.5-2B HF folder (text width 2048)")
        weights=list(base.glob('*.safetensors'))
        if not weights or not (base/'tokenizer.json').is_file():
            raise ValueError("Missing HF safetensors or tokenizer.json")
        files+=weights+list(base.glob('*.json'))+list(base.glob('*.jinja'))
    return signature(files)

def gate(before,after,guards,post):
    assert len(before)==len(after)==48 and len(guards)==len(post)==8
    wins=sum(b and not a for a,b in zip(before,after))
    losses=sum(a and not b for a,b in zip(before,after))
    n=wins+losses
    p=sum(math.comb(n,i) for i in range(wins,n+1))/2**n
    drops=[i for i in range(4) if sum(after[i*12:i*12+12])<sum(before[i*12:i*12+12])]
    reg=sum(a and not b for a,b in zip(guards,post))
    ok=wins-losses>=3 and p<=.05/3 and not drops and not reg
    return dict(result='ACCEPT' if ok else 'REJECT',before=sum(before),after=sum(after),
                total=48,wins=wins,losses=losses,paired_p=p,category_drops=drops,control_losses=reg)

def connect(folder):
    folder.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(folder/'runs.sqlite',timeout=2)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, active INTEGER, fingerprint TEXT);
    CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY,parent INTEGER,status TEXT,details TEXT,digest TEXT);
    """)
    return db

def active(db):
    row=db.execute('select active from state where id=1').fetchone()
    return row[0] if row else 0

def checkpoint(folder,db,k):
    if not k: return None
    path=folder/str(k)
    digest=db.execute("select digest from runs where id=? and status='ACCEPT'",(k,)).fetchone()
    if not digest or digest[0]!=signature(path.glob('*.*')):
        raise RuntimeError('Missing or modified accepted adapter')
    return path

def cycle(folder,base,question):
    tasks.validate()
    db=connect(folder)
    fp=identity(base)
    db.execute('insert or ignore into state values(1,0,?)',(fp,))
    db.commit()
    if fp!=db.execute('select fingerprint from state').fetchone()[0]:
        raise RuntimeError('Base, tokenizer or training code changed; refusing mixed results')
    parent=active(db)
    def load(path):
        return Student(base,path) if base else Tiny(path)
    if question:
        m=load(checkpoint(folder,db,parent))
        label=m.predict(question)
        print('Active',parent,'prediction',label,tasks.NAMES[tasks.LABELS.index(label)])
        return
    k=db.execute('select count(*) from runs').fetchone()[0]+1
    if k>3: raise RuntimeError('Three trial budget consumed. Stop and review evidence.')
    db.execute("insert into runs values(?,?,'STARTED',NULL,NULL)",(k,parent))
    db.commit()
    m=load(checkpoint(folder,db,parent))
    train=tasks.train(k)
    wrong=[(q,y) for q,y in train if m.predict(q)!=y]
    print('Round',k,'parent',parent,'training errors',len(wrong),flush=True)
    def score(model):
        return ([model.predict(q)==y for q,y in tasks.exam(k-1)],
                [model.predict(q,True)==y for q,y in tasks.controls(k-1)])
    before,guards=score(m)
    if not wrong or sum(before)>42:
        report=dict(result='STOP',before=sum(before),reason='no training errors or too little headroom to pass gate')
        digest=None
    else:
        dest=folder/str(k)
        dest.mkdir()
        m.fit(wrong+train,dest)
        del m
        if base:
            import torch,gc
            gc.collect()
            torch.cuda.empty_cache()
        digest=signature(dest.glob('*.*'))
        candidate=load(dest)
        after,post=score(candidate)
        report=gate(before,after,guards,post)
        report.update(train_errors=len(wrong),before_mask=before,after_mask=after,
                      controls_before=guards,controls_after=post)
    result=report['result']
    with db:
        db.execute('update runs set status=?,details=?,digest=? where id=?',(result,json.dumps(report),digest,k))
        if result=='ACCEPT':
            db.execute('update state set active=? where id=1',(k,))
    print(json.dumps({a:b for a,b in report.items() if isinstance(b,(str,int,float)) or a=="category_drops"}),flush=True)

def main():
    ap=argparse.ArgumentParser(description='Local tool selection experiment. Never executes a tool.')
    ap.add_argument('action',choices=['start','autonomous','status','rollback','route','demo'])
    ap.add_argument('--base',type=Path,default=os.environ.get('GW_STUDENT'))
    ap.add_argument('--question')
    ap.add_argument('--state',type=Path,default=ROOT)
    ap.add_argument('--fixture',action='store_true',help='tiny CPU test only')
    ap.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=ap.parse_args()
    fixture=a.fixture or a.action=='demo'
    base=None if fixture else a.base
    folder=a.state.resolve()/('fixture' if fixture else 'qwen')
    db=connect(folder)
    if a.action=='status':
        print('State',folder,'active',active(db))
        for k,parent,status,details in db.execute('select id,parent,status,details from runs'):
            print(k,'from',parent,status,{x:y for x,y in json.loads(details or '{}').items() if not isinstance(y,list)})
        return
    if a.action=='route' and not a.question: ap.error('route needs --question')
    if a.action!='rollback' and not fixture and not base: ap.error('Set GW_STUDENT or --base to original HF Qwen3.5-2B directory')
    if a.worker:
        cycle(folder,base,a.question if a.action=='route' else None)
        return
    if os.name!="posix": ap.error("Use Ubuntu WSL for training and rollback")
    import fcntl
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=='rollback':
            current=active(db)
            if not current: raise RuntimeError('Already on base')
            previous=db.execute('select parent from runs where id=?',(current,)).fetchone()[0]
            checkpoint(folder,db,previous)
            with db: db.execute('update state set active=?',(previous,))
            print('Restored',previous)
            return
        for _ in range(3 if a.action=='autonomous' else 1):
            if a.action!='route' and db.execute('select count(*) from runs').fetchone()[0]>=3:
                print('Round limit reached. No further training.')
                break
            try:
                subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:],'--worker'],
                               timeout=1800,check=True,pass_fds=(lock.fileno(),))
            except BaseException:
                with db: db.execute("update runs set status='ABORTED' where status='STARTED'")
                raise
            if a.action=='autonomous' and db.execute('select status from runs order by id desc limit 1').fetchone()[0]=='STOP': break
if __name__=='__main__':
    if sys.argv[1:2]==['bench']:
        import bench
        bench.main(sys.argv[2:])
    else:
        main()
