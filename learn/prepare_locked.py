"""Download and verify the fixed public research inputs, once per installation."""
import json, time, urllib.request, shutil
from pathlib import Path
import bench as b

REV={"allenai/ai2_arc":"210d026faf9955653af8916fad021475a3f00453",
     "allenai/openbookqa":"388097ea7776314e93a529163e0fea805b8a6454"}

def download(path,url,sha):
    if path.is_file() and b.digest(path)==sha: return
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=60) as response, path.with_suffix(".part").open("wb") as f:
                shutil.copyfileobj(response,f)
            if b.digest(path.with_suffix(".part"))!=sha: raise ValueError("Dataset checksum mismatch")
            path.with_suffix(".part").replace(path)
            return
        except OSError:
            if attempt==2: raise
            time.sleep(4)

def prepare(root):
    import pyarrow.parquet as pq
    checks=json.loads(Path(__file__).with_name("files.json").read_text())
    cache=root/"downloads"
    cache.mkdir(parents=True,exist_ok=True)
    raw={s:{} for s in ("train","validation","test")}
    for name,(repo,c) in b.SUITES.items():
        for split in raw:
            path=cache/f"{c}-{split}.parquet"
            print("Checking",path.name,flush=True)
            url=f"https://huggingface.co/datasets/{repo}/resolve/{REV[repo]}/{c}/{split}-00000-of-00001.parquet"
            download(path,url,checks[path.name])
            raw[split][name]=[b.encode(x) for x in pq.read_table(path).to_pylist()]
    data=b.partition(raw)
    for split,rows in data.items():
        b.freeze(root/(split+".json"),json.loads(json.dumps(rows)))
    manifest=dict(revisions=REV,counts={s:{k:len(v) for k,v in g.items()} for s,g in data.items()},
                  hashes={s:b.digest(root/(s+".json")) for s in data})
    b.freeze(root/"manifest.json",manifest)
    print(manifest["counts"])

if __name__=="__main__": prepare(b.BASE/"lab-state")
