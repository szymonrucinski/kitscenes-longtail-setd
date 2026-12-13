"""Build the base package: the first videos.zip with the regenerated side and rear clips swapped in.

usage: package_wave1.py --s1b-zip Z --repl repl.json --traj T --out DIR --name NAME
repl.json: {"<sid>/<cam>": "/abs/path/to/new.mp4", ...}  (front clips are refused)
"""
import argparse, hashlib, json, shutil, zipfile
from pathlib import Path
CAMS = ("front","front_left","front_right","rear","rear_left","rear_right")
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
ap=argparse.ArgumentParser()
for k in ("s1b-zip","repl","traj","out","name"): ap.add_argument("--"+k,required=True)
a=ap.parse_args()
repl=json.load(open(a.repl))
for k in repl: assert not k.endswith("/front"), f"front replacement forbidden: {k}"
src=zipfile.ZipFile(a.s1b_zip); names=[i.filename for i in src.infolist()]
assert len(names)==2400 and len(set(names))==2400
exp={f"{s}/{c}.mp4" for s in {n.split('/')[0] for n in names} for c in CAMS}; assert set(names)==exp
assert all(f"{k}.mp4" in exp for k in repl)
out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
zp=out/"videos.zip"; n_rep=0
with zipfile.ZipFile(zp,"w",compression=zipfile.ZIP_STORED) as z:
    for n in names:
        k=n[:-4]
        if k in repl:
            data=Path(repl[k]).read_bytes(); n_rep+=1
        else: data=src.read(n)
        zi=zipfile.ZipInfo(n,date_time=src.getinfo(n).date_time); zi.compress_type=zipfile.ZIP_STORED
        z.writestr(zi,data)
assert zp.stat().st_size<3_000_000_000-50_000_000
tj=out/"trajectories.jsonl"; shutil.copyfile(a.traj,tj)
rows=[json.loads(l) for l in open(tj)]; assert len(rows)==400
chk=zipfile.ZipFile(zp); bad=0
for n in names:
    if n[:-4] not in repl and chk.read(n)!=src.read(n): bad+=1
assert bad==0 and chk.testzip() is None
(out/"SHA256SUMS.txt").write_text(f"{sha(zp)}  videos.zip\n{sha(tj)}  trajectories.jsonl\n")
json.dump({"name":a.name,"n_replaced":n_rep,"replaced":sorted(repl)},open(out/"manifest.json","w"))
print(a.name,"replaced",n_rep,"zip",zp.stat().st_size,"sha",sha(zp),"traj sha",sha(tj))
