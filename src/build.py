"""Build the final package: the base videos.zip with the kept clips replaced, and the base trajectories unchanged.

usage: python build.py REPL.json OUTDIR
"""
import os
import json, sys, zipfile, shutil, hashlib
from pathlib import Path
SRC = Path(os.environ["KLT_WAVE1"]) / "pkg_final_416_R3"; repl = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
zi = zipfile.ZipFile(SRC / "videos.zip"); names = zi.namelist(); assert len(names) == 2400
n = 0
with zipfile.ZipFile(out / "videos.zip", "w", zipfile.ZIP_STORED) as zo:
    for info in zi.infolist():
        key = info.filename[:-4]
        data = open(repl[key], "rb").read() if key in repl else zi.read(info.filename)
        n += key in repl
        zinfo = zipfile.ZipInfo(info.filename, date_time=info.date_time); zinfo.compress_type = info.compress_type; zinfo.external_attr = info.external_attr
        zo.writestr(zinfo, data)
assert n == len(repl), (n, len(repl))
shutil.copy(SRC / "trajectories.jsonl", out / "trajectories.jsonl")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
with open(out / "SHA256SUMS.txt", "w") as f:
    for fn in ("videos.zip", "trajectories.jsonl"): f.write(f"{sha(out / fn)}  {fn}\n")
json.dump(sorted(repl), open(out / "changed_clips.json", "w"), indent=0)
print("replaced", n, open(out / "SHA256SUMS.txt").read())
