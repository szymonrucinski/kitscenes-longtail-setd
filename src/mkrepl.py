"""Replacement map for build.py: the clips that passed the gate in an fw_eval json.
For each key, the last tag in the given order whose clip passed wins.

usage: python mkrepl.py EVAL.json TAG1+TAG2+... OUT.json
"""
import os
import json, sys
from pathlib import Path
FW = Path(os.environ["KIT_WIN"]) / "fw"; ev = json.load(open(sys.argv[1])); tags = sys.argv[2].split("+"); keep = set(ev["keep"])
def pq(p): return {(d["scenario_id"], d["camera"]): d["pq_raw"] for d in map(json.loads, open(p))}
repl = {}
for t in tags:
    g1, ga, f1, fa = (pq(FW / f"out/pq_{t}_{x}.jsonl") for x in ("gen_1fps", "gen_all", "ref_1fps", "ref_all"))
    for (s, c), v in g1.items():
        if (s, c) in ga and min(v - f1[(s, c)], ga[(s, c)] - fa[(s, c)]) >= 0:
            p = FW / f"gen_{t}/FR_s0/{s}/{c}.mp4"; assert p.exists(), p; repl[f"{s}/{c}"] = str(p)
assert set(repl) == keep, (len(repl), len(keep), sorted(set(repl) ^ keep)[:5])
json.dump(repl, open(sys.argv[3], "w"), indent=0); print("repl", len(repl))
