"""Wave 2 manifest. The keep decision stays PQ only.
  (a) Wave 1 clips that failed the gate: same scene and camera, seed offset 1
  (b) scenes whose front/rear yaw still disagree: regenerate the other of the two cameras
"""
import os
import json, sys
from pathlib import Path
import numpy as np
FW = Path(os.environ["KIT_WIN"]) / "fw"; R = Path(os.environ["KIT_ROOT"]); ITER = R / "iter"
import emc_calibrated as EC
ev = json.load(open(FW / "out/eval_pilot_full0_full1_full2.json")); keep = set(ev["keep"])
meta = EC.load_meta(str(ITER / "meta/test_meta.jsonl")); sids = sorted(meta)
past_fl = dict(np.load(ITER / "flows/test_past_flow.npz")); s1b_fl = dict(np.load(ITER / "flows/test_s1b_videos_flow.npz"))
s0 = dict(np.load(ITER / "wave1/gen/H21c_s0/flow.npz")); s1 = dict(np.load(ITER / "wave1/gen/H21c_s1/flow.npz"))
pick = json.load(open(Path(__file__).resolve().parent / "setc_pick416.json")); r0 = dict(s1b_fl)
for k, p in pick.items(): r0[k] = s0[k] if "H21c_s0" in p else s1[k]
allc = []
for t in ("pilot", "full0", "full1", "full2"):
    fl = dict(np.load(FW / f"out/flow_{t}.npz")); allc += list(fl)
    r0.update({k: v for k, v in fl.items() if k in keep})
params = json.load(open(Path(__file__).resolve().parent / "params_allval.json"))
ty = {s: int(str(meta[s].get("scenario_type", "0")).split()[0]) for s in sids}
failg0 = [k for k in allc if k not in keep]
regen_cam = {k.split("/")[0]: k.split("/")[1] for k in allc}
still = []
for s in sids:
    past = np.asarray(meta[s]["trajectory"]["past"], float); f = EC.extract_features(r0, s, past_fl, past)
    if f is None: continue
    _, fr, _ = EC.reconstruct_motion(f, params, EC.DEFAULT_SMOOTH_WIN, 1.8, "avg", (0, 1, 2, 3))
    if not all(fr) and ty[s] != 5 and s in regen_cam: still.append(s)
other = {"front": "rear", "rear": "front"}
rows = [(k.split("/")[0], k.split("/")[1], 1) for k in failg0] + [(s, other[regen_cam[s]], 0) for s in still]
print(f"(a) g0-failed retries {len(failg0)}; (b) still fr-fail scenes -> other cam {len(still)}; total {len(rows)}")
rows.sort()
chunks = [rows[i::3] for i in range(3)]
for i, ch in enumerate(chunks):
    with open(FW / f"out/manifest_w2c{i}.txt", "w") as f, open(FW / f"out/tasks_w2c{i}.txt", "w") as g:
        for s, c, so in ch:
            pv, st = ("v3m", 20) if ty[s] in (1, 6) else ("v2", 15)
            f.write(f"FR_s0 {s} {c} {pv} {st} 9 1 {so} frozen\n"); g.write(f"{s} {c}\n")
print([len(c) for c in chunks])
