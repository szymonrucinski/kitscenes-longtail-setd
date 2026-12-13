"""Pick (scene, camera) pairs to regenerate: Set-C scenes whose front and rear yaw disagree.
A straight segment votes 1 for the camera with the larger absolute yaw. A turning segment votes 0.5 for each camera, so a tie goes to front. Uses no labels.

usage: python select_fr.py OUTDIR NPILOT
"""
import os
import json, sys
from pathlib import Path
import numpy as np
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); NP = int(sys.argv[2])
R = Path(os.environ["KIT_ROOT"]); ITER = R / "iter"
import emc_calibrated as EC
meta = EC.load_meta(str(ITER / "meta/test_meta.jsonl")); sids = sorted(meta)
past_fl = dict(np.load(ITER / "flows/test_past_flow.npz")); s1b_fl = dict(np.load(ITER / "flows/test_s1b_videos_flow.npz"))
s0 = dict(np.load(ITER / "wave1/gen/H21c_s0/flow.npz")); s1 = dict(np.load(ITER / "wave1/gen/H21c_s1/flow.npz"))
pick = json.load(open(Path(__file__).resolve().parent / "setc_pick416.json")); r0 = dict(s1b_fl)
for k, p in pick.items(): r0[k] = s0[k] if "H21c_s0" in p else s1[k]
r3 = {json.loads(l)["scenario_id"]: np.asarray(json.loads(l)["future_trajectory"], float) for l in open(Path(os.environ["KLT_WAVE1"]) / "pkg_final_416_R3/trajectories.jsonl")}
rows = []
for s in sids:
    past = np.asarray(meta[s]["trajectory"]["past"], float); f = EC.extract_features(r0, s, past_fl, past)
    if f is None: continue
    yf = EC.smooth_1d(f["yaw_front"], EC.DEFAULT_SMOOTH_WIN); yr = EC.smooth_1d(f["yaw_rear"], EC.DEFAULT_SMOOTH_WIN)
    cl = EC.traj_classes(r3[s])[0][0]
    votes = {"front": 0.0, "rear": 0.0}; nfail = 0
    for j, sl in enumerate((slice(0, 14), slice(14, 24))):
        sf, sr = float(np.sum(yf[sl])), float(np.sum(yr[sl]))
        ok = (abs(sf) < EC.DEFAULT_FR_THR and abs(sr) < EC.DEFAULT_FR_THR) or (np.sign(sf) == np.sign(sr) and (min(abs(sf), abs(sr)) + EC.DEFAULT_FR_THR) / (max(abs(sf), abs(sr)) + EC.DEFAULT_FR_THR) >= EC.DEFAULT_FR_RATIO)
        if ok: continue
        nfail += 1; st = cl[j][0]; sp = 1 if "left" in st else (-1 if "right" in st else 0)
        if sp == 0: votes["front" if abs(sf) > abs(sr) else "rear"] += 1
        else: votes["front" if abs(sf) > abs(sr) else "rear"] += 0.5; votes["rear" if abs(sf) > abs(sr) else "front"] += 0.5
    if nfail == 0: continue
    ty = int(str(meta[s].get("scenario_type", "0")).split()[0])
    cam = max(votes, key=votes.get); rows.append((s, cam, ty, nfail))
print(f"fr-fail scenes {len(rows)}; cams front {sum(r[1]=='front' for r in rows)} rear {sum(r[1]=='rear' for r in rows)}; Night excluded {sum(r[2]==5 for r in rows)}")
rows = [r for r in rows if r[2] != 5]
rows.sort(key=lambda r: (-r[3], r[0]))
def write(tag, rr):
    with open(OUT / f"tasks_{tag}.txt", "w") as f:
        for s, cam, ty, n in rr: f.write(f"{s} {cam}\n")
    with open(OUT / f"manifest_{tag}.txt", "w") as f:
        for s, cam, ty, n in rr:
            pv, st = ("v3m", 20) if ty in (1, 6) else ("v2", 15)
            f.write(f"FR_s0 {s} {cam} {pv} {st} 9 1 0 frozen\n")
rng = np.random.RandomState(0); pil = [rows[i] for i in sorted(rng.choice(len(rows), min(NP, len(rows)), replace=False))]
write("pilot", pil); write("all", rows); print("pilot", len(pil), "all", len(rows))
