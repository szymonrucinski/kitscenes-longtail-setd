"""Never-worse OneAlign gate for the regenerated clips, plus local EMC diagnostics.

A regenerated clip is kept only if its PQ is at least the PQ of the clip it replaces at 1 fps and on all frames.
The keep decision uses PQ only. The script also reports the local EMC on the shipped trajectories.

usage: python fw_eval.py TAG[,TAG2...]
"""
import os
import json, sys
from pathlib import Path
import numpy as np
FW = Path(os.environ["KIT_WIN"]) / "fw"; TAGS = sys.argv[1].replace("+", ",").split(",")
R = Path(os.environ["KIT_ROOT"]); ITER = R / "iter"
import emc_calibrated as EC
from emc_score import BOARD, KS, W_SCALE, score as FS
def pq(p): return {(d["scenario_id"], d["camera"]): d["pq_raw"] for d in map(json.loads, open(p))} if Path(p).exists() else {}
meta = EC.load_meta(str(ITER / "meta/test_meta.jsonl")); sids = sorted(meta); params = json.load(open(Path(__file__).resolve().parent / "params_allval.json"))
s1b_traj = EC.load_jsonl_traj(str(ITER / "cal/base_trajectories.jsonl"))
past_fl = dict(np.load(ITER / "flows/test_past_flow.npz")); s1b_fl = dict(np.load(ITER / "flows/test_base_videos_flow.npz"))
s0 = dict(np.load(ITER / "wave1/gen/H21c_s0/flow.npz")); s1 = dict(np.load(ITER / "wave1/gen/H21c_s1/flow.npz"))
pick = json.load(open(Path(__file__).resolve().parent / "pick416.json")); r0 = dict(s1b_fl)
for k, p in pick.items(): r0[k] = s0[k] if "H21c_s0" in p else s1[k]
r3 = {json.loads(l)["scenario_id"]: np.asarray(json.loads(l)["future_trajectory"], float) for l in open(Path(os.environ["KLT_WAVE1"]) / "pkg_final_416_R3/trajectories.jsonl")}
gfl, keep, allc, margins, gk = {}, [], [], [], {}
for t in TAGS:
    fl = dict(np.load(FW / f"out/flow_{t}.npz")); g1, ga, f1, fa = (pq(FW / f"out/pq_{t}_{x}.jsonl") for x in ("gen_1fps", "gen_all", "ref_1fps", "ref_all"))
    for key, v in fl.items():
        s, c = key.split("/"); gfl[key] = v; allc.append(key)
        if (s, c) in g1 and (s, c) in ga and (s, c) in f1 and (s, c) in fa:
            m = min(g1[(s, c)] - f1[(s, c)], ga[(s, c)] - fa[(s, c)]); margins.append(m)
            if m >= 0:
                gk[key] = v
                if key not in keep: keep.append(key)
print(f"clips {len(allc)}; PQ-scored {len(margins)}; g0 pass {len(keep)} ({100*len(keep)/max(1,len(margins)):.0f}%); margin median {np.median(margins) if margins else float('nan'):+.2f}", flush=True)
wf = np.array([W_SCALE[k] for k in KS], float); wf /= wf.sum(); ALL = list(KS) + [1.0]
cls0 = {s: EC.traj_classes(s1b_traj[s]) for s in sids}; c3 = {s: EC.traj_classes(r3[s]) for s in sids}
def models(fl, k): return EC.precompute_models(fl, past_fl, meta, params, speed_scale=k)
def half(fl, cam, k):
    res = {}
    for s in sids:
        past = np.asarray(meta[s]["trajectory"]["past"], float); f = EC.extract_features(fl, s, past_fl, past)
        rec, fr, _ = EC.reconstruct_motion(f, params, EC.DEFAULT_SMOOTH_WIN, k, "avg", cam); res[s] = (EC.traj_classes(rec), fr)
    return res
Ms = {k: models(s1b_fl, k) for k in ALL}
ac4 = {k: np.mean([FS(cls0[s], Ms[k]["C4"][s][0], Ms[k]["C4"][s][1])[0] for s in sids]) for k in ALL}
ac1 = {k: np.mean([FS(cls0[s], Ms[k]["C1"][s][0], (True, True), False)[0] for s in sids]) for k in ALL}
AH = {}
for nm, cam in (("A", (0, 3)), ("B", (1, 2))):
    for k in KS:
        hs = half(s1b_fl, cam, k); AH[(nm, k)] = np.mean([FS(cls0[s], hs[s][0], hs[s][1])[0] for s in sids])
def ev(fl):
    M = {k: models(fl, k) for k in ALL}; pk = {}
    for k in ALL:
        c4 = np.mean([FS(c3[s], M[k]["C4"][s][0], M[k]["C4"][s][1])[0] for s in sids]); c1 = np.mean([FS(c3[s], M[k]["C1"][s][0], (True, True), False)[0] for s in sids])
        pk[k] = float(0.5 * (c4 / ac4[k] + c1 / ac1[k]) * BOARD["S1b"])
    st = {k: float(np.mean([FS(c3[s], M[k]["C4"][s][0], M[k]["C4"][s][1])[2] for s in sids])) for k in (1.0, 1.8)}
    hf = {}
    for nm, cam in (("A", (0, 3)), ("B", (1, 2))):
        hf[nm] = float(sum(wi * np.mean([FS(c3[s], h[s][0], h[s][1])[0] for s in sids]) / AH[(nm, k)] * BOARD["S1b"] for wi, k in zip(wf, KS) for h in [half(fl, cam, k)]))
    nfr = int(sum(not all(M[1.8]["C4"][s][1]) for s in sids))
    return dict(emc6=float(sum(wi * pk[k] for wi, k in zip(wf, KS))), k10=pk[1.0], k18=pk[1.8], camA=hf["A"], camB=hf["B"], fr_fail=nfr, steer10=st[1.0], steer18=st[1.8])
res = {"SetC": ev(r0)}
fk = dict(r0); fk.update({k: gk[k] for k in keep}); res["FR_g0"] = ev(fk)
fa_ = dict(r0); fa_.update(gfl); res["FR_all_ungated"] = ev(fa_)
for n, v in res.items(): print(f"{n:15s} EMC6={v['emc6']:.5f} k1.0={v['k10']:.5f} k1.8={v['k18']:.5f} CamA={v['camA']:.5f} CamB={v['camB']:.5f} C4steer k1.0={v['steer10']:.3f} k1.8={v['steer18']:.3f} fr_fail_scenes={v['fr_fail']}")
b = res["SetC"]
for n in ("FR_g0", "FR_all_ungated"): v = res[n]; print(f"d {n}: F6 {v['emc6']-b['emc6']:+.5f} k1.0 {v['k10']-b['k10']:+.5f} k1.8 {v['k18']-b['k18']:+.5f} CamA {v['camA']-b['camA']:+.5f} CamB {v['camB']-b['camB']:+.5f}")
json.dump(dict(res=res, keep=keep, n=len(allc)), open(FW / f"out/eval_{'_'.join(TAGS)}.json", "w"), indent=1)
