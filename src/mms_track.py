"""Trajectory pick by weighted expected MMS, tuned on labelled train and val.

Part A sweeps the weights of l1_pick (kinematic plan weight, wide-similarity weight).
Part B tests a learned endpoint scale on top of the default pick, with 5-fold CV.

usage: python mms_track.py ROOT OUT_DIR
"""
import json, sys, itertools
from pathlib import Path
import numpy as np
MR = Path(sys.argv[1]); I = MR / "iter"; OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
import mms as M, plan_pick as PK
WV1 = (0.0, 0.75, 1.5, 3.0, 6.0); WWS = (0.0, 0.15, 0.30, 0.6)
def picks(K, v1, past, ins):
    out = {}
    for wws in WWS:
        cands, _, _, ovr, Kg, v1g, ws, refs = PK.l1_pick(K, v1, past, ins, w_v1=1.5, w_ws=wws)
        P = np.array([[PK.mms_pair_ws(cd, rf, past, w_ws=wws) for rf in refs] for cd in cands])
        n = len(refs) - 1
        for wv in WV1:
            w = np.array([1.0] * n + [wv]); w /= w.sum(); bi = n if ovr else int(np.argmax(P @ w)); out[(wv, wws)] = (bi, cands[bi])
    return out
res = {}; feats = {}; basepick = {}
for split, plan in (("train", "train_plan.jsonl"), ("val", "val_plan.jsonl")):
    S = list(M.scorable(M.load(str(I / f"meta/{split}_meta_with_refs.jsonl")))); K8 = PK.load_alpa_full(split); v1 = PK.load_traj(I / "plans" / plan)[1]
    sc_tab = {k: [] for k in itertools.product(WV1, WWS)}
    for sc in S:
        s = sc["sid"]; past = np.asarray(sc["past"], float); pk = picks(K8[s][0], v1[s], past, sc["instruction"])
        for k, (bi, c) in pk.items(): sc_tab[k].append(M.score(np.round(PK.fix_t1_geo5_ray(c, past), 4), sc))
        b = np.round(PK.fix_t1_geo5_ray(pk[(1.5, 0.30)][1], past), 4); basepick[s] = b
        E = np.asarray(K8[s][0], float)[:, -1]; p = past; v = np.diff(p, axis=0) / 0.2; sp = np.linalg.norm(v, axis=1)
        feats[s] = dict(x=[np.linalg.norm(E.mean(0)), E.std(0)[0], E.std(0)[1], E.mean(0)[1], np.linalg.norm(b[-1]), sp[-1], sp[-5:].mean(), (sp[-1] - sp[-6]), np.arctan2(v[-1, 1], v[-1, 0]) - np.arctan2(v[-6, 1], v[-6, 0])], ins=sc["instruction"], type=sc["type"], split=split, sc=sc)
    ty = np.array([sc["type"] for sc in S]); base = np.array(sc_tab[(1.5, 0.30)])
    res[split] = {f"{k[0]}|{k[1]}": dict(mean=float(np.mean(v)), d=float(np.mean(np.array(v) - base)), se=float(np.std(np.array(v) - base, ddof=1) / np.sqrt(len(v))),
                  per_type={M.TYPES[t]: float(np.mean((np.array(v) - base)[ty == t])) for t in range(7) if (ty == t).any()}) for k, v in sc_tab.items()}
    print(f"== {split} n={len(S)} base(1.5|0.30) MMS {base.mean():.4f}", flush=True)
    for k in sorted(res[split], key=lambda k: -res[split][k]["d"])[:6]: r = res[split][k]; print(f"  {k}: {r['mean']:.4f} d {r['d']:+.4f} +- {r['se']:.4f} | " + " ".join(f"{t} {v:+.3f}" for t, v in r["per_type"].items()), flush=True)
best = max(res["val"], key=lambda k: res["val"][k]["d"]); print("VAL-SELECTED weights:", best, res["val"][best]["d"], "| same on train:", res["train"][best]["d"])
try:
    from sklearn.ensemble import GradientBoostingRegressor as GBR
    MODEL = lambda: GBR(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0); print("H1 model: GBM")
except ImportError:
    class _Ridge:
        def fit(self, X, y):
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]; self.w = np.linalg.solve(Z.T @ Z + 3.0 * np.eye(Z.shape[1]), Z.T @ y); return self
        def predict(self, X): return np.c_[(X - self.mu) / self.sd, np.ones(len(X))] @ self.w
    MODEL = _Ridge; print("H1 model: ridge (sklearn missing in env)")
def KFold(n, shuffle, random_state):
    class _K:
        def split(self, X):
            idx = np.random.RandomState(random_state).permutation(len(X)); f = np.array_split(idx, n)
            for i in range(n): yield np.concatenate([f[j] for j in range(n) if j != i]), f[i]
    return _K()
sids = list(feats); INS = sorted({feats[s]["ins"] for s in sids})
X = np.array([feats[s]["x"] + [feats[s]["ins"] == i for i in INS] + [feats[s]["type"] == t for t in range(7)] for s in sids], float)
L = np.array([max(np.linalg.norm(basepick[s][-1]), 0.5) for s in sids]); de = np.array([max(np.linalg.norm(feats[s]["sc"]["refs"]["expert_like"][-1]), 0.5) for s in sids]); y = np.log(de / L)
pred = np.zeros(len(sids))
for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
    pred[te] = MODEL().fit(X[tr], y[tr]).predict(X[te])
for lo, hi in ((0.97, 1.05), (0.95, 1.08), (0.9, 1.15)):
    d = np.array([M.score(np.round(basepick[s] * np.clip(np.exp(pred[i]), lo, hi), 4), feats[s]["sc"]) - M.score(basepick[s], feats[s]["sc"]) for i, s in enumerate(sids)])
    isv = np.array([feats[s]["split"] == "val" for s in sids]); ty = np.array([feats[s]["type"] for s in sids])
    print(f"H1 clamp [{lo},{hi}]: CV599 d {d.mean():+.4f} +- {d.std(ddof=1)/np.sqrt(len(d)):.4f}; VAL d {d[isv].mean():+.4f} +- {d[isv].std(ddof=1)/10:.4f} | val per type " + " ".join(f"{M.TYPES[t]} {d[isv & (ty == t)].mean():+.3f}" for t in range(7) if (isv & (ty == t)).any()) + f" | CV R2 {1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum():.3f}", flush=True)
json.dump(dict(res=res, best=best), open(OUT / "mms_track.json", "w"), indent=1)
