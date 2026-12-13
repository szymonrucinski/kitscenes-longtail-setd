"""Build the first package: pick one clip per (scenario, camera) from candidate dirs and write the zip and trajectory jsonl.

Every candidate must pass the scene, continuity, cut and motion gates. Among passing candidates the higher
PQ wins. Trajectories come from --plan with the first-point guard, or constant velocity without it.
"""
import argparse, json, sys, zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import encode  # noqa: E402
from mms import case1_guard  # noqa: E402

CAMERAS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
TYPES = ("Sel", "Rain", "Constr", "Overt", "Inters", "Night", "Snow")
STATIC_RISK = 1.2


def jl(p):
    return {(r["scenario_id"], r["camera"]): r for r in map(json.loads, open(p))} if Path(p).exists() else {}


def path_len(p):
    return float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], np.asarray(p, float)]), axis=0), axis=1).sum())


def v_past(past):
    """Mean speed over the past window."""
    past = np.asarray(past, float)
    return float(np.linalg.norm(np.diff(past, axis=0), axis=1).sum() / (0.2 * (len(past) - 1)))


def no_stand(plan):
    """A plan that ends < 2 m ahead or behind the car is a 2 m straight creep."""
    plan = np.asarray(plan, float)
    if np.linalg.norm(plan[-1]) < 2.0 or plan[-1, 0] < 0.0:
        return np.outer(np.arange(1, 26) / 25 * 2.0, [1.0, 0.0])
    return plan


def default_plan(past):
    past = np.asarray(past, float)
    return no_stand(np.outer(np.arange(1, 26) * 0.2, (past[-1] - past[-2]) / 0.2))


def sharpen_log(cand_dir):
    """{(sid, cam): sharpen} from the generation logs next to the config dir."""
    out = {}
    for f in cand_dir.parent.glob("timing_shard*.jsonl"):
        for r in map(json.loads, open(f)):
            if r.get("config") == cand_dir.name:
                out[(r["sid"], r["cam"])] = r.get("sharpen")
    return out


def gate(ck, ss, cam, G, band):
    """(ok, static_risk, reason)."""
    if ck is None or ss is None or "error" in ck:
        return False, False, "missing gate rows"
    t = G["per_cam"][cam]
    if ss["sim_t1"] < t["sim_t1_lo"] or ss["sim_t5"] < t["sim_t5_lo"]:
        return False, False, "scene"
    if "cont0" not in ck or ck["cont0"] > t["cont0_hi"]:
        return False, False, "continuity"
    if ck["cut_ratio"] > t["cut_hi"]:
        return False, False, "cut"
    mad = ck["mad_mean"]
    if band is not None:
        b = G["band"]
        ok = b["lo"] <= mad / band <= b["hi"] and mad <= t["mad_hi"]
    else:
        ok = STATIC_RISK <= mad <= t["mad_hi"]
    return ok, mad < STATIC_RISK, "" if ok else "motion"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True); ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--ids", default="all")
    ap.add_argument("--gates", required=True, help="gate thresholds json, per camera")
    ap.add_argument("--past-checks", required=True, help="clipchecks.jsonl of the real past windows at CRF 23")
    ap.add_argument("--caps", required=True); ap.add_argument("--flag-caps", nargs="*", default=[])
    ap.add_argument("--plan", help="unguarded plan jsonl (plans/*_plan.jsonl)")
    ap.add_argument("--require-sharpen", type=float, default=0.3, help="only clips whose generation log says this amount")
    a = ap.parse_args()
    meta = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(a.meta)}
    stype = {sid: TYPES[int(m["scenario_type"].split()[0])] for sid, m in meta.items()}
    G = json.load(open(a.gates)); caps = json.load(open(a.caps)); flag_caps = [json.load(open(f)) for f in a.flag_caps]
    past_ck = jl(a.past_checks)
    sids = sorted(meta) if a.ids == "all" else sorted(l.strip() for l in open(a.ids) if l.strip())
    plans = {}
    if a.plan:
        plans = {json.loads(l)["scenario_id"]: np.asarray(json.loads(l)["future_trajectory"], float) for l in open(a.plan)}
    for sid in sids:
        plans.setdefault(sid, default_plan(meta[sid]["trajectory"]["past"]))
    cands = [dict(dir=d, p1=jl(d / "pq_1fps.jsonl"), pa=jl(d / "pq_all.jsonl"), ck=jl(d / "clipchecks.jsonl"),
                  ss=jl(d / "scenesim.jsonl"), sh=sharpen_log(d)) for d in map(Path, a.cands)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel, no_ok, missing, unverified, reasons = {}, [], [], [], {}
    for sid in sids:
        vp, vplan = v_past(meta[sid]["trajectory"]["past"]), path_len(plans[sid]) / 5.0
        creep = path_len(plans[sid]) <= 2.05
        for cam in CAMERAS:
            k, best = (sid, cam), None
            band = None
            if vp >= G["band"]["stand"] and not creep and k in past_ck:
                b = G["band"]
                band = past_ck[k]["mad_mean"] * b["factor"] * ((vplan + 0.5) / (vp + 0.5)) ** b["slope"]
            for pref, c in enumerate(cands):
                f = c["dir"] / sid / f"{cam}.mp4"
                if not f.exists() or k not in c["p1"] or k not in c["pa"]:
                    continue
                if a.require_sharpen is not None and c["sh"].get(k) != a.require_sharpen:
                    unverified.append(f"{c['dir'].name}/{sid}/{cam}")
                    continue
                p1, pa = c["p1"][k]["pq_raw"], c["pa"][k]["pq_raw"]
                ok, risk, why = gate(c["ck"].get(k), c["ss"].get(k), cam, G, band)
                tc = f"{stype[sid]}|{cam}"
                norm = min(p1 / caps["1fps"][tc], pa / caps["all"][tc])
                at_cap = norm >= 1.0
                key = (ok, not risk, at_cap, -pref if at_cap else 0, norm)
                if best is None or key > best[0]:
                    best = (key, f, c["dir"].name, why, p1, pa)
            if best is None:
                missing.append(f"{sid}/{cam}")
                continue
            (ok, safe, at_cap, _, norm), f, cfg, why, p1, pa = best
            tc = f"{stype[sid]}|{cam}"
            flag = any(p1 < fc["1fps"][tc] or pa < fc["all"][tc] for fc in flag_caps)
            sel[f"{sid}/{cam}"] = dict(file=str(f), config=cfg, ok=ok, static_risk=not safe, at_cap=at_cap,
                                       below_flag_caps=flag, band=band is not None, score=round(100 * min(1.0, norm), 3), why=why,
                                       p1=round(p1, 3), pa=round(pa, 3))
            if not ok:
                no_ok.append(f"{sid}/{cam}"); reasons[why] = reasons.get(why, 0) + 1
    sizes = {tuple(k.split("/")): {encode.CRF: Path(s["file"]).stat().st_size} for k, s in sel.items()}
    pick, total = encode.fit_zip(sizes)
    assert all(c == encode.CRF for c in pick.values()), "fit_zip moved clips to another CRF rung: encode those files first"
    with zipfile.ZipFile(out / "videos.zip", "w", compression=zipfile.ZIP_STORED) as z:
        for name, s in sorted(sel.items()):
            z.write(s["file"], f"{name}.mp4")
    with open(out / "trajectories.jsonl", "w") as fo:
        for sid in sids:
            sc = {"past": np.asarray(meta[sid]["trajectory"]["past"], float)}
            fo.write(json.dumps({"scenario_id": sid, "future_trajectory": case1_guard(plans[sid], sc).round(4).tolist()}) + "\n")
    reseed = sorted(k for k, v in sel.items() if not v["ok"] or v["static_risk"] or not v["at_cap"] or v["below_flag_caps"])
    json.dump(dict(selected=sel, no_ok=no_ok, no_ok_reasons=reasons, reseed=reseed, missing=missing,
                   unverified_sharpen=unverified, zip_bytes=total,
                   by_config={c["dir"].name: sum(1 for s in sel.values() if s["config"] == c["dir"].name) for c in cands}),
              open(out / "selection.json", "w"), indent=1)
    print(f"selected {len(sel)} clips; not OK {len(no_ok)} {reasons}; static risk {sum(v['static_risk'] for v in sel.values())}; "
          f"below primary cap {sum(not v['at_cap'] for v in sel.values())}; reseed list {len(reseed)}; missing {len(missing)}; "
          f"unverified sharpen {len(unverified)}; zip {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
