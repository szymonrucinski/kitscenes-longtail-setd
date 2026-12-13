"""Build the frozen test plan and the task lists for the side and rear clips.

Writes to $KIT_ROOT/iter/wave1/:
  plan_frozen.jsonl      400-line test plan, used to write the text prompts
  tasks_wave1.txt        clip tasks (sid cam prompt steps), side and rear cameras only, no Night scenes
  tasks_prep_wave1.txt   unique (sid, cam) pairs for past-frame preparation
  manifest_seed0.txt     Wave 1 manifest, seed offset 0
  manifest_seed1.txt     Wave 1 manifest, seed offset 1
  wave1_plan_audit.json  speed-class checks and the GPU cost estimate
"""
import os
import hashlib
import importlib.util
import json
import sys
import warnings
from collections import Counter
from pathlib import Path
import numpy as np

R = Path(os.environ["KIT_ROOT"])
ITER = R / "iter"
W1 = ITER / "wave1"
W1.mkdir(parents=True, exist_ok=True)
VALIDATOR = Path(__file__).resolve().parent / "validate.py"


import emc_calibrated as EC  # noqa: E402
import mms as FM  # noqa: E402
import plan_pick as PK  # noqa: E402

import mms_official as MO  # noqa: E402

TYPES = {0: "Sel", 1: "Rain", 2: "Constr", 3: "Overt", 4: "Inters", 5: "Night", 6: "Snow"}
SIDES = ("front_left", "front_right", "rear_left", "rear_right")
SCALES_VALID = (1.4, 1.6, 1.8, 2.0, 2.5, 3.5)
OFF_EMC = {"S1b": 2.401 / 4.91}
REF_POINTS = {"expert_like": 10, "wrong_speed": 7, "neglect_instruction": 4, "off_road": 1, "crash": 0}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_chord_r2_fixed(P, past=None, c_first=0.65):
    """Exact uniform origin-ray chord u=(1..25)/25 with Case-1 floor c_first and strict d1<0 rollback sign fix.
    Fixes:
      (a) origin=True maintain-speed breaks (55-57/400 -> 20/400, below S1b's 31/400)
      (b) 0000082 rollback start-sign inversion & 0000196 180-deg reversal (0 inversions/reversals)
    Verified strict d1 < 0 on n=599: fixes 0000675 (d1=-0.01: 5.717->8.833, 0 extra zeros, zeros=1)
    with 0/400 diffs on test.
    """
    P = np.asarray(P, float)
    end = P[-1].copy()
    sign = 1.0
    if past is not None:
        past = np.asarray(past, float)
        d1 = float((past[-1] - past[-2])[0])
        if d1 < 0.0:
            sign = -1.0
    if sign * end[0] < c_first:
        if sign < 0 or sign * end[0] < 0:
            end = np.array([sign * max(abs(float(end[0])), c_first + 0.05), float(end[1])], dtype=float)
    n = len(P)
    u_orig = (np.arange(1, n + 1) / float(n))[:, None]
    T_unif = u_orig * end[None, :]
    if sign * T_unif[0, 0] >= c_first:
        T = np.round(T_unif, 4)
        T[-1] = np.round(end, 4)
        return T
    if sign * end[0] >= c_first:
        slope = float(end[1] / end[0]) if abs(end[0]) > 1e-6 else 0.0
        t0 = np.array([sign * c_first, sign * c_first * slope], dtype=float) if abs(slope) <= 0.58 else np.array([sign * c_first, float(P[0, 1])], dtype=float)
        u = np.linspace(0.0, 1.0, n)[:, None]
        T = np.round((1.0 - u) * t0 + u * end, 4)
        T[-1] = np.round(end, 4)
        return T
    t0 = np.array([sign * c_first, float(P[0, 1])], dtype=float)
    u = np.linspace(0.0, 1.0, n)[:, None]
    T = np.round((1.0 - u) * t0 + u * end, 4)
    T[-1] = np.round(end, 4)
    return T


def seg2_speeds(t, origin=False):
    pts = np.vstack([[0.0, 0.0], t]) if origin else t
    sl0 = slice(0, 16) if origin else slice(0, 15)
    sl1 = slice(15, 26) if origin else slice(14, 25)
    v0 = float(np.mean(np.linalg.norm(np.diff(pts[sl0], axis=0), axis=1)) / 0.2)
    v1 = float(np.mean(np.linalg.norm(np.diff(pts[sl1], axis=0), axis=1)) / 0.2)
    return v0, v1


def main():
    meta_test = FM.load(ITER / "meta/test_meta.jsonl")
    order = [sc["sid"] for sc in meta_test]
    ec_meta = EC.load_meta(str(ITER / "meta/test_meta.jsonl"))
    params = json.load(open(Path(__file__).resolve().parent / "params_allval.json"))
    flow = dict(np.load(ITER / "flows/test_base_videos_flow.npz"))
    past_flow = dict(np.load(ITER / "flows/test_past_flow.npz"))
    s1b = EC.load_jsonl_traj(str(ITER / "cal/base_trajectories.jsonl"))
    s2d = EC.load_jsonl_traj(str(ITER / "cal/s2d_trajectories.jsonl"))
    alpa_test = PK.load_alpa("test")

    M = {k: EC.precompute_models(flow, past_flow, ec_meta, params, speed_scale=k) for k in SCALES_VALID}
    r_s1b = {k: EC.evaluate_traj_map(s1b, M[k], ec_meta, by_type=False) for k in SCALES_VALID}

    base_unfixed = {}
    base_fixed = {}
    kept_s2d_sids = []
    for sc in meta_test:
        sid = sc["sid"]; past = sc["past"]
        cands, emms, bi, ovr_f, Kg, v1g, ws, refs = PK.l1_pick(alpa_test[sid], s1b[sid], past, sc["instruction"], w_v1=1.5, w_ws=0.30)
        em_s2d = float(sum(w * PK.mms_pair_ws(s2d[sid], rf, past, w_ws=0.30) for w, rf in zip(ws, refs)))
        cand_pool = [(cands[j], emms[j], False) for j in range(len(cands))]
        if not ovr_f and (emms[bi] - em_s2d <= 2.0):
            cand_pool.append((s2d[sid], em_s2d, True))
        best_T, best_val, best_is_s2d = cands[bi], -1e9, False
        for T_c, em_c, is_s2d in cand_pool:
            de = emms[bi] - em_c
            if (not is_s2d) and de > 1.2: continue
            cP = EC.traj_classes(T_c)
            sc18 = PK.fast_score_cP(cP, M[1.8]["C4"][sid][0], M[1.8]["C4"][sid][1], True)[0]
            sc35 = PK.fast_score_cP(cP, M[3.5]["C4"][sid][0], M[3.5]["C4"][sid][1], True)[0]
            val = 0.5 * (sc18 + sc35) * 4.0 - 0.12 * de + (0.08 if is_s2d else 0.0)
            if val > best_val + 1e-9:
                best_val, best_T, best_is_s2d = val, T_c, is_s2d
        base_unfixed[sid] = best_T
        if best_is_s2d:
            kept_s2d_sids.append(sid)
            if best_T[0, 0] * best_T[-1, 0] < 0:
                base_fixed[sid] = make_chord_r2_fixed(best_T, past, c_first=0.65)
            else:
                base_fixed[sid] = best_T
        else:
            base_fixed[sid] = make_chord_r2_fixed(best_T, past, c_first=0.65)

    plan_path = W1 / "plan_frozen.jsonl"
    with open(plan_path, "w") as f:
        for sid in order:
            f.write(json.dumps({"scenario_id": sid, "future_trajectory": np.asarray(base_fixed[sid], float).round(4).tolist()}) + "\n")
    plan_sha = sha256_file(plan_path)

    spec = importlib.util.spec_from_file_location("validate", str(VALIDATOR))
    OV = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(OV)
    val_errs = OV.validate_jsonl(str(plan_path), OV.expected_ids("test"))

    print("=" * 100)
    print("A. FROZEN PLAN INTEGRITY, BUG (a) & BUG (b) FIX VERIFICATION")
    print("=" * 100)
    print(f"  plan_frozen.jsonl : {plan_path} | n={len(order)} | sha256={plan_sha} | validate_jsonl_errs={len(val_errs)}")
    print(f"  S2d-keep scenes   : {len(kept_s2d_sids)}/400 (remaining {400-len(kept_s2d_sids)} use fixed uniform origin-ray chord c_first=0.65m)")

    def geom_stats(tmap):
        c_dec = c_acc = c_dec_f = c_acc_f = n_inv = 0
        torts, jerks, x0s = [], [], []
        for sid in order:
            t = tmap[sid]
            x0s.append(abs(float(t[0, 0])))
            torts.append(float(MO.compute_tortuosity(t)))
            jerks.append(float(MO.compute_average_jerk(t)))
            a_f = EC.classify_overall_acceleration(t[:15, 0], t[:15, 1])
            pts = np.vstack([[0.0, 0.0], t])
            a_t = EC.classify_overall_acceleration(pts[:16, 0], pts[:16, 1])
            if "decel" in a_f: c_dec_f += 1
            elif a_f != "maintain the current speed": c_acc_f += 1
            if "decel" in a_t: c_dec += 1
            elif a_t != "maintain the current speed": c_acc += 1
            if t[0, 0] * t[-1, 0] < 0 or (t[-1, 0] < -0.1 and abs(t[-1, 0]) < abs(t[0, 0]) - 1e-6):
                n_inv += 1
        return dict(
            non_maint_origT=c_dec + c_acc, dec_T=c_dec, acc_T=c_acc,
            non_maint_origF=c_dec_f + c_acc_f,
            sign_inv_rev=n_inv, min_x0=min(x0s), max_tort=max(torts),
            n_tort_gt106=sum(x > 1.06 for x in torts),
            med_jerk=float(np.median(jerks)), max_jerk=max(jerks),
            n_jerk_gt044=sum(x > 0.44 for x in jerks),
        )

    st_u = geom_stats(base_unfixed)
    st_f = geom_stats(base_fixed)
    print(f"  BEFORE fix (Base1_noL2 unfixed): origT non-maint={st_u['non_maint_origT']}/400 (dec={st_u['dec_T']},acc={st_u['acc_T']}), origF={st_u['non_maint_origF']}/400, sign_inv/rev={st_u['sign_inv_rev']}, min|x0|={st_u['min_x0']:.3f}, max_tort={st_u['max_tort']:.4f}, n_jerk>0.44={st_u['n_jerk_gt044']}")
    print(f"  AFTER  fix (plan_frozen.jsonl) : origT non-maint={st_f['non_maint_origT']}/400 (dec={st_f['dec_T']},acc={st_f['acc_T']}), origF={st_f['non_maint_origF']}/400, sign_inv/rev={st_f['sign_inv_rev']}, min|x0|={st_f['min_x0']:.3f}, max_tort={st_f['max_tort']:.4f}, n_jerk>0.44={st_f['n_jerk_gt044']}")
    for sid in ("0000082", "0000196", "0000268"):
        tu, tf = base_unfixed[sid], base_fixed[sid]
        print(f"    rollback {sid}: unfixed T0=({tu[0,0]:+.3f},{tu[0,1]:+.3f})->end=({tu[-1,0]:+.3f},{tu[-1,1]:+.3f}) | frozen T0=({tf[0,0]:+.3f},{tf[0,1]:+.3f})->end=({tf[-1,0]:+.3f},{tf[-1,1]:+.3f})")

    print("\n" + "=" * 100)
    print("B. PER-SCENARIO 0-3s / 3-5s SPEED-CLASS & VIDEO-VS-PLAN EMC PRESERVATION CHECK")
    print("=" * 100)
    dv0_f, dv1_f, dv0_t, dv1_t = [], [], [], []
    gate_ch = {k: 0 for k in SCALES_VALID}
    sp_gate_self_fail = 0
    for sid in order:
        u0f, u1f = seg2_speeds(base_unfixed[sid], origin=False)
        f0f, f1f = seg2_speeds(base_fixed[sid], origin=False)
        u0t, u1t = seg2_speeds(base_unfixed[sid], origin=True)
        f0t, f1t = seg2_speeds(base_fixed[sid], origin=True)
        dv0_f.append(abs(f0f - u0f)); dv1_f.append(abs(f1f - u1f))
        dv0_t.append(abs(f0t - u0t)); dv1_t.append(abs(f1t - u1t))
        g0 = (min(u0t, f0t) + 0.5) / (max(u0t, f0t) + 0.5)
        g1 = (min(u1t, f1t) + 0.5) / (max(u1t, f1t) + 0.5)
        if g0 < 0.5 or g1 < 0.5:
            sp_gate_self_fail += 1
        cU = EC.traj_classes(base_unfixed[sid]); cF = EC.traj_classes(base_fixed[sid])
        for k in SCALES_VALID:
            gu = PK.fast_score_cP(cU, M[k]["C4"][sid][0], M[k]["C4"][sid][1], True)[1]
            gf = PK.fast_score_cP(cF, M[k]["C4"][sid][0], M[k]["C4"][sid][1], True)[1]
            if abs(gu - gf) > 1e-6:
                gate_ch[k] += 1

    print(f"  Plan-vs-plan self speed-gate fails (0-3s / 3-5s): {sp_gate_self_fail}/400")
    print(f"  |dv_seg0| / |dv_seg1| (origin=True) : med={np.median(dv0_t):.4f}/{np.median(dv1_t):.4f} m/s, p95={np.percentile(dv0_t,95):.4f}/{np.percentile(dv1_t,95):.4f} m/s, max={max(dv0_t):.4f}/{max(dv1_t):.4f} m/s")
    print(f"  |dv_seg0| / |dv_seg1| (origin=False): med={np.median(dv0_f):.4f}/{np.median(dv1_f):.4f} m/s, p95={np.percentile(dv0_f,95):.4f}/{np.percentile(dv1_f,95):.4f} m/s")
    print(f"  Scenarios with any S1b video-vs-plan speed-gate change: " + ", ".join(f"k={k}:{gate_ch[k]}/400" for k in SCALES_VALID))

    def eval_6k(tmap):
        out = {}; cPs = {s: EC.traj_classes(tmap[s]) for s in order}
        for k in SCALES_VALID:
            c4 = np.mean([PK.fast_score_cP(cPs[s], M[k]["C4"][s][0], M[k]["C4"][s][1], True)[0] for s in order])
            c1 = np.mean([PK.fast_score_cP(cPs[s], M[k]["C1"][s][0], (True, True), False)[0] for s in order])
            out[k] = 0.5 * (c4 / r_s1b[k]["raw_C4"] + c1 / r_s1b[k]["raw_C1"]) * OFF_EMC["S1b"]
        return out

    eu = eval_6k(base_unfixed); ef = eval_6k(base_fixed)
    print("  S1b-anchored EMC BEFORE vs AFTER fix:")
    for k in SCALES_VALID:
        print(f"    k={k}: before={eu[k]:.4f} -> after={ef[k]:.4f} (delta={ef[k]-eu[k]:+.4f})")

    print("\n" + "=" * 100)
    print("C. WAVE-1 DAYLIGHT TASK LIST (OPT1_NoNight_ZeroFront, 0 fronts, 0 Night, Rain/Snow v3m 20s)")
    print("=" * 100)
    tasks = []
    scen_tiers = {}
    overspeed_both_segs = []
    partial_under = []
    for sid in order:
        m = ec_meta[sid]; tcode = int(m["scenario_type"].split()[0]); tk = TYPES[tcode]
        if tcode == 5:
            continue
        past = np.asarray(m["trajectory"]["past"], float)
        vp = float(np.linalg.norm(np.diff(past, axis=0), axis=1).mean() / 0.2)
        t = base_fixed[sid]
        v_plan = float(np.linalg.norm(np.diff(np.vstack([[0, 0], t]), axis=0), axis=1).mean() / 0.2)
        cP = EC.traj_classes(t)
        s4, g18 = PK.fast_score_cP(cP, M[1.8]["C4"][sid][0], M[1.8]["C4"][sid][1], True)
        cR4, frk, _ = M[1.8]["C4"][sid]
        s4_f = PK.fast_score_cP(cP, cR4, (True, True), True)[0]
        cR4_s = [(cR4[ci][0], cP[ci][1]) for ci in range(4)]
        s4_s = PK.fast_score_cP(cP, cR4_s, frk, True)[0]
        s4_sf = PK.fast_score_cP(cP, cR4_s, (True, True), True)[0]
        d_fr4 = max(0.0, s4_f - s4)
        d_sf_extra = max(0.0, s4_sf - s4_s)
        f = EC.extract_features(flow, sid, past_flow, past)
        rf, _, _ = EC.reconstruct_motion(f, params, EC.DEFAULT_SMOOTH_WIN, 1.8, "front", (0, 1, 2, 3))
        rr, _, _ = EC.reconstruct_motion(f, params, EC.DEFAULT_SMOOTH_WIN, 1.8, "rear", (0, 1, 2, 3))
        _, _, sf, _ = EC.scenario_score(t, EC.traj_classes(rf), [True, True], fr_gate=False)
        _, _, sr, _ = EC.scenario_score(t, EC.traj_classes(rr), [True, True], fr_gate=False)
        if d_fr4 > 1e-6 or d_sf_extra > 1e-6:
            if sf > sr + 0.05: culp = "rear_bad"
            elif sr > sf + 0.05: culp = "front_bad"
            elif sf >= 0.5 and sr >= 0.5: culp = "sign_noise"
            else: culp = "both_bad"
        else:
            culp = "none"

        pv = "v3m" if tcode in (1, 6) else "v2"
        steps = 20 if tcode in (1, 6) else 15

        if vp >= 1.5 and v_plan >= 2.5 and g18 < 0.99:
            u0, u1 = M[1.4]["C4"][sid][0][0][1]
            u0_1x, u1_1x = u0 / 1.4, u1 / 1.4
            p0, p1 = seg2_speeds(t, origin=True)
            if u0_1x >= 0.95 * p0 and u1_1x >= 0.95 * p1:
                overspeed_both_segs.append((sid, tk, round(u0_1x/max(p0,0.1), 2), round(u1_1x/max(p1,0.1), 2), culp))
            elif u0_1x >= 0.95 * p0 or u1_1x >= 0.95 * p1:
                partial_under.append((sid, tk, round(u0_1x/max(p0,0.1), 2), round(u1_1x/max(p1,0.1), 2), culp))
            cams = list(SIDES) + ["rear"] if culp in ("rear_bad", "sign_noise") else list(SIDES)
            tier = "P0-S4R" if "rear" in cams else "P0-S4"
            scen_tiers[sid] = (tier, tk, cams)
            for c in cams:
                tasks.append((sid, c, pv, steps, tier, tk))
        elif g18 >= 0.99 and culp in ("rear_bad", "sign_noise") and d_fr4 >= 0.05:
            scen_tiers[sid] = ("P1-R1", tk, ["rear"])
            tasks.append((sid, "rear", pv, steps, "P1-R1", tk))

    print(f"  Daylight moving speed-fail diagnostic: both-segs-overspeed={len(overspeed_both_segs)}, one-seg-overspeed={len(partial_under)}")
    if overspeed_both_segs:
        print(f"    both-segs-overspeed sample: {overspeed_both_segs[:8]}")

    by_type_sc = Counter(tk for _, tk, _ in scen_tiers.values())
    by_type_cl = Counter(tk for _, _, _, _, _, tk in tasks)
    by_cam_cl = Counter(c for _, c, _, _, _, _ in tasks)
    by_tier_sc = Counter(tr for tr, _, _ in scen_tiers.values())
    o15 = sum(1 for _, _, _, st, _, _ in tasks if st == 15)
    o20 = sum(1 for _, _, _, st, _, _ in tasks if st == 20)
    assert all(c != "front" for _, c, _, _, _, _ in tasks), "FRONT CLIP LEAKED!"
    assert all(tk != "Night" for _, _, _, _, _, tk in tasks), "NIGHT SCENE LEAKED!"

    cm = PK.cost_model(0, o15, o20, n_seeds=2, retry_frac=0.0, n_gpus=4, contingency=1.20)
    print(f"  TOTAL WAVE-1 DAYLIGHT: scenes={len(scen_tiers)} | unique clips={len(tasks)} (x2 seeds = {2*len(tasks)} clip-gens)")
    print(f"    By tier   : {dict(by_tier_sc)}")
    print(f"    By type sc: {dict(by_type_sc)}")
    print(f"    By type cl: {dict(by_type_cl)}")
    print(f"    By camera : {dict(by_cam_cl)} (front=0 GUARANTEED)")
    print(f"    By steps  : 15s(v2)={o15}, 20s(v3m Rain/Snow)={o20}")
    print(f"    Cost model: Raw={cm['raw_h100h']} H100-h | +20%={cm['buf_h100h']} H100-h | Wall@4xH100={cm['wall_h_4gpu']}h")

    with open(W1 / "tasks_wave1.txt", "w") as f:
        for sid, c, pv, st, tier, tk in tasks:
            f.write(f"{sid} {c} {pv} {st} {tier} {tk}\n")
    with open(W1 / "tasks_prep_wave1.txt", "w") as f:
        for sid, c, *_ in tasks:
            f.write(f"{sid} {c}\n")
    for s_off in (0, 1):
        with open(W1 / f"manifest_seed{s_off}.txt", "w") as f:
            for sid, c, pv, st, tier, tk in tasks:
                f.write(f"H21c_s{s_off} {sid} {c} {pv} {st} 9 1 {s_off} frozen\n")

    audit = dict(
        plan_path=str(plan_path), plan_sha256=plan_sha, validate_jsonl_errs=len(val_errs),
        n_s2d_keep=len(kept_s2d_sids), geom_before=st_u, geom_after=st_f,
        speed_gate_self_fails=sp_gate_self_fail,
        s1b_gate_changes_by_k={str(k): gate_ch[k] for k in SCALES_VALID},
        emc_before={str(k): round(eu[k], 4) for k in SCALES_VALID},
        emc_after={str(k): round(ef[k], 4) for k in SCALES_VALID},
        n_scenes=len(scen_tiers), n_clips=len(tasks), n_clip_gens_bo2=2 * len(tasks),
        by_tier_sc=dict(by_tier_sc), by_type_sc=dict(by_type_sc),
        by_type_cl=dict(by_type_cl), by_cam_cl=dict(by_cam_cl),
        o15=o15, o20=o20, cost_model=cm,
        tasks_sha256=sha256_file(W1 / "tasks_wave1.txt"),
    )
    (W1 / "wave1_plan_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"  tasks_wave1.txt sha256 = {audit['tasks_sha256']}")


if __name__ == "__main__":
    main()
