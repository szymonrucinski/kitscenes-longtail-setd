"""Trajectory pick by weighted expected MMS, and the GPU cost model used to size the waves."""


import glob
import json
import math
import os
from pathlib import Path

import numpy as np

import emc
import emc_calibrated as EC
import mms_official as MO
import straighten as SB


R = Path(os.environ["KIT_ROOT"])
ITER = R / "iter"
DT = 0.2
MAINTAIN = "maintain the current speed"


def fast_score_cP(cP, cR, fr_ok=(True, True), fr_gate=True):
    tot = 0.0; g_pass = 0
    for ci in range(4):
        cp_cls, cp_spd = cP[ci]; cr_cls, cr_spd = cR[ci]
        for sj in range(2):
            va, vb = cp_spd[sj], cr_spd[sj]
            if (min(va, vb) + 0.5) / (max(va, vb) + 0.5) < 0.5: continue
            g_pass += 1
            if cp_cls[sj][1] == cr_cls[sj][1]: tot += 1.0
            if (not fr_gate or fr_ok[sj]) and (cp_cls[sj][0] == cr_cls[sj][0]): tot += 1.0
    return tot / 16.0, g_pass / 8.0


def load_alpa(split):
    out = {}
    for p in sorted((ITER / "alpa").glob(f"alpa_{split}_*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if r.get("arm", "nav") == "nav":
                out[r["scenario_id"]] = np.asarray(r["samples"], float)
    return out


def make_exact_origin_chord(end, past, min_x=0.76):
    end = np.asarray(end, float); dp = past[-1] - past[-2]
    sign = -1.0 if dp[0] < 0 else 1.0
    u_full = np.arange(1, 26, dtype=float) / 25.0
    T = u_full[:, None] * end[None, :]
    if sign * T[0, 0] < min_x:
        if sign * end[0] > 2.0 and abs(end[1] / end[0]) <= 0.58:
            t0 = np.array([min_x * sign, min_x * sign * (end[1] / end[0])], dtype=float)
        else:
            n_dp = float(np.linalg.norm(dp))
            t0 = (dp / n_dp) * min_x if n_dp > 0.05 else np.array([min_x * sign, T[0, 1]], dtype=float)
        u = np.linspace(0.0, 1.0, 25)[:, None]
        T = (1.0 - u) * t0[None, :] + u * end[None, :]
    T = np.round(T, 4); T[-1] = np.round(end, 4)
    return T


def mms_pair_ws(cand, ref, past, w_ws=0.30, ws_mult=2.5):
    disp = past[-1, :2] - past[-2, :2]
    tlon, tlat = MO.scale_thresholds(float(disp[0] / DT), float(disp[1] / DT))
    theta = MO._endpoint_heading(ref)
    c, s = np.cos(theta), np.sin(theta)
    diff = cand[-1] - ref[-1]
    dlon = abs(c * diff[0] + s * diff[1]); dlat = abs(-s * diff[0] + c * diff[1])
    lat_sc = max(0.0, 1.0 - (dlat - tlat) / tlat) if dlat > tlat else 1.0
    lon_sc = max(0.0, 1.0 - (dlon - tlon) / tlon) if dlon > tlon else 1.0
    sim = min(lat_sc, lon_sc)
    base = max(10.0 * sim, 3.5) if sim >= 0.4 else 3.5
    if w_ws > 0.0:
        lon_ws = max(0.0, 1.0 - (dlon - ws_mult * tlon) / (ws_mult * tlon)) if dlon > ws_mult * tlon else 1.0
        ws_val = max(7.0 * min(lat_sc, lon_ws), 3.5)
        return (1.0 - w_ws) * base + w_ws * max(base, ws_val)
    return base


def l1_pick(K, v1, past, ins, w_v1=1.5, w_ws=0.30):
    vp_kmh = float(np.mean(np.linalg.norm(np.diff(past[-6:], axis=0), axis=1)) / DT) * 3.6
    ovr_f = SB.is_overtake_right(ins) and vp_kmh >= 60.0
    v1g = EC.guard_rollback(v1, past)
    Kg = np.stack([EC.guard_rollback(k, past) for k in K])
    med = np.median(Kg[:, -1], axis=0)
    sign = -1.0 if (past[-1] - past[-2])[0] < 0 else 1.0
    keep = [i for i in range(len(Kg)) if not ("u-turn" not in ins.lower() and sign * med[0] > 1.0 and sign * Kg[i, -1, 0] < -0.5)]
    if not keep: keep = list(range(len(Kg)))
    Kg_use = Kg[keep]; refs = list(Kg_use) + [v1g]
    ws = np.array([1.0] * len(Kg_use) + [w_v1], float); ws /= ws.sum()
    cands_xy = [r[-1] for r in refs] + [Kg_use[:, -1].mean(0)]
    if len(Kg_use) >= 4:
        m2 = np.median(Kg_use[:, -1], axis=0)
        idx6 = np.argsort(np.linalg.norm(Kg_use[:, -1] - m2, axis=1))[:max(1, int(0.75 * len(Kg_use)))]
        cands_xy.append(Kg_use[idx6, -1].mean(0)); cands_xy.append(m2)
    cands = [make_exact_origin_chord(xy, past) for xy in cands_xy]
    emms = np.array([sum(w * mms_pair_ws(cd, rf, past, w_ws=w_ws) for w, rf in zip(ws, refs)) for cd in cands])
    bi = len(Kg_use) if ovr_f else int(np.argmax(emms))
    return cands, emms, bi, ovr_f, Kg, v1g, ws, refs


CUTS = [(o, ts) for o in (False, True) for ts in (3.0, 3.2)]


def load_traj(p):
    rows = [json.loads(l) for l in open(p)]
    return rows, {r["scenario_id"]: np.asarray(r["future_trajectory"], float) for r in rows}


def classify_steer_safe(x, y, dt=0.2):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3:
        return "steering straight"
    if np.linalg.norm([x[1] - x[0], y[1] - y[0]]) <= 1e-12:
        return "steer straight"
    return emc.classify_steering_by_lateral_offset(x, y, dt)


def traj_classes(traj):
    out = []
    with np.errstate(all="ignore"):
        for origin, ts in CUTS:
            p = np.vstack([[0.0, 0.0], traj]) if origin else traj
            i = int(round(ts / DT)) - 1 + origin
            segs = (p[: i + 1], p[i:])
            cls = [(classify_steer_safe(s[:, 0], s[:, 1]), emc.classify_overall_acceleration(s[:, 0], s[:, 1])) for s in segs]
            spd = [float(np.linalg.norm(np.diff(s, axis=0), axis=1).mean() / DT) for s in segs]
            out.append((cls, spd))
    return out


def make_origin_ray_clean(P, past, c_first=0.65):
    """Exact uniform origin-ray chord u=(1..25)/25 with strict d1<0 Case-1 safety (0 extra Case-1 zeros on n=599 & test)."""
    P = np.asarray(P, float)
    end = P[-1].copy()
    d1 = float((past[-1] - past[-2])[0])
    sign = -1.0 if d1 < 0.0 else 1.0
    if sign * end[0] < c_first and (sign < 0 and end[0] < 0):
        end = np.array([sign * max(abs(float(end[0])), c_first + 0.05), float(end[1])], dtype=float)
    n = len(P)
    u_orig = (np.arange(1, n + 1) / float(n))[:, None]
    T_unif = u_orig * end[None, :]
    if sign * T_unif[0, 0] >= c_first:
        T = np.round(T_unif, 4); T[-1] = np.round(end, 4); return T
    if sign * end[0] >= c_first:
        slope = float(end[1] / end[0]) if abs(end[0]) > 1e-6 else 0.0
        t0 = np.array([sign * c_first, sign * c_first * slope], dtype=float) if abs(slope) <= 0.58 else np.array([sign * c_first, float(P[0, 1])], dtype=float)
    else:
        t0 = np.array([sign * c_first, float(P[0, 1])], dtype=float)
    u = np.linspace(0.0, 1.0, n)[:, None]
    T = np.round((1.0 - u) * t0 + u * end, 4); T[-1] = np.round(end, 4); return T


def load_alpa_full(split, arm="nav"):
    out = {}
    for p in sorted(glob.glob(f"{R}/data/alpa/alpa_{split}_shard*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if r.get("arm", "nav") == arm:
                out[r["scenario_id"]] = (np.asarray(r["samples"], float), list(r.get("cot", [])))
    return out


def fix_t1_geo5_ray(traj, past, c_first=0.65):
    P = make_origin_ray_clean(traj, past, c_first=c_first)
    cP = traj_classes(P)
    if any(cP[ci][0][sj][1] != MAINTAIN for ci in (2, 3) for sj in (0, 1)):
        end = P[-1].copy()
        L = float(np.linalg.norm(end))
        d1 = float((past[-1] - past[-2])[0])
        sign = -1.0 if d1 < 0.0 else 1.0
        step = L / 25.0
        if step > c_first + 0.02 and sign * (end[0] / 25.0) < c_first and sign * end[0] >= step:
            t0 = np.array([sign * step, float(P[0, 1])], dtype=float)
            u = np.linspace(0.0, 1.0, len(P))[:, None]
            P = np.round((1.0 - u) * t0 + u * end, 4)
            P[-1] = np.round(end, 4)
    return P


SEC_FRONT_30 = 59.63


SEC_OTHER_15 = 31.92


SEC_OTHER_20 = 42.56


SEC_PREP_CLIP = 2.65


SEC_PQ_CLIP = 2.63


SEC_FLOW_CLIP = 0.87


SEC_LOAD_SHARD = 105.0




def cost_model(n_front, n_other_15, n_other_20, n_seeds=1, retry_frac=0.0, n_gpus=4, contingency=1.20):
    n_clips = n_front + n_other_15 + n_other_20
    eff_seeds = n_seeds + retry_frac
    wan_s = eff_seeds * (n_front * SEC_FRONT_30 + n_other_15 * SEC_OTHER_15 + n_other_20 * SEC_OTHER_20)
    prep_s = n_clips * SEC_PREP_CLIP
    score_s = eff_seeds * n_clips * (SEC_PQ_CLIP + SEC_FLOW_CLIP)
    n_launches = int(math.ceil(eff_seeds))
    load_s = n_launches * n_gpus * SEC_LOAD_SHARD
    raw_h100h = (wan_s + prep_s + score_s + load_s) / 3600.0
    buf_h100h = raw_h100h * contingency
    return dict(
        n_clips=n_clips, n_front=n_front, n_other=n_other_15 + n_other_20,
        eff_seeds=round(eff_seeds, 2),
        wan_h100h=round(wan_s / 3600.0, 2),
        aux_h100h=round((prep_s + score_s + load_s) / 3600.0, 2),
        raw_h100h=round(raw_h100h, 2), buf_h100h=round(buf_h100h, 2),
        wall_h_4gpu=round(buf_h100h / float(n_gpus), 2),
    )
