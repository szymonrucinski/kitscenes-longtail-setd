"""Local EMC proxy: ego motion read from 6-camera flow grids, matched against a planned trajectory.

Follows the challenge metric text: yaw from front and rear, speed from the 4 side cameras, segments 0-3 s
and 3-5 s, SRAC steering and acceleration classes, and a class counts only if
(min(va, vb) + 0.5) / (max(va, vb) + 0.5) >= 0.5. The two SRAC classifiers are copied from the dataset card.
The official flow method is not public, so this proxy is calibrated on real val videos.

Trajectory frame: x forward, y left. 25 points at t = 0.2 .. 5.0 s.
Flow grids from flowstats.py: (24, 2, 8, 12) per video.

  python emc.py fit  --flows NPZ --meta val.jsonl --out params.json
  python emc.py eval --flows NPZ --params params.json --plans PLANS.jsonl [--shuffle]
"""
import argparse, json

import numpy as np

SIDES = ("front_left", "front_right", "rear_left", "rear_right")
DT = 0.2


def classify_overall_acceleration(x, y, dt=0.2):
    vx = np.diff(x) / dt
    vy = np.diff(y) / dt
    speed = np.sqrt(vx**2 + vy**2)
    acc = np.diff(speed) / dt
    mean_acc = np.mean(acc)
    abs_acc = abs(mean_acc)
    avg_speed_kmh = np.mean(speed) * 3.6
    if avg_speed_kmh > 60:
        keep_thresh = 1.2
        slight_thresh = 5.0
    else:
        keep_thresh = 0.6
        slight_thresh = 2.5
    if -keep_thresh <= mean_acc <= keep_thresh:
        return "maintain the current speed"
    elif mean_acc > keep_thresh:
        if abs_acc < slight_thresh:
            return "accelerate slightly"
        else:
            return "accelerate strongly"
    else:
        if abs_acc < slight_thresh:
            return "decelerate slightly"
        else:
            return "decelerate strongly"


def classify_steering_by_lateral_offset(x, y, dt=0.2):
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) < 3:
        return "steering straight"
    direction = np.array([x[1] - x[0], y[1] - y[0]])
    direction_unit = direction / np.linalg.norm(direction)
    trajectory_length = np.sqrt((x[-1] - x[0])**2 + (y[-1] - y[0])**2)
    extrapolated_end = np.array([x[0], y[0]]) + direction_unit * trajectory_length
    offset_vector = np.array([x[-1] - extrapolated_end[0], y[-1] - extrapolated_end[1]])
    normal = np.array([-direction_unit[1], direction_unit[0]])
    lateral_offset = np.dot(offset_vector, normal)
    vx = np.diff(x) / dt
    vy = np.diff(y) / dt
    avg_speed_kmh = np.mean(np.sqrt(vx**2 + vy**2)) * 3.6
    if avg_speed_kmh > 60:
        slight_thresh = 0.2
        strong_thresh = 0.6
    else:
        slight_thresh = 0.5
        strong_thresh = 1.5
    abs_offset = abs(lateral_offset)
    if abs_offset < slight_thresh:
        return "steer straight"
    elif abs_offset < strong_thresh:
        return "steer slightly to the left" if lateral_offset > 0 else "steer slightly to the right"
    else:
        return "steer to the left" if lateral_offset > 0 else "steer to the right"


SEGMENTS = (slice(0, 15), slice(14, 25))


def seg_speed(t):
    return float(np.mean(np.linalg.norm(np.diff(t, axis=0), axis=1)) / DT)


def matches(planned, recovered):
    """Number of matching classes (0..4) between two (25, 2) trajectories."""
    n = 0
    for sl in SEGMENTS:
        a, b = planned[sl], recovered[sl]
        va, vb = seg_speed(a), seg_speed(b)
        if (min(va, vb) + 0.5) / (max(va, vb) + 0.5) < 0.5:
            continue
        safe = lambda t: t if np.linalg.norm(t[1] - t[0]) > 1e-6 else t + np.array([[0, 0]] + [[1e-3 * i, 0] for i in range(1, len(t))])
        n += classify_overall_acceleration(*a.T) == classify_overall_acceleration(*b.T)
        n += classify_steering_by_lateral_offset(*safe(a).T) == classify_steering_by_lateral_offset(*safe(b).T)
    return n


def yaw_feature(g):
    """Uniform horizontal shift in the middle rows (rotation signal); (n_pairs,)."""
    return np.median(g[:, 0, 2:6, :], axis=(1, 2))


def speed_feature(g, yaw_shift):
    """Road-region horizontal flow magnitude after removing the rotation shift; (n_pairs,)."""
    return np.median(np.abs(g[:, 0, 5:8, :] - yaw_shift[:, None, None]), axis=(1, 2))


def mag_feature(g):
    """Mean flow magnitude over the whole frame; depth-dependent, so it is scaled per scene."""
    return np.hypot(g[:, 0], g[:, 1]).mean(axis=(1, 2))


def features(flows, sid, past_flows=None, past_traj=None):
    def get(c, src=flows):
        return src.get(f"{sid}/{c}") if src is not None else None
    fr, re = get("front"), get("rear")
    if fr is None or re is None or any(get(c) is None for c in SIDES):
        return None
    yf, yr = yaw_feature(fr), yaw_feature(re)
    ys = (yf + yr) / 2
    sp = np.stack([speed_feature(get(c), ys) for c in SIDES])
    mag = np.stack([mag_feature(get(c)) for c in SIDES])
    scene_k = None
    if past_traj is not None and all(get(c, past_flows) is not None for c in SIDES):
        vp = np.linalg.norm(np.diff(np.asarray(past_traj, float), axis=0), axis=1) / DT
        ks = []
        for c in SIDES:
            fp = mag_feature(get(c, past_flows))[-len(vp):]
            ok = vp[-len(fp):] > 1.0
            ks.append(float(fp[ok] @ vp[-len(fp):][ok] / (fp[ok] @ fp[ok])) if ok.sum() >= 3 and fp[ok].any() else np.nan)
        scene_k = np.array(ks)
    return dict(yaw_front=yf, yaw_rear=yr, speed=sp, mag=mag, scene_k=scene_k)


def gt_motion(traj):
    """Speed per flow pair (24: 0.2->0.4 ... 4.8->5.0 s) and yaw change per pair 1..23 (23 values)."""
    d = np.diff(traj, axis=0)
    v = np.linalg.norm(d, axis=1) / DT
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return v, np.diff(h)


def reconstruct(f, p):
    yaw = p["yaw_a"] * (f["yaw_front"] + f["yaw_rear"]) / 2
    if f.get("scene_k") is not None and np.isfinite(f["scene_k"]).sum() >= 2:
        k = f["scene_k"]; m = np.isfinite(k)
        v = np.median(k[m][:, None] * f["mag"][m], axis=0)
    else:
        v = np.median(np.array(p["speed_k"])[:, None] * f["speed"], axis=0)
    v = np.concatenate([[v[0]], v]); yaw = np.concatenate([[yaw[0]], yaw])
    psi = np.cumsum(yaw)
    step = np.stack([np.cos(psi), np.sin(psi)], 1) * (v * DT)[:, None]
    return np.cumsum(step, axis=0)


def cmd_fit(a):
    flows = dict(np.load(a.flows))
    meta = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(a.meta)}
    Y, X, S = [], [], {c: ([], []) for c in SIDES}
    for sid, m in meta.items():
        f = features(flows, sid)
        e = np.asarray(m["trajectory"]["expert_like"], float)
        if f is None or e.shape != (25, 2):
            continue
        v, dpsi = gt_motion(e)
        ok = v[1:] > 2.0
        X += list(((f["yaw_front"] + f["yaw_rear"]) / 2)[1:][ok]); Y += list(dpsi[ok])
        for i, c in enumerate(SIDES):
            S[c][0].append(f["speed"][i]); S[c][1].append(v)
    X, Y = np.array(X), np.array(Y)
    yaw_a = float(X @ Y / (X @ X))
    speed_k = []
    for c in SIDES:
        fx, vv = np.concatenate(S[c][0]), np.concatenate(S[c][1])
        speed_k.append(float(fx @ vv / (fx @ fx)))
    p = dict(yaw_a=yaw_a, speed_k=speed_k, n_scen=len(S[SIDES[0]][0]),
             yaw_r=float(np.corrcoef(X, Y)[0, 1]),
             speed_r=[float(np.corrcoef(np.concatenate(S[c][0]), np.concatenate(S[c][1]))[0, 1]) for c in SIDES])
    json.dump(p, open(a.out, "w"), indent=1)
    print(json.dumps(p))


def cmd_eval(a):
    flows = dict(np.load(a.flows))
    past_flows = dict(np.load(a.past_flows)) if a.past_flows else None
    past = {json.loads(l)["scenario_id"]: json.loads(l)["trajectory"]["past"] for l in open(a.past_meta)} if a.past_meta else {}
    p = json.load(open(a.params))
    if a.plans:
        plans = {json.loads(l)["scenario_id"]: np.asarray(json.loads(l)["future_trajectory"], float) for l in open(a.plans)}
    else:
        plans = {json.loads(l)["scenario_id"]: np.asarray(json.loads(l)["trajectory"]["expert_like"], float)
                 for l in open(a.meta)}
    sids = sorted(s for s in plans if plans[s].shape == (25, 2))
    if a.shuffle:
        rot = sids[1:] + sids[:1]
        plans = {s: plans[r] for s, r in zip(sids, rot)}
    per, speed_err = [], []
    for s in sids:
        f = features(flows, s, past_flows, past.get(s) if past_flows else None)
        if f is None:
            per.append(0); continue
        rec = reconstruct(f, p)
        per.append(matches(plans[s], rec))
        speed_err.append(abs(seg_speed(rec) - seg_speed(plans[s])))
    emc = float(np.mean(per)) / 4
    print(json.dumps(dict(n=len(sids), emc_raw=round(emc, 4), match_hist=np.bincount(per, minlength=5).tolist(),
                          speed_abs_err_median=round(float(np.median(speed_err)), 2) if speed_err else None)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--flows", required=True); f.add_argument("--meta", required=True)
    f.add_argument("--out", required=True)
    e = sub.add_parser("eval"); e.add_argument("--flows", required=True); e.add_argument("--params", required=True)
    e.add_argument("--plans"); e.add_argument("--meta"); e.add_argument("--shuffle", action="store_true")
    e.add_argument("--past-flows", help="flow.npz of the real past clips: per-scene speed scale")
    e.add_argument("--past-meta", help="meta jsonl with trajectory.past (21x2) for --past-flows")
    a = ap.parse_args()
    {"fit": cmd_fit, "eval": cmd_eval}[a.cmd](a)
