"""Local MMS: the official mms_score on the dataset's reference trajectories.

Input is a meta jsonl, one line per scenario with scenario_id, scenario_type, driving_instruction and
trajectory = {past, expert_like, wrong_speed, neglect_instruction, off_road, crash}. A missing reference
is a single [-100, -100] point. The ego pose at t = 0 is the origin, x forward.

  python mms.py selftest
  python mms.py audit META.jsonl
  python mms.py eval META.jsonl
  python mms.py guards META.jsonl [...]
"""
import argparse, json, sys, warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mms_official import mms_score  # noqa: E402
from srac_official import classify_overall_acceleration, classify_steering_by_lateral_offset  # noqa: E402

DT = 0.2
REF_POINTS = {"expert_like": 10, "wrong_speed": 7, "neglect_instruction": 4, "off_road": 1, "crash": 0}
TYPES = ("Sel", "Rain", "Constr", "Overt", "Inters", "Night", "Snow")
TEST_COUNTS = (68, 27, 36, 102, 125, 19, 23)


def load(path):
    out = []
    for line in open(path):
        r = json.loads(line)
        t = r["trajectory"]
        refs = {k: np.asarray(t[k], float) for k in REF_POINTS if t.get(k) is not None and np.shape(t[k]) == (25, 2)}
        out.append(dict(sid=r["scenario_id"], type=int(str(r["scenario_type"]).split()[0]),
                        instruction=r["driving_instruction"], past=np.asarray(t["past"], float), refs=refs))
    return out


def score(traj, sc):
    """Official MMS of one 25x2 trajectory. Divisions by a zero reference jerk give nan or inf, as upstream."""
    third = [k for k in ("neglect_instruction", "off_road", "crash") if k in sc["refs"]]
    assert len(third) <= 1, (sc["sid"], third)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return float(mms_score(np.asarray(traj, float), sc["past"], sc["refs"]["expert_like"], sc["refs"].get("wrong_speed"),
                               sc["refs"][third[0]] if third else None, REF_POINTS[third[0]] if third else 0))


def aggregate(scenarios, scores):
    """Mean over scenarios, per type, and the mean re-weighted to the test set's type mix."""
    by = {i: [s for sc, s in zip(scenarios, scores) if sc["type"] == i] for i in range(7)}
    per = {TYPES[i]: (float(np.mean(v)) if v else None) for i, v in by.items()}
    have = [i for i in range(7) if by[i]]
    test_mix = sum(TEST_COUNTS[i] * np.mean(by[i]) for i in have) / sum(TEST_COUNTS[i] for i in have)
    return dict(mean=float(np.mean(scores)), test_mix=float(test_mix), n=len(scores), per_type=per,
                n_per_type={TYPES[i]: len(v) for i, v in by.items()})


def scorable(S):
    """Scenarios that have an expert reference (test has none; one train scenario has none either)."""
    keep = [sc for sc in S if "expert_like" in sc["refs"]]
    if len(keep) < len(S):
        print(f"no expert reference, left out: {[sc['sid'] for sc in S if 'expert_like' not in sc['refs']][:8]} ({len(S) - len(keep)} scenarios)")
    return keep


def speed0(sc):
    return float(np.linalg.norm(sc["past"][-1] - sc["past"][-2]) / DT)


def cv(sc, n=1):
    """Constant velocity from the last n past steps."""
    v = (sc["past"][-1] - sc["past"][-1 - n]) / (n * DT)
    return np.outer(np.arange(1, 26) * DT, v)


def ctrv(sc, n=5):
    """Constant speed and yaw rate, both taken from the last n past steps."""
    d = np.diff(sc["past"][-1 - n:], axis=0)
    s = float(np.linalg.norm(d, axis=1).mean() / DT)
    if s < 0.5:
        return cv(sc, n)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    w = float((h[-1] - h[0]) / ((n - 1) * DT))
    th = h[-1] + w * DT * (np.arange(25) + 0.5)
    return np.cumsum(np.c_[np.cos(th), np.sin(th)] * s * DT, axis=0)


def stay(sc):
    return np.zeros((25, 2))


def case1_guard(traj, sc=None, c=0.75, decay=False, deadband=0.0):
    """Put the first point at least c metres along the driving direction.

    mms_score returns 0 when dot(expert[0], traj[0]) < 0.5 * |expert[0]|, i.e. when the first point is less
    than 0.5 m along the expert's first step. The direction is +x, or -x when the car is rolling backwards
    at t=0 (pass sc to use its past).
    decay=False (default): the whole trajectory moves by the same shift. Every step between the 25 points,
    and so every speed, heading, jerk and EMC class computed from them, stays as planned; the endpoint is
    off by the shift (at most c).
    decay=True: the shift falls linearly to zero at the endpoint. The endpoint stays, but every step shrinks
    by shift/24, so a plan slower than that runs backwards between points and its steering class can change
   . With c = 0.75 the per-step change is 2**-5, exact in binary.
    deadband: the car counts as rolling back only if its last past step is below -deadband metres. 0 is the
    guard as first written; 0.10 is the guard of the S1b submission (package.py), see S1B_GUARD.
    """
    back = sc is not None and (sc["past"][-1] - sc["past"][-2])[0] < -deadband
    sign = -1.0 if back else 1.0
    need = c - sign * traj[0, 0]
    if need <= 0:
        return traj
    out = traj.copy()
    n = len(traj)
    out[:, 0] += sign * (need / (n - 1)) * np.arange(n - 1, -1, -1) if decay else sign * need
    return out


def s1b_guard(traj, sc):
    """T[0] exactly as submitted in S1b: rigid shift to 0.75 m, roll-back only below -0.10 m per step."""
    return case1_guard(traj, sc, deadband=0.10)


def emc_classes(traj, origin):
    """What EMC compares per scenario: steering and acceleration class for 0-3 s and for 3-5 s, and the mean
    speed of each segment. The evaluator's segment cut is not published: origin=True prepends the pose at t=0."""
    p = np.vstack([[0.0, 0.0], traj]) if origin else np.asarray(traj, float)
    k = 15 + int(origin)
    classes, speeds = [], []
    with np.errstate(all="ignore"):
        for seg in (p[:k], p[k - 1:]):
            classes += [classify_steering_by_lateral_offset(seg[:, 0], seg[:, 1]), classify_overall_acceleration(seg[:, 0], seg[:, 1])]
            speeds.append(float(np.linalg.norm(np.diff(seg, axis=0), axis=1).mean() / DT))
    return classes, speeds


def emc_mismatches(plan, shown, origin):
    """Classes (of 4) that EMC would count as mismatches if the video showed `shown` and the file held `plan`."""
    (ca, va), (cb, vb) = emc_classes(plan, origin), emc_classes(shown, origin)
    bad = 0
    for i in range(2):
        gate = (min(va[i], vb[i]) + 0.5) / (max(va[i], vb[i]) + 0.5) >= 0.5
        bad += sum(1 for j in (2 * i, 2 * i + 1) if not gate or ca[j] != cb[j])
    return bad


PLANNERS = {"cv1": cv, "cv5": lambda sc: cv(sc, 5), "ctrv5": ctrv, "stay": stay,
            "cv1+fwd": lambda sc: case1_guard(cv(sc)), "cv1+guard": lambda sc: case1_guard(cv(sc), sc),
            "cv1+decay": lambda sc: case1_guard(cv(sc), sc, decay=True),
            "cv5+guard": lambda sc: case1_guard(cv(sc, 5), sc), "ctrv5+guard": lambda sc: case1_guard(ctrv(sc), sc),
            "stay+guard": lambda sc: case1_guard(stay(sc), sc),
            "ORACLE expert": lambda sc: sc["refs"]["expert_like"],
            "ORACLE expert+fwd": lambda sc: case1_guard(sc["refs"]["expert_like"]),
            "ORACLE expert+guard": lambda sc: case1_guard(sc["refs"]["expert_like"], sc),
            "ORACLE expert+decay": lambda sc: case1_guard(sc["refs"]["expert_like"], sc, decay=True),
            "ORACLE wrong_speed+guard": lambda sc: case1_guard(sc["refs"]["wrong_speed"], sc)}


def cmd_audit(a):
    S = load(a.meta)
    combos = {}
    for sc in S:
        k = "+".join(sorted(sc["refs"])) or "none"; combos[k] = combos.get(k, 0) + 1
    print("reference sets:", combos)
    S = scorable(S)
    print(f"{len(S)} scenarios; type counts {dict(zip(TYPES, np.bincount([s['type'] for s in S], minlength=7).tolist()))}")
    bad_past = [sc["sid"] for sc in S if sc["past"].shape != (21, 2) or np.abs(sc["past"][-1]).max() > 1e-6]
    print("past is 21x2 and ends at the origin:", "all" if not bad_past else f"NOT for {bad_past[:5]}")
    for name in REF_POINTS:
        v = [(score(sc["refs"][name], sc), sc) for sc in S if name in sc["refs"]]
        if v:
            off = [(sc["sid"], s) for s, sc in v if abs(s - REF_POINTS[name]) > 1e-9]
            print(f"self-score {name:20s} n={len(v):3d} mean {np.mean([s for s, _ in v]):5.2f} expected {REF_POINTS[name]:2d}; "
                  f"{len(off)} differ {off[:6]}")
    e0 = np.array([np.linalg.norm(sc["refs"]["expert_like"][0]) for sc in S])
    v0 = np.array([speed0(sc) for sc in S])
    print(f"speed at t=0 (m/s): min {v0.min():.2f} median {np.median(v0):.2f} max {v0.max():.2f}; below 1 m/s: {(v0 < 1).sum()}; below 2.5 m/s: {(v0 < 2.5).sum()}")
    print(f"expert first step |e| (m): min {e0.min():.3f} median {np.median(e0):.2f}; exactly 0: {(e0 == 0).sum()}; "
          f"0 < |e| < 0.5 (the expert itself fails Case 1): {((e0 > 0) & (e0 < 0.5)).sum()}")
    lat = np.array([abs((sc["past"][-1] - sc["past"][-2])[1]) / DT for sc in S])
    print(f"lateral speed at t=0 |v_y| (m/s): median {np.median(lat):.3f} max {lat.max():.2f}; above 1.4 (lateral threshold starts to widen): {(lat > 1.4).sum()}")
    end = np.array([sc["refs"]["expert_like"][-1] for sc in S])
    print(f"expert endpoint: x median {np.median(end[:, 0]):.1f} m (min {end[:, 0].min():.1f}, max {end[:, 0].max():.1f}); "
          f"|y| median {np.median(np.abs(end[:, 1])):.2f} m, above 0.9 m: {(np.abs(end[:, 1]) > 0.9).sum()}; y>0 {(end[:, 1] > 0.9).sum()} / y<0 {(end[:, 1] < -0.9).sum()}")
    vx = np.array([(sc["past"][-1] - sc["past"][-2])[0] / DT for sc in S])
    ang = np.array([np.degrees(np.arctan2(sc["refs"]["expert_like"][0][1], sc["refs"]["expert_like"][0][0]))
                    for sc in S if 0 < np.linalg.norm(sc["refs"]["expert_like"][0]) < 0.5])
    print(f"moving backwards at t=0 (v_x < -0.2 m/s): {(vx < -0.2).sum()}; expert first-step direction in the {len(ang)} slow-start "
          f"scenarios (deg from +x): {np.round(np.sort(ang), 0).tolist()}")
    for word in ("left", "right"):
        ys = [sc["refs"]["expert_like"][-1][1] for sc in S if f"turn {word}" in sc["instruction"]]
        if ys:
            print(f"'turn {word}' scenarios: n={len(ys)}, expert endpoint y median {np.median(ys):+.1f} m (sign tells the axis convention)")


def cmd_eval(a):
    S = scorable(load(a.meta))
    for name, fn in PLANNERS.items():
        trajs = [fn(sc) for sc in S]
        sc_ = [score(t, sc) for t, sc in zip(trajs, S)]
        l2 = [float(np.linalg.norm(t - sc["refs"]["expert_like"], axis=1).mean()) for t, sc in zip(trajs, S)]
        g = aggregate(S, sc_)
        hist = {k: int(sum(1 for s in sc_ if lo <= s < hi)) for k, lo, hi in
                (("0", -1, 0.5), ("0.5-3", 0.5, 3), ("3-4", 3, 4), ("4-7", 4, 7), ("7-9", 7, 9), ("9-10", 9, 10.5))}
        print(f"{name:24s} MMS mean {g['mean']:.3f} | test-mix {g['test_mix']:.3f} | L2 mean {np.mean(l2):.2f} median {np.median(l2):.2f} | "
              f"hist {hist} | per type { {k: (round(v, 2) if v is not None else None) for k, v in g['per_type'].items()} }")


def cmd_guards(a):
    """Guard shapes side by side: MMS on the scenarios a guard touches, and the EMC classes it would break."""
    S = [sc for m in a.meta for sc in scorable(load(m))]
    print(f"{len(S)} scenarios from {len(a.meta)} file(s)\n")
    print("| Plan | Guard | c, m | plans changed | MMS on those, before | after | scoring 0 after | EMC classes broken, no origin | with origin |")
    print("|---|---|---|---|---|---|---|---|---|")
    for pname, plan in (("expert", lambda sc: sc["refs"]["expert_like"]), ("constant velocity", cv)):
        for decay in (True, False):
            for c in ((0.75,) if decay else (0.55, 0.75, 1.0)):
                plans = [(sc, plan(sc)) for sc in S]
                hit = [(sc, q, g) for sc, q in plans if (g := case1_guard(q, sc, c=c, decay=decay)) is not q]
                before, after = [score(q, sc) for sc, q, _ in hit], [score(g, sc) for sc, _, g in hit]
                br = {o: sum(emc_mismatches(g, q, o) for _, q, g in hit) for o in (False, True)}
                print(f"| {pname} | {'decaying' if decay else 'rigid'} | {c} | {len(hit)} | {np.mean(before):.2f} | {np.mean(after):.2f} | "
                      f"{sum(x == 0 for x in after)} | {br[False]} of {4 * len(hit)} | {br[True]} of {4 * len(hit)} |")
    print("\nPlan = what the video would show; the guarded plan = what the file would hold. 'Broken' counts class or speed-gate mismatches between the two.")


def cmd_selftest(a):
    t = np.arange(1, 26) * DT
    line = lambda v, y=0.0: np.c_[v * t, np.full(25, y)]
    past = np.c_[10.0 * DT * np.arange(-20, 1), np.zeros(21)]
    sc = dict(sid="x", type=0, instruction="drive straight on", past=past,
              refs=dict(expert_like=line(10.0), wrong_speed=line(6.0), crash=line(10.0, 6.0)))
    assert score(line(10.0), sc) == 10 and score(line(6.0), sc) == 7 and score(line(10.0, 6.0), sc) == 0
    assert score(line(8.0), sc) == 3.5, "between the references: unmatched"
    assert score(np.c_[np.zeros(25), 10.0 * t], sc) == 0, "x/y swapped: Case 1 zeroes it"
    assert score(cv(sc), sc) == 10 and np.allclose(ctrv(sc), line(10.0))
    wavy = np.c_[2.0 * t + 0.05 * np.sin(2 * t), np.zeros(25)]
    slow = dict(sc, refs=dict(expert_like=wavy, wrong_speed=line(4.0)))
    assert 0 < np.linalg.norm(wavy[0]) < 0.5 and score(wavy, slow) == 0, "a slow expert scores 0 against itself"
    jump = wavy.copy(); jump[0, 0] = 0.5
    assert 0 < score(jump, slow) < 10, "a 0.5 m first step passes Case 1 but the jump costs a comfort penalty"
    for decay in (False, True):
        g = case1_guard(wavy, decay=decay)
        assert score(g, slow) == 10 and g[0, 0] == 0.75, "both guard shapes pass Case 1 with no comfort penalty"
    assert np.allclose(np.diff(case1_guard(wavy), axis=0), np.diff(wavy, axis=0)), "rigid: every step as planned"
    assert np.allclose(case1_guard(wavy, decay=True)[-1], wavy[-1]), "decaying: endpoint as planned"
    assert np.array_equal(case1_guard(line(10.0)), line(10.0)), "fast plans are untouched"
    stopped = dict(sc, refs=dict(expert_like=np.zeros((25, 2)), wrong_speed=line(4.0)))
    assert score(case1_guard(np.zeros((25, 2))), stopped) == 10 == score(case1_guard(np.zeros((25, 2)), decay=True), stopped), \
        "a guarded standstill against a fully stopped expert still scores 10"
    rolling = dict(slow, past=-past, refs=dict(expert_like=-wavy, wrong_speed=line(4.0)))
    assert score(case1_guard(-wavy), rolling) == 0 and score(case1_guard(-wavy, rolling), rolling) == 10, "rolling back: guard backwards"
    drift = dict(slow, past=np.c_[-0.05 * np.arange(-20, 1), np.zeros(21)])
    assert case1_guard(wavy, drift)[0, 0] < 0 < s1b_guard(wavy, drift)[0, 0], "inside the deadband the S1b guard stays forward"
    assert np.array_equal(s1b_guard(-wavy, rolling), case1_guard(-wavy, rolling)), "a clear roll-back (2 m per step) is followed by both"
    left = np.c_[0.1 * t, 0.1 * t ** 2]
    assert emc_classes(left, False)[0][0] == "steer slightly to the left"
    assert emc_classes(case1_guard(left, decay=True), False)[0][0] == "steer straight", \
        "the decaying guard makes a slow plan run backwards, which changes its steering class"
    assert emc_mismatches(case1_guard(left), left, False) == 0 and emc_mismatches(case1_guard(left, decay=True), left, False) > 0
    assert emc_mismatches(case1_guard(left), left, True) > 0, "with the pose at t=0 prepended, any guard shows as a speed spike"
    assert emc_mismatches(line(10.0), line(10.0), True) == 0 and emc_mismatches(line(10.0), line(3.0), False) == 4, "speed gate"
    g = aggregate([dict(type=0), dict(type=0), dict(type=4)], [10.0, 0.0, 4.0])
    assert g["mean"] == 14 / 3 and abs(g["test_mix"] - (68 * 5 + 125 * 4) / 193) < 1e-12, g
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "eval"):
        sub.add_parser(name).add_argument("meta")
    sub.add_parser("guards").add_argument("meta", nargs="+")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"audit": cmd_audit, "eval": cmd_eval, "guards": cmd_guards, "selftest": cmd_selftest}[a.cmd](a)
