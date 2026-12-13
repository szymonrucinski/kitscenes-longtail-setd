"""Kinematic planner: speed and heading from the last past step, plus a damped share of the yaw rate
and acceleration over the last second. Uses only the past. Also writes the plan files.

A plan that would stand still becomes a 2 m creep, because a standing plan makes a static video.
"""
import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mms  # noqa: E402
from mms_official import compute_tortuosity  # noqa: E402

T = np.arange(1, 26) * mms.DT
N_FIT, YAW, ACC = 5, 0.25, 0.25
SLOW = 2.5
F_GRID = (0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)
A_GRID = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0)
L_GRID = tuple(np.arange(-8.0, 8.01, 0.5))
MIN_GROUP = 15
MIN_MOVE = 2.0


def igroup(instruction):
    s = instruction.lower()
    if s.startswith("overtake"):
        return "overtake_front" if "in front" in s or "driving" not in s and "riding" not in s else ("overtake_left" if "on the left" in s else "overtake_right")
    return {"drive straight on": "straight", "turn right": "turn_right", "turn left": "turn_left", "u-turn": "u_turn",
            "use left lane": "lane_left", "use right lane": "lane_right", "use middle lane": "lane_middle"}.get(s, "straight")


def group(sc):
    return ("slow" if mms.speed0(sc) < SLOW else "moving", igroup(sc["instruction"]))


def kin(sc, n=N_FIT, yaw=YAW, acc=ACC):
    """Base plan: speed and heading at t=0 from the last past step; yaw rate and acceleration from a line fit
    over the last n steps, of which the shares `yaw` and `acc` are carried on. Below 0.5 m/s: constant velocity."""
    d = np.diff(sc["past"][-1 - n:], axis=0); sp = np.linalg.norm(d, axis=1) / mms.DT
    if sp[-1] < 0.5:
        return mms.cv(sc)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); tt = (np.arange(n) - (n - 1)) * mms.DT
    ok = sp > 0.5
    w = np.polyfit(tt[ok], h[ok], 1)[0] if ok.sum() >= 3 else 0.0
    tm = (np.arange(25) + 0.5) * mms.DT
    v = np.maximum(sp[-1] + acc * np.polyfit(tt, sp, 1)[0] * tm, 0.0); th = h[-1] + yaw * w * tm
    return np.cumsum(np.c_[np.cos(th), np.sin(th)] * (v * mms.DT)[:, None], axis=0)


def heading0(sc):
    d = sc["past"][-1] - sc["past"][-2]
    return float(np.arctan2(d[1], d[0])) if np.linalg.norm(d) / mms.DT > 0.5 else 0.0


def blend(L, h):
    """Sideways move of L metres to the left of heading h, eased in and out over the 5 s (quintic: low jerk)."""
    u = T / T[-1]
    return (L * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5))[:, None] * np.array([-np.sin(h), np.cos(h)])


def launch(sc, along, L, v=None, h=None):
    """Slow start: `along` metres in 5 s at constant acceleration (a stop if that is short of the current speed)."""
    v, h = mms.speed0(sc) if v is None else v, heading0(sc) if h is None else h
    a = 2 * (along - v * T[-1]) / T[-1] ** 2
    if v + a * T[-1] >= 0:
        s = v * T + 0.5 * a * T ** 2
    else:
        s = along * (1 - (1 - np.minimum(T / max(2 * along / v, 1e-9), 1)) ** 2)
    return s[:, None] * np.array([np.cos(h), np.sin(h)]) + blend(L, h)


def candidates(regime):
    return [(x, float(L)) for x in (A_GRID if regime == "slow" else F_GRID) for L in L_GRID]


def shaped(sc, cand):
    """The base plan with a group's endpoint change: None = the base itself."""
    if cand is None:
        return kin(sc)
    x, L = cand
    return launch(sc, x, L) if group(sc)[0] == "slow" else x * kin(sc) + blend(L, heading0(sc))


def creeps(sc, table=None):
    """True if the plan would stand still (ends under MIN_MOVE from the start) or end behind the car (a car
    rolling back at t=0 would otherwise be planned in reverse for 5 s)."""
    e = shaped(sc, (table or {}).get(group(sc)))[-1]
    return bool(np.linalg.norm(e) < MIN_MOVE or e[0] < 0)


def plan(sc, table=None):
    """Unguarded plan: what the video should show. Never a standstill and never a reverse: a standing plan gives
    a static video, which the evaluator zeroes, and 16 of 18 train and val experts drove off from such a start.
    The creep is MIN_MOVE metres straight ahead from the current forward speed."""
    if creeps(sc, table):
        return launch(sc, MIN_MOVE, 0.0, v=max(float((sc["past"][-1] - sc["past"][-2])[0]) / mms.DT, 0.0), h=0.0)
    return shaped(sc, (table or {}).get(group(sc)))


def guarded(sc, table=None):
    """The trajectory to submit: the plan with the first-point guard."""
    return mms.case1_guard(plan(sc, table), sc)


def score_matrix(S):
    """{group: (candidates, scores[candidate, scenario], base scores, scenario indices)}, guard applied."""
    out = {}
    for g in sorted({group(sc) for sc in S}):
        idx = [i for i, sc in enumerate(S) if group(sc) == g]
        cands = candidates(g[0])
        M = np.array([[mms.score(mms.case1_guard(shaped(S[i], c), S[i]), S[i]) for i in idx] for c in cands])
        out[g] = (cands, M, np.array([mms.score(mms.case1_guard(kin(S[i]), S[i]), S[i]) for i in idx]), idx)
    return out


def smooth(M):
    """Average each candidate's scores with its grid neighbours (weights 1-4-6-4-1 along both grid axes). The
    score is flat inside the match window, so the plain argmax lands on a window edge; this lands in the middle."""
    G = M.reshape(-1, len(L_GRID), M.shape[1]); k = np.array([1.0, 2.0, 1.0])
    for ax in (0, 1, 0, 1):
        pad = np.pad(G, [(1, 1) if i == ax else (0, 0) for i in range(3)], mode="edge")
        G = sum(w * np.take(pad, range(j, j + G.shape[ax]), axis=ax) for j, w in enumerate(k)) / k.sum()
    return G.reshape(M.shape)


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("inf")


def pick(Ms, M, base):
    """Candidate index to use for a group, or None to keep the base. Ms = smooth(M) for the same scenarios.
    Rule: leave-one-out choice inside these scenarios must beat the base by more than one standard error."""
    n = M.shape[1]
    if n < MIN_GROUP:
        return None
    inner = np.argmax(Ms.sum(axis=1, keepdims=True) - Ms, axis=0)
    gain, se = paired(M[inner, np.arange(n)], base)
    return int(np.argmax(Ms.sum(axis=1))) if gain > se else None


def fit(S, sm=None):
    """{group: endpoint change} for the groups that pass the rule in pick()."""
    sm = sm or score_matrix(S)
    out = {}
    for g, (cands, M, base, idx) in sm.items():
        c = pick(smooth(M), M, base)
        if c is not None:
            out[g] = cands[c]
    return out


def nested_loo(S, sm):
    """Per-scenario MMS of the whole procedure (pick the endpoint AND decide whether to use it) without that scenario."""
    out = np.zeros(len(S))
    for g, (cands, M, base, idx) in sm.items():
        Ms = smooth(M)
        for j in range(len(idx)):
            keep = np.arange(len(idx)) != j
            c = pick(Ms[:, keep], M[:, keep], base[keep])
            out[idx[j]] = base[j] if c is None else M[c, j]
    return out


def cmd_tune(a):
    """Grid over the base's constants on train, with a 5-fold check of the selection itself."""
    S = mms.scorable(mms.load(a.train)); V = mms.scorable(mms.load(a.val)) if a.val else []
    sc = lambda P, n, y, c: np.array([mms.score(mms.case1_guard(kin(x, n, y, c), x), x) for x in P])
    grid = list(itertools.product((5, 10, 20), (0.0, 0.25, 0.5, 0.75, 1.0), (0.0, 0.25, 0.5, 0.75, 1.0)))
    R = np.array([sc(S, *g) for g in grid]); cv = R[grid.index((5, 0.0, 0.0))]
    assert np.allclose(cv, [mms.score(mms.case1_guard(mms.cv(x), x), x) for x in S], atol=1e-6), "shares of 0 must be constant velocity"
    order = np.argsort(-R.mean(axis=1))
    print(f"train n={len(S)}, constant velocity + guard {cv.mean():.3f}" + (f"; val n={len(V)}" if V else "") + "\n")
    print("| steps fitted | yaw rate kept | acceleration kept | train MMS | paired vs constant velocity | better / worse |" + (" val MMS | val paired |" if V else ""))
    print("|---|---|---|---|---|---|" + ("---|---|" if V else ""))
    vcv = sc(V, 5, 0.0, 0.0) if V else None
    for i in list(order[:6]) + [grid.index(g) for g in ((10, 1.0, 0.0), (10, 0.0, 1.0), (10, 1.0, 1.0))]:
        d, se = paired(R[i], cv); row = f"| {grid[i][0]} | {grid[i][1]} | {grid[i][2]} | {R[i].mean():.3f} | {d:+.3f} +- {se:.3f} | {(R[i] > cv).sum()} / {(R[i] < cv).sum()} |"
        if V:
            v = sc(V, *grid[i]); dv, sv = paired(v, vcv); row += f" {v.mean():.3f} | {dv:+.3f} +- {sv:.3f} |"
        print(row)
    folds = np.arange(len(S)) % 5; held = np.zeros(len(S)); chosen = []
    for k in range(5):
        best = int(np.argmax(R[:, folds != k].mean(axis=1))); chosen.append(grid[best]); held[folds == k] = R[best, folds == k]
    d, se = paired(held, cv)
    print(f"\n5-fold check of the selection: held-out MMS {held.mean():.3f}, paired vs constant velocity {d:+.3f} +- {se:.3f}; picked per fold: {chosen}")
    print(f"in use: steps {N_FIT}, yaw rate kept {YAW}, acceleration kept {ACC}")


def cmd_fit(a):
    S = mms.scorable(mms.load(a.train))
    cvg = np.array([mms.score(mms.case1_guard(mms.cv(sc), sc), sc) for sc in S])
    sm = score_matrix(S); table = fit(S, sm); nl = nested_loo(S, sm)
    base = np.zeros(len(S)); ins = np.zeros(len(S))
    for g, (cands, M, b, idx) in sm.items():
        base[idx] = b; ins[idx] = M[cands.index(table[g])] if g in table else b
    print(f"train n={len(S)}: constant velocity + guard {cvg.mean():.3f} | base {base.mean():.3f} | base + offsets, nested leave-one-out {nl.mean():.3f} (in sample {ins.mean():.3f})")
    for label, x, y in (("base minus constant velocity", base, cvg), ("offsets (nested leave-one-out) minus base", nl, base), ("offsets (nested leave-one-out) minus constant velocity", nl, cvg)):
        d, se = paired(x, y)
        print(f"  {label}, paired: {d:+.3f} +- {se:.3f}, {(x > y).sum()} better / {(x < y).sum()} worse")
    print("\n| group | n | endpoint change in use | constant velocity | base | nested leave-one-out | in sample |\n|---|---|---|---|---|---|---|")
    for g, (cands, M, b, idx) in sorted(sm.items(), key=lambda kv: -len(kv[1][3])):
        c = table.get(g)
        lab = "none" if c is None else (f"{c[0]:g} m in 5 s, {c[1]:+.1f} m left" if g[0] == "slow" else f"path x {c[0]:g}, {c[1]:+.1f} m left")
        print(f"| {g[0]} {g[1]} | {len(idx)} | {lab} | {cvg[idx].mean():.2f} | {b.mean():.2f} | {nl[idx].mean():.2f} | {ins[idx].mean():.2f} |")
    if a.val:
        V = mms.scorable(mms.load(a.val))
        vc = np.array([mms.score(mms.case1_guard(mms.cv(sc), sc), sc) for sc in V])
        vb = np.array([mms.score(mms.case1_guard(kin(sc), sc), sc) for sc in V])
        vf = np.array([mms.score(mms.case1_guard(shaped(sc, table.get(group(sc))), sc), sc) for sc in V])
        print(f"\nval n={len(V)} (everything fitted on train only): constant velocity + guard {vc.mean():.3f} | base {vb.mean():.3f} | base + offsets {vf.mean():.3f}")
        for label, x, y in (("base minus constant velocity", vb, vc), ("offsets minus base", vf, vb), ("base + offsets minus constant velocity", vf, vc)):
            d, se = paired(x, y)
            print(f"  {label}, paired: {d:+.3f} +- {se:.3f}, {(x > y).sum()} better / {(x < y).sum()} worse")
        print("  test-mix weighted: " + " -> ".join(f"{mms.aggregate(V, list(x))['test_mix']:.3f}" for x in (vc, vb, vf)))
        for name, P in (("train", S), ("val", V)):
            st = [sc for sc in P if creeps(sc)]
            d, se = paired([mms.score(guarded(sc), sc) for sc in st], [mms.score(mms.case1_guard(kin(sc), sc), sc) for sc in st])
            print(f"  creep rule on {name}: {len(st)} plans stand or end behind the car; MMS with the creep minus without, paired: {d:+.2f} +- {se:.2f}")
        print("  val by group in use: " + "; ".join(f"{g[0]} {g[1]} n={sum(group(sc) == g for sc in V)}: {np.mean([b for sc, b in zip(V, vb) if group(sc) == g] or [np.nan]):.2f} -> {np.mean([f for sc, f in zip(V, vf) if group(sc) == g] or [np.nan]):.2f}" for g in table))
    return table


def cmd_write(a):
    """NAME_plan.jsonl = what the video should show; NAME_traj.jsonl = the same with the first-point guard, to submit."""
    S = mms.load(a.meta); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    creep, shifted = [], []
    with open(out / f"{a.name}_plan.jsonl", "w") as fp, open(out / f"{a.name}_traj.jsonl", "w") as ft:
        for sc in S:
            p = plan(sc); g = mms.case1_guard(p, sc)
            creep += [sc["sid"]] if creeps(sc) else []
            shifted += [sc["sid"]] if g is not p else []
            for f, t in ((fp, p), (ft, g)):
                f.write(json.dumps({"scenario_id": sc["sid"], "future_trajectory": np.round(t, 4).tolist()}) + "\n")
    print(f"{len(S)} scenarios -> {out}/{a.name}_plan.jsonl (for the video) and {a.name}_traj.jsonl (guarded, to submit)")
    print(f"creep instead of a standstill or a reverse: {len(creep)} {creep}")
    assert all(json.loads(l)["future_trajectory"][-1][0] >= MIN_MOVE - 1e-3 or abs(json.loads(l)["future_trajectory"][-1][1]) >= MIN_MOVE for l in open(out / f"{a.name}_plan.jsonl")), "a plan stands or reverses"
    print(f"first-point guard moved {len(shifted)} trajectories")


def cmd_selftest(a):
    assert igroup("overtake truck driving on the right") == "overtake_right" and igroup("overtake cyclist riding on the right") == "overtake_right"
    assert igroup("overtake car driving on the left") == "overtake_left" and igroup("overtake truck in front") == "overtake_front" == igroup("overtake truck")
    assert igroup("use right lane") == "lane_right" and igroup("u-turn") == "u_turn" and igroup("something new") == "straight"
    past = np.c_[10.0 * mms.DT * np.arange(-20, 1), np.zeros(21)]
    line = lambda v, y=0.0: np.c_[v * T, np.full(25, y)]
    sc = dict(sid="x", type=0, instruction="use right lane", past=past, refs=dict(expert_like=line(10.0), wrong_speed=line(6.0)))
    assert np.allclose(kin(sc), mms.cv(sc)) and np.allclose(kin(sc, yaw=0, acc=0), mms.cv(sc)), "steady straight driving: the base is constant velocity"
    th = 0.02 * np.arange(-20, 1)
    arc = np.cumsum(np.c_[np.cos(th), np.sin(th)] * 2.0, axis=0)
    curve = dict(sc, past=arc - arc[-1])
    assert kin(curve, yaw=1.0)[-1, 1] > kin(curve)[-1, 1] > kin(curve, yaw=0.0)[-1, 1] + 1.0, "kept yaw rate bends the plan to the left"
    steps = (10.0 + 0.4 * np.arange(20))[::-1] * mms.DT
    brake = dict(sc, past=np.c_[np.r_[-np.cumsum(steps[::-1])[::-1], 0.0], np.zeros(21)])
    assert kin(brake, acc=1.0)[-1, 0] < kin(brake)[-1, 0] < kin(brake, acc=0.0)[-1, 0], "kept deceleration shortens the plan"
    t = shaped(sc, (0.8, -2.0))
    assert np.allclose(t[-1], [40.0, -2.0]) and np.all(np.diff(t[:, 0]) > 0) and abs(t[0, 1]) < 0.01, "ends at the endpoint, starts along the heading"
    slow = dict(sc, past=np.c_[1.0 * mms.DT * np.arange(-20, 1), np.zeros(21)])
    assert group(slow)[0] == "slow" and np.allclose(shaped(slow, (10.0, 0.0))[-1], [10.0, 0.0])
    stop = launch(sc, 10.0, 0.0)
    assert np.allclose(stop[-1], [10.0, 0.0]) and np.all(np.diff(stop[:, 0]) >= -1e-12), "short endpoint: brakes to a stop, never reverses"
    rng = np.random.default_rng(0)
    S = []
    for i in range(40):
        v = rng.uniform(6, 20); p = np.c_[v * mms.DT * np.arange(-20, 1), np.zeros(21)]
        e = np.c_[0.9 * v * T, -2.0 * (T / 5) ** 2] + rng.normal(0, 0.05, (25, 2))
        S.append(dict(sid=f"{i:07d}", type=0, instruction="use right lane", past=p, refs=dict(expert_like=e, wrong_speed=np.c_[0.6 * v * T, np.zeros(25)])))
    sm = score_matrix(S); table = fit(S, sm)
    assert table == {("moving", "lane_right"): (0.9, -2.0)}, table
    assert nested_loo(S, sm).mean() > 9 and sm[("moving", "lane_right")][2].mean() < 5
    assert np.allclose(plan(dict(S[0], instruction="u-turn"), table), kin(S[0])), "a group without a change gets the base"
    back = dict(sc, past=np.c_[-0.5 * mms.DT * np.arange(-20, 1), 0.3 * mms.DT * np.arange(-20, 1)])
    assert kin(back)[-1, 0] < -2 and creeps(back), "the base would reverse for 5 s"
    pb = plan(back); gb = guarded(back)
    assert np.allclose(pb[-1], [MIN_MOVE, 0.0]) and np.all(np.diff(pb[:, 0]) > 0), "a reversing plan becomes a forward creep"
    assert np.isclose(gb[0, 0], -0.75) and np.allclose(np.diff(gb, axis=0), np.diff(pb, axis=0)), "rolling back: the guard shifts the file backwards, steps unchanged"
    still = dict(sc, past=np.zeros((21, 2)))
    p = plan(still); g = guarded(still)
    assert np.allclose(p[-1], [MIN_MOVE, 0.0]) and np.all(np.diff(p[:, 0]) > 0), "a standing plan becomes a creep"
    assert np.isclose(g[0, 0], 0.75) and np.allclose(np.diff(g, axis=0), np.diff(p, axis=0)) and np.isfinite(compute_tortuosity(g)), "guarded creep: shifted as a whole, not degenerate"
    for s in S:
        s["refs"]["expert_like"] = mms.cv(s) + rng.normal(0, 0.05, (25, 2))
    assert fit(S) == {}, "nothing to gain: the base must be kept"
    flat = np.zeros((len(F_GRID) * len(L_GRID), 1)); flat[3 * len(L_GRID) + 10:3 * len(L_GRID) + 15] = 10.0
    assert int(np.argmax(smooth(flat)[:, 0])) == 3 * len(L_GRID) + 12 and int(np.argmax(flat[:, 0])) == 3 * len(L_GRID) + 10, "smoothing picks the middle"
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tune", "fit"):
        f = sub.add_parser(name); f.add_argument("train"); f.add_argument("--val")
    w = sub.add_parser("write"); w.add_argument("meta"); w.add_argument("--out", required=True); w.add_argument("--name", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"tune": cmd_tune, "fit": cmd_fit, "write": cmd_write, "selftest": cmd_selftest}[a.cmd](a)
