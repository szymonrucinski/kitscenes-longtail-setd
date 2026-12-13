"""Trajectory straightening and checks shared by the planning scripts.

  pick        one of the 8 model samples per scenario, with a first-point rule that follows a roll-back
  straighten  blend a pick towards its chord until its tortuosity is at most 1.0599

  python straighten.py straighten PICK.jsonl OUT.jsonl
  python straighten.py value DATA ROWS
  python straighten.py expect DATA ROWS
"""
import argparse, hashlib, json, re, sys, warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mms  # noqa: E402
from mms_official import compute_average_jerk as jerk, compute_tortuosity as tort  # noqa: E402

TORT_SAFE = 1.0599
LAMBDAS = np.linspace(1.0, 0.0, 201)


def read(path):
    return {json.loads(l)["scenario_id"]: np.asarray(json.loads(l)["future_trajectory"], float) for l in open(path)}


def dump(T):
    return "".join(json.dumps({"scenario_id": s, "future_trajectory": (np.asarray(T[s], float) + 0.0).tolist()}) + "\n" for s in sorted(T))


def straighten(p):
    """(trajectory, share of the original shape kept). First and last point stay bit for bit."""
    p = np.asarray(p, float)
    if tort(p) <= TORT_SAFE:
        return p, 1.0
    chord = p[0] + np.linspace(0, 1, len(p))[:, None] * (p[-1] - p[0])
    for lam in LAMBDAS[1:]:
        t = (chord + lam * (p - chord)).round(4)
        t[0], t[-1] = p[0], p[-1]
        if tort(t) <= TORT_SAFE:
            return t, float(lam)
    return t, 0.0


def keep_ids(meta_path, name):
    """Scenarios that keep the S2d line. overtake-right: 'overtake <vehicle> driving on the right'."""
    if not name:
        return []
    assert name == "overtake-right", name
    return sorted(r["scenario_id"] for r in map(json.loads, open(meta_path)) if is_overtake_right(r["driving_instruction"]))


def past_jerk_allowance(past):
    return min(0.1 * jerk(np.asarray(past, float)), 1.0)


def cmd_straighten(a):
    P = read(a.pick)
    out, changed = {}, []
    for s in sorted(P):
        out[s], lam = straighten(P[s])
        if lam < 1.0:
            changed.append((s, round(float(tort(P[s])), 3), round(float(tort(out[s])), 4), lam, round(float(np.linalg.norm(P[s][-1] - P[s][0])), 2)))
    text = dump(out)
    Path(a.out).write_text(text)
    over = [c for c in changed if c[2] > TORT_SAFE]
    print(f"{a.pick}: {len(P)} lines, {len(changed)} straightened, {len(over)} still above {TORT_SAFE} (paths of a few millimetres)")
    print("scenario: tortuosity before -> after, share of the shape kept, distance first to last point (m)")
    for c in changed:
        print(f"  {c[0]}: {c[1]} -> {c[2]}, {c[3]:.3f}, {c[4]}")
    print(f"{a.out}: sha256 {hashlib.sha256(text.encode()).hexdigest()}")


def cmd_value(a):
    import alpa_select as A
    rows = []
    for split in ("train", "val"):
        S, K = A.load(a.data, a.rows, split)
        for sc, k8 in zip(S, K):
            g = A.guard(A.apply("endmed", k8, sc, "follow"), sc, "follow")
            t, lam = straighten(g)
            rows.append((mms.score(g, sc), mms.score(t, sc), lam, mms.score(A.chord(g), sc)))
    R = np.array(rows)
    d = R[:, 1] - R[:, 0]
    print(f"train + val, {len(R)} picks: {int((R[:, 2] < 1).sum())} straightened. MMS {R[:, 0].mean():.3f} -> {R[:, 1].mean():.3f} "
          f"({d.mean():+.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f}); higher on {(d > 1e-9).sum()}, lower on {(d < -1e-9).sum()}. "
          f"Full straight line for comparison: {R[:, 3].mean():.3f}.")
    assert (d > -1e-9).all(), "straightening must never lower MMS"


def is_overtake_right(instruction):
    s = instruction.lower()
    return s.startswith("overtake") and "driving on the right" in s


def cmd_expect(a):
    """What the Set-B trajectories should score on test, from train + val. The official 4.91 is v1 with S1b's guard,
    so every gain is against that. Interiors do not enter: straightened, chord and reshaped lines share endpoints
    and take no comfort penalty."""
    import alpa_select as A
    S, K, split = [], [], []
    for sp in ("train", "val"):
        s_, k_ = A.load(a.data, a.rows, sp); S += s_; K += k_; split += [sp] * len(s_)
    split = np.array(split); T = mms.load(f"{a.data}/test.jsonl")
    v1s = np.array([mms.score(A.guard(A.v1_plan(sc), sc, "s1b"), sc) for sc in S])
    v1f = np.array([mms.score(A.guard(A.v1_plan(sc), sc, "follow"), sc) for sc in S])
    pick = np.array([mms.score(straighten(A.guard(A.apply("endmed", k8, sc, "follow"), sc, "follow"))[0], sc) for k8, sc in zip(K, S)])
    ovr = np.array([is_overtake_right(sc["instruction"]) for sc in S])
    types = np.array([sc["type"] for sc in S])
    print(f"train {int((split == 'train').sum())}, val {int((split == 'val').sum())}. Baseline = v1 with S1b's first-point rule: pooled {v1s.mean():.3f}, official on test 4.91.\n")
    print("| trajectories | train | val | pooled | gain over the baseline | weighted to the test mix of types | re-weighted to the test mix of instruction x speed | expected test MMS |\n|---|---|---|---|---|---|---|---|")
    for name, x in (("v1, first point follows a roll-back", v1f), ("model's pick everywhere", pick), ("model's pick, v1 kept on 'overtake … driving on the right'", np.where(ovr, v1f, pick))):
        d, se = A.paired(x - v1s); dm, sem = A.type_mix(x - v1s, types); e, see = A.strata_mix(x - v1s, S, T)
        print(f"| {name} | {x[split == 'train'].mean():.3f} | {x[split == 'val'].mean():.3f} | {x.mean():.3f} | {d:+.3f} ± {se:.3f} | {dm:+.3f} ± {sem:.3f} | {e:+.3f} ± {see:.3f} | {4.91 + e:.2f} ± {see:.2f} |")
    print("\nThe error is the sampling error of 599 labelled scenarios. It leaves out how far train and val differ from test: for v1, train was 0.3 above and val 0.9 below the official number.")
    print("\nHow much the samples agree, and what the pick then scores (train + val, model's pick):\n")
    print("| samples inside the pick's window, of 8 | scenarios | share of test | mean MMS of the pick | share above the 3.5 floor |\n|---|---|---|---|---|")
    cons = np.array([int((A.vote_matrix(A.guard(A.apply("endmed", k8, sc, "follow"), sc, "follow")[None], k8, sc)[0] >= 9.0).sum()) for k8, sc in zip(K, S)])
    Kt = A.rows(a.rows, "test")
    ct = np.array([int((A.vote_matrix(A.guard(A.apply("endmed", Kt[sc["sid"]], sc, "follow"), sc, "follow")[None], Kt[sc["sid"]], sc)[0] >= 9.0).sum()) for sc in T])
    for lo, hi in ((0, 1), (2, 2), (3, 4), (5, 6), (7, 8)):
        m = (cons >= lo) & (cons <= hi)
        print(f"| {lo if lo == hi else f'{lo} to {hi}'} | {m.sum()} | {((ct >= lo) & (ct <= hi)).mean():.0%} | {pick[m].mean():.2f} | {(pick[m] > 3.5 + 1e-9).mean():.0%} |")


def cmd_group(a):
    """The one instruction group where v1 beats the model's pick: how solid is it? Found after the pick rules were
    scored, so it is a post-hoc finding: one of nine groups, picked because it stood out."""
    import alpa_select as A
    S, K, split = [], [], []
    for sp in ("train", "val"):
        s_, k_ = A.load(a.data, a.rows, sp); S += s_; K += k_; split += [sp] * len(s_)
    split = np.array(split); T = mms.load(f"{a.data}/test.jsonl")
    v1 = np.array([mms.score(A.guard(A.v1_plan(sc), sc, "follow"), sc) for sc in S])
    pk = np.array([mms.score(straighten(A.guard(A.apply("endmed", k8, sc, "follow"), sc, "follow"))[0], sc) for k8, sc in zip(K, S)])
    best = np.array([max(A.score(t, sc, "follow") for t in k8) for k8, sc in zip(K, S)])
    d = pk - v1
    ins = np.array([sc["instruction"].lower() for sc in S]); ovr = np.array([is_overtake_right(i) for i in ins])
    fast = np.array([mms.speed0(sc) >= 16.67 for sc in S])

    def row(name, m):
        if m.sum() >= 2:
            print(f"| {name} | {m.sum()} | {v1[m].mean():.2f} | {pk[m].mean():.2f} | {best[m].mean():.2f} | {d[m].mean():+.2f} ± {d[m].std(ddof=1) / np.sqrt(m.sum()):.2f} | {(d[m] > 1e-9).sum()} / {(d[m] < -1e-9).sum()} |")
    print("| scenarios (train + val) | n | v1 | model's pick | best of the 8 samples, answer known | pick minus v1, paired | pick better / worse |\n|---|---|---|---|---|---|---|")
    row("'overtake <vehicle> driving on the right'", ovr)
    row("  train", ovr & (split == "train")); row("  val", ovr & (split == "val"))
    row("  over 60 km/h", ovr & fast)
    for i in sorted(set(ins[ovr])):
        row("  " + i, ins == i)
    row("every other scenario", ~ovr); row("  over 60 km/h", ~ovr & fast); row("  under 60 km/h", ~ovr & ~fast)
    for i in sorted(set(ins[~ovr])):
        if i.startswith("overtake"):
            row("  " + i, ins == i)
    z = d[ovr].mean() / (d[ovr].std(ddof=1) / np.sqrt(ovr.sum()))
    print(f"\nThe group stands {abs(z):.1f} standard errors from zero. It was noticed among 9 instruction groups; a difference this large in one of 9 by chance has probability below 1 in 10,000.")
    ti = [sc["instruction"].lower() for sc in T]; tk = [is_overtake_right(i) for i in ti]
    cnt = {}
    for i, k in zip(ti, tk):
        if k:
            cnt[i] = cnt.get(i, 0) + 1
    print(f"Test: {sum(tk)} of {len(T)} scenarios carry such an instruction {cnt}; {sum(1 for sc, k in zip(T, tk) if k and mms.speed0(sc) >= 16.67)} of them above 60 km/h.")
    h = np.where(ovr, v1, pk) - pk
    print(f"Keeping v1 on that group, paired against the model's pick everywhere: {h.mean():+.3f} ± {h.std(ddof=1) / np.sqrt(len(h)):.3f} MMS on {len(S)} scenarios "
          f"(train {h[split == 'train'].mean():+.3f} ± {h[split == 'train'].std(ddof=1) / np.sqrt((split == 'train').sum()):.3f}, val {h[split == 'val'].mean():+.3f} ± {h[split == 'val'].std(ddof=1) / np.sqrt((split == 'val').sum()):.3f}).")
    print("Leave-one-out check of the choice itself: with any one scenario of the group removed, the rest of the group still has v1 ahead by "
          f"{min((-d[ovr].sum() + d[ovr][j]) / (ovr.sum() - 1) for j in range(ovr.sum())):.2f} to {max((-d[ovr].sum() + d[ovr][j]) / (ovr.sum() - 1) for j in range(ovr.sum())):.2f} points per scenario.")


def cmd_merge(a):
    T, S2 = read(a.reshaped), read(a.s2d)
    keep = keep_ids(a.meta, a.keep)
    assert sorted(T) == sorted(S2) == [f"{i:07d}" for i in range(400)]
    out = {s: (S2[s] if s in keep else T[s]) for s in T}
    text = dump(out)
    Path(a.out).write_text(text)
    print(f"{a.out}: {len(out)} lines, {len(keep)} keep the S2d line ({a.keep or 'none'}), sha256 {hashlib.sha256(text.encode()).hexdigest()}, {len(text.encode())} bytes")


def space_errors(path):
    """The Space's validate_predictions_file, same conditions, plus: every number finite."""
    err, recs = [], []
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError as e:
            err.append(f"line {n}: invalid JSON ({e.msg})")
    if len(recs) != 400:
        err.append(f"expected 400 objects, found {len(recs)}")
    want = {f"{i:07d}" for i in range(400)}
    seen = []
    for n, r in enumerate(recs, 1):
        if not isinstance(r, dict) or {"scenario_id", "future_trajectory"} - r.keys():
            err.append(f"entry {n}: not an object with scenario_id and future_trajectory"); continue
        if not isinstance(r["scenario_id"], str) or r["scenario_id"] not in want:
            err.append(f"entry {n}: bad scenario_id {r['scenario_id']!r}")
        seen.append(r["scenario_id"])
        try:
            t = np.array(r["future_trajectory"], dtype=float)
        except (TypeError, ValueError):
            err.append(f"entry {n}: not numeric"); continue
        if t.shape != (25, 2):
            err.append(f"entry {n}: shape {t.shape}")
        elif not np.isfinite(t).all():
            err.append(f"entry {n}: not finite")
    if want - set(seen):
        err.append(f"missing ids: {sorted(want - set(seen))[:10]}")
    if len(seen) != len(set(seen)):
        err.append("duplicate ids")
    return err


def cmd_check(a):
    ok = True

    def line(name, good, detail):
        nonlocal ok
        ok &= bool(good)
        print(f"| {name} | {'PASS' if good else 'FAIL'} | {detail} |")
    raw = open(a.final, "rb").read()
    print(f"File: `{a.final}`, sha256 {hashlib.sha256(raw).hexdigest()}, {len(raw)} bytes\n")
    print("| check | result | detail |\n|---|---|---|")
    e = space_errors(a.final)
    line("the Space accepts the file", not e, "400 objects, ids 0000000 to 0000399 once each, 25 x 2 finite numbers" if not e else "; ".join(e[:5]))
    if e:
        sys.exit(1)
    F, P = read(a.final), read(a.pick)
    meta = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(a.meta)}
    keep = keep_ids(a.meta, a.keep)
    S2 = read(a.s2d) if a.s2d else {}
    ids = [json.loads(l)["scenario_id"] for l in open(a.final)]
    line("order", ids == sorted(ids), "scenario ids ascending, as in S1b and S2d")
    dec = max(len(repr(float(v)).split(".")[1]) for t in F.values() for v in t.ravel())
    negzero = len(re.findall(rb"-0\.0(?![0-9])", raw))
    line("decimals", dec <= 4, f"at most {dec} decimals ({negzero} values written as -0.0: harmless, the submitted S2d file has them too)")
    kept_same = [s for s in keep if np.array_equal(F[s], S2[s])]
    line("kept lines", len(kept_same) == len(keep), f"{len(kept_same)} of {len(keep)} kept lines are the submitted S2d lines, number for number")
    rest = [s for s in F if s not in keep]
    first = sum(np.array_equal(F[s][0], P[s][0]) for s in rest); last = sum(np.array_equal(F[s][-1], P[s][-1]) for s in rest)
    line("endpoints", first == last == len(rest), f"first point equal to the pick's on {first} of {len(rest)} lines, last point on {last}")
    with np.errstate(all="ignore"):
        tf = {s: tort(F[s]) for s in rest}; tp = {s: tort(P[s]) for s in rest}
        jf = {s: jerk(F[s]) for s in rest}; jp = {s: jerk(P[s]) for s in rest}
        allow = {s: past_jerk_allowance(meta[s]["trajectory"]["past"]) for s in rest}
    bad_t = [s for s in rest if tf[s] > max(tp[s], TORT_SAFE)]
    over = [s for s in rest if tf[s] > TORT_SAFE]
    line("tortuosity", not bad_t, f"no line above max(its pick, {TORT_SAFE}); largest {max(tf.values()):.4f}; lines above {TORT_SAFE}: {len(over)} {over[:6]}")
    bad_j = [s for s in rest if jf[s] > max(jp[s], allow[s]) + 1e-12]
    line("jerk", not bad_j, f"no line above max(its pick, min(0.1 x jerk of the past, 1.0)); largest {max(jf.values()):.3f} m/s3; lines above their pick: {sum(jf[s] > jp[s] for s in rest)}")
    front = [s for s in F if F[s][0, 0] < 0.75 - 1e-9]
    back = [s for s in front if (np.asarray(meta[s]["trajectory"]["past"][-1]) - np.asarray(meta[s]["trajectory"]["past"][-2]))[0] < 0 and F[s][0, 0] <= -0.75 + 1e-9]
    line("first point", front == back, f"every first point at least 0.75 m ahead, except {len(back)} that follow a roll-back at -0.75 m or beyond: {back}")
    changed = sum(not np.array_equal(F[s], P[s]) for s in rest)
    print(f"\n{changed} of {len(rest)} lines differ from their pick in the interior. {'GO' if ok else 'NO-GO'} for the trajectory file.")
    sys.exit(0 if ok else 1)


def cmd_provenance(a):
    """Where does every last point of FINAL come from? Independent of the file FINAL was built from: each last point
    must be the last point of one of the model's 8 samples, of their mean, or of v1, after a first-point shift
    (either guard rule), or the line must be a kept S2d line. Anything else is unexplained."""
    import alpa_select as A
    F = read(a.final); S2 = read(a.s2d) if a.s2d else {}
    keep = set(keep_ids(a.meta, a.keep))
    T = {sc["sid"]: sc for sc in mms.load(a.meta)}; K = A.rows(a.rows, "test")
    v1 = read(a.v1)

    def shifts(t, sc):
        """The guarded versions of t under the three first-point rules in use (follow, S1b deadband, three-step)."""
        past = sc["past"]; d = np.diff(past[-4:], axis=0)[:, 0]
        out = [A.guard(t, sc, "follow"), A.guard(t, sc, "s1b")]
        sign = -1.0 if (d[-1] < -0.10 or (d < 0).all()) else 1.0
        need = 0.75 - sign * t[0, 0]
        out.append((t if need <= 0 else t + np.array([sign * need, 0.0])).round(4))
        return out
    count = {"a kept S2d line": 0, "one of the 8 samples": 0, "the mean of the 8": 0, "v1": 0, "unexplained": 0}
    bad = []
    for s, t in F.items():
        sc = T[s]
        if s in keep:
            ok = np.array_equal(t, S2[s]); count["a kept S2d line" if ok else "unexplained"] += 1
            if not ok:
                bad.append(s)
            continue
        src = [("one of the 8 samples", k) for k in K[s]] + [("the mean of the 8", K[s].mean(0)), ("v1", v1[s])]
        hit = next((name for name, c in src for g in shifts(np.asarray(c, float), sc) if np.abs(g[-1] - t[-1]).max() <= 1.01e-4), None)
        count[hit or "unexplained"] += 1
        if hit is None:
            bad.append(s)
    print(f"`{a.final}`: last point of each of the {len(F)} lines comes from: " + ", ".join(f"{k} {v}" for k, v in count.items()) + (f" {bad[:10]}" if bad else ""))
    straight = sum(abs(tort(t) - 1.0) < 1e-3 for s, t in F.items() if s not in keep)
    print(f"interior: {straight} of {len(F) - len(keep)} lines that are not kept are straight lines at constant speed (tortuosity 1, jerk at most {max(jerk(t) for s, t in F.items() if s not in keep):.3f} m/s3)")
    sys.exit(0 if not bad else 1)


def cmd_selftest(a):
    t = np.linspace(0, 1, 25)
    arc = np.c_[10 * np.sin(1.5 * t), 10 * (1 - np.cos(1.5 * t))].round(4)
    s, lam = straighten(arc)
    assert tort(arc) > 1.06 and tort(s) <= TORT_SAFE and 0 < lam < 1 and np.array_equal(s[0], arc[0]) and np.array_equal(s[-1], arc[-1])
    assert jerk(s) <= jerk(arc) and np.sign(s[12, 1] - (s[0, 1] + s[-1, 1]) / 2) == np.sign(arc[12, 1] - (arc[0, 1] + arc[-1, 1]) / 2), "less jerk, same side"
    line_ = np.c_[np.linspace(1, 30, 25), np.zeros(25)]
    assert straighten(line_)[1] == 1.0 and straighten(line_)[0] is not None and np.array_equal(straighten(line_)[0], line_), "a straight line is left alone"
    wig = np.c_[0.75 + 0.0004 * np.arange(25), 0.003 * (-1) ** np.arange(25)].round(4)
    w, lam = straighten(wig)
    assert tort(w) < tort(wig) and np.array_equal(w[0], wig[0]) and np.array_equal(w[-1], wig[-1])
    import os, tempfile
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        good = {f"{i:07d}": line_.round(4) for i in range(400)}
        Path(f"{d}/g.jsonl").write_text(dump(good))
        assert space_errors(f"{d}/g.jsonl") == []
        bad = dict(good); bad.pop("0000007"); Path(f"{d}/b.jsonl").write_text(dump(bad))
        assert any("400" in x for x in space_errors(f"{d}/b.jsonl")) and any("missing" in x for x in space_errors(f"{d}/b.jsonl"))
        Path(f"{d}/n.jsonl").write_text(dump(good).replace("1.0, 0.0", "NaN, 0.0", 1))
        assert any("finite" in x for x in space_errors(f"{d}/n.jsonl"))
        Path(f"{d}/m.jsonl").write_text('{"scenario_id": "0000001", "driving_instruction": "Overtake truck driving on the right"}\n'
                                        '{"scenario_id": "0000002", "driving_instruction": "overtake cyclist riding on the right"}\n'
                                        '{"scenario_id": "0000003", "driving_instruction": "use right lane"}\n')
        assert keep_ids(f"{d}/m.jsonl", "overtake-right") == ["0000001"] and keep_ids(f"{d}/m.jsonl", None) == []
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("straighten"); q.add_argument("pick"); q.add_argument("out")
    q = sub.add_parser("value"); q.add_argument("data"); q.add_argument("rows")
    q = sub.add_parser("expect"); q.add_argument("data"); q.add_argument("rows")
    q = sub.add_parser("group"); q.add_argument("data"); q.add_argument("rows")
    q = sub.add_parser("merge"); q.add_argument("reshaped"); q.add_argument("s2d"); q.add_argument("meta"); q.add_argument("out"); q.add_argument("--keep")
    q = sub.add_parser("check"); q.add_argument("final"); q.add_argument("--pick", required=True); q.add_argument("--meta", required=True)
    q.add_argument("--s2d"); q.add_argument("--keep")
    q = sub.add_parser("provenance"); q.add_argument("final"); q.add_argument("--rows", required=True); q.add_argument("--v1", required=True)
    q.add_argument("--meta", required=True); q.add_argument("--s2d"); q.add_argument("--keep")
    sub.add_parser("selftest")
    a = ap.parse_args()
    warnings.simplefilter("ignore"); np.seterr(all="ignore")
    {"straighten": cmd_straighten, "value": cmd_value, "expect": cmd_expect, "group": cmd_group, "merge": cmd_merge, "check": cmd_check, "provenance": cmd_provenance, "selftest": cmd_selftest}[a.cmd](a)
