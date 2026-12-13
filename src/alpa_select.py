"""Pick one trajectory per scenario from the 8 Alpamayo2-Super samples. Runs no model.

M[c, k] is the official MMS of guarded candidate c if sample k were the expert and the only reference.
vote(c) is the mean of M[c, k] over the samples: the MMS that c expects if the expert is one of the samples.

  python alpa_select.py repro DATA ROWS --ref REF_DIR [--v1-test PLAN.jsonl]
  python alpa_select.py rules DATA ROWS
  python alpa_select.py describe DATA ROWS
  python alpa_select.py write DATA ROWS --rule NAME --out DIR [--guard follow|s1b]
  python alpa_select.py selftest

DATA holds train.jsonl, val.jsonl, test.jsonl. ROWS holds alpa_<split>_shard*.jsonl.
"""
import argparse, glob, hashlib, itertools, json, sys, warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fastmms, mms, planner  # noqa: E402
from srac_official import classify_steering_by_lateral_offset  # noqa: E402

SIDE = {"turn left": "left", "u-turn": "left", "use left lane": "left", "turn right": "right", "use right lane": "right"}
MATCH = 9.0
RULES = ("endmed", "vote", "centre", "instr")


def rows(d, split, arm="nav"):
    out = {}
    for p in sorted(glob.glob(f"{d}/alpa_{split}_shard*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if r["arm"] == arm:
                out[r["scenario_id"]] = np.asarray(r["samples"], float)
    return out


def guard(t, sc, rule="follow"):
    """First-point guard, then 4 decimals, as the file holds it. follow: any roll-back; s1b: only below -0.10 m."""
    g = mms.s1b_guard(np.asarray(t, float), sc) if rule == "s1b" else mms.case1_guard(np.asarray(t, float), sc)
    return np.asarray(g, float).round(4)


def as_written(t, sc, rule):
    """The same numbers in the bytes of the reference files. Their roll-back route adds 0.0 to y on shifted lines, which turns
    -0.0 into 0.0; their S1b route does not. Only the sign of zero differs."""
    g = guard(t, sc, rule)
    if rule == "follow" and not np.array_equal(g, np.asarray(t, float).round(4)):
        g = g + 0.0
    return g


def v1_plan(sc):
    return planner.plan(sc).round(4)


def alpa_baselines(S, v1):
    """The five baseline selectors of the reference run, same arithmetic."""
    D = np.linalg.norm(S[:, None] - S[None], axis=-1).mean(-1)
    em = np.median(S[:, -1], axis=0)
    return dict(s0=S[0], medoid=S[int(D.sum(1).argmin())], mean=S.mean(0),
                endmed=S[int(np.linalg.norm(S[:, -1] - em, axis=1).argmin())],
                nearv1=S[int(np.linalg.norm(S[:, -1] - v1[-1], axis=1).argmin())])


def vote_matrix(C, S, sc):
    """M[c, k] for guarded candidates C (n, 25, 2) and raw samples S (K, 25, 2). nan (a degenerate sample) counts as unmatched."""
    M = np.empty((len(C), len(S)))
    for k, e in enumerate(S):
        M[:, k] = fastmms.score_many(fastmms.Ctx(dict(past=sc["past"], refs={"expert_like": e})), C)
    return np.nan_to_num(M, nan=3.5)


def side(t):
    """left / right / straight: the benchmark's steering classifier on the 25 points with the pose at t=0 in front.
    A sample that moves less than 1 m has no direction."""
    if np.linalg.norm(t[-1]) < 1.0:
        return "straight"
    p = np.vstack([[0.0, 0.0], t])
    with np.errstate(all="ignore"):
        c = classify_steering_by_lateral_offset(p[:, 0], p[:, 1])
    return "left" if "left" in c else ("right" if "right" in c else "straight")


def pick_vote(S, sc, grule):
    """(index of the sample with the highest vote, M, votes). Ties: nearest to the median endpoint, then lowest index."""
    M = vote_matrix(np.stack([guard(s, sc, grule) for s in S]), S, sc)
    v = M.mean(1)
    d = np.linalg.norm(S[:, -1] - np.median(S[:, -1], axis=0), axis=1)
    return min(range(len(S)), key=lambda c: (-round(float(v[c]), 9), float(d[c]), c)), M, v


def pick_centre(S, sc, grule):
    """Rule 2: the mean of the winner's supporters if its vote is at least the winner's, else the winner."""
    w, M, v = pick_vote(S, sc, grule)
    centre = S[M[w] >= MATCH].mean(0)
    vc = float(vote_matrix(guard(centre, sc, grule)[None], S, sc).mean())
    return (centre, "centre") if vc >= v[w] - 1e-12 else (S[w], "winner")


def keep_by_instruction(S, instruction):
    want = SIDE.get(instruction.lower())
    keep = np.array([side(s) == want for s in S]) if want else np.zeros(len(S), bool)
    return keep if keep.any() else np.ones(len(S), bool)


def apply(rule, S, sc, grule):
    """The raw (unguarded) trajectory a rule picks."""
    if rule == "endmed":
        return alpa_baselines(S, S[0])["endmed"]
    if rule == "vote":
        return S[pick_vote(S, sc, grule)[0]]
    if rule == "centre":
        return pick_centre(S, sc, grule)[0]
    if rule == "instr":
        return pick_centre(S[keep_by_instruction(S, sc["instruction"])], sc, grule)[0]
    raise ValueError(rule)


def chord(t):
    """Same first and last point, straight line, constant speed: zero jerk, tortuosity 1. No comfort penalty possible."""
    return (t[0] + np.linspace(0, 1, len(t))[:, None] * (t[-1] - t[0])).round(4)


def paired(d):
    d = np.asarray(d, float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def type_mix(d, types):
    """Mean weighted to the test set's mix of scenario types (mms.TEST_COUNTS), types as strata for the error."""
    d, types = np.asarray(d, float), np.asarray(types)
    have = [t for t in range(7) if (types == t).any()]
    w = np.array([mms.TEST_COUNTS[t] for t in have], float); w /= w.sum()
    m = sum(wi * d[types == t].mean() for wi, t in zip(w, have))
    se = np.sqrt(sum(wi ** 2 * d[types == t].var(ddof=1) / (types == t).sum() for wi, t in zip(w, have) if (types == t).sum() > 1))
    return float(m), float(se)


def stratum(sc):
    v = mms.speed0(sc)
    return planner.igroup(sc["instruction"]), ("slow" if v < 2.5 else "under 30" if v < 8.33 else "30 to 60" if v < 16.67 else "over 60")


def strata_mix(d, S, T, n_boot=2000, seed=0):
    """Mean of d over scenarios S re-weighted to the test set T's mix of instruction group x speed class. A test
    stratum without a labelled scenario takes its instruction group's mean, or the overall mean. Bootstrap error."""
    d = np.asarray(d, float)
    key = [stratum(sc) for sc in S]
    tk = [stratum(sc) for sc in T]

    def est(idx):
        by, byg = {}, {}
        for i in idx:
            by.setdefault(key[i], []).append(d[i]); byg.setdefault(key[i][0], []).append(d[i])
        all_mean = d[idx].mean()
        return float(np.mean([np.mean(by[k]) if k in by else (np.mean(byg[k[0]]) if k[0] in byg else all_mean) for k in tk]))
    rng = np.random.default_rng(seed)
    boots = [est(rng.integers(0, len(d), len(d))) for _ in range(n_boot)]
    return est(np.arange(len(d))), float(np.std(boots, ddof=1))


def load(data, rowsdir, split):
    S = [sc for sc in mms.scorable(mms.load(f"{data}/{split}.jsonl"))]
    R = rows(rowsdir, split)
    missing = [sc["sid"] for sc in S if sc["sid"] not in R]
    assert not missing, f"{split}: {len(missing)} scenarios without samples, e.g. {missing[:5]}"
    return S, [R[sc["sid"]] for sc in S]


def score(t, sc, grule):
    return mms.score(guard(t, sc, grule), sc)


def cmd_repro(a):
    ok = True
    for split in ("train", "val"):
        S, K = load(a.data, a.rows, split)
        for grule, tag in (("s1b", "s1b"), ("follow", "orig")):
            ref = json.load(open(f"{a.ref}/eval_{split}_nav_{tag}.json"))
            v1 = [guard(v1_plan(sc), sc, grule) for sc in S]
            mine = {"v1": np.mean([mms.score(t, sc) for t, sc in zip(v1, S)])}
            per = {k: [] for k in ("s0", "medoid", "mean", "endmed", "nearv1", "oracle")}
            for sc, k8, t1 in zip(S, K, v1):
                for name, t in alpa_baselines(k8, t1).items():
                    per[name].append(score(t, sc, grule))
                per["oracle"].append(max(score(t, sc, grule) for t in k8))
            mine.update({k: np.mean(v) for k, v in per.items()})
            diff = {k: mine[k] - ref[k]["mean"] for k in mine}
            good = all(abs(x) < 6e-4 for x in diff.values()) and ref["n"] == len(S)
            ok &= good
            print(f"{split:5s} guard {tag:4s} n={len(S)}: " + ", ".join(f"{k} {mine[k]:.3f}" for k in mine)
                  + f" | largest difference to the reference file {max(abs(x) for x in diff.values()):.4f} -> {'SAME' if good else 'DIFFERENT'}")
    T = mms.load(f"{a.data}/test.jsonl"); R = rows(a.rows, "test")
    v1t = {json.loads(l)["scenario_id"]: np.asarray(json.loads(l)["future_trajectory"], float) for l in open(a.v1_test)} if a.v1_test else None
    for sel in ("endmed", "nearv1"):
        if sel == "nearv1" and v1t is None:
            continue
        for grule, tag in (("follow", "orig"), ("s1b", "s1b")):
            text = "".join(json.dumps({"scenario_id": sc["sid"], "future_trajectory": as_written(
                alpa_baselines(R[sc["sid"]], v1t[sc["sid"]] if v1t else R[sc["sid"]][0])[sel], sc, grule).tolist()}) + "\n"
                for sc in sorted(T, key=lambda s: s["sid"]))
            theirs = open(f"{a.ref}/alpa_test_{sel}_{tag}.jsonl", "rb").read()
            same = text.encode() == theirs
            ok &= same
            print(f"test {sel} guard {tag}: rebuilt sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]}, reference {hashlib.sha256(theirs).hexdigest()[:16]} -> "
                  f"{'BYTE-IDENTICAL' if same else 'DIFFERENT'}")
    print("REPRO " + ("OK" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


def cmd_rules(a):
    G = "follow"
    D = {sp: load(a.data, a.rows, sp) for sp in ("train", "val")}
    T = mms.load(f"{a.data}/test.jsonl")
    S = D["train"][0] + D["val"][0]; K = D["train"][1] + D["val"][1]
    n_tr = len(D["train"][0]); split = np.array(["train"] * n_tr + ["val"] * len(D["val"][0]))
    types = np.array([sc["type"] for sc in S])
    v1g = [guard(v1_plan(sc), sc, G) for sc in S]
    sv1 = np.array([mms.score(t, sc) for t, sc in zip(v1g, S)])
    picks = {r: [apply(r, k8, sc, G) for k8, sc in zip(K, S)] for r in RULES}
    sc_ = {r: np.array([score(t, sc, G) for t, sc in zip(picks[r], S)]) for r in RULES}
    each = np.array([[score(t, sc, G) for t in k8] for k8, sc in zip(K, S)])
    oracle = each.max(1)
    print(f"All numbers: official MMS, first-point rule that follows a roll-back, trajectory as written (4 decimals). "
          f"train {n_tr}, val {len(S) - n_tr}, pooled {len(S)}.\n")
    print("## A. Against planner v1\n")
    print("| trajectory | train | val | pooled | pooled gain over v1 | weighted to the test mix of types | better / worse than v1 |\n|---|---|---|---|---|---|---|")
    for name, x in [("v1", sv1)] + [(r, sc_[r]) for r in RULES] + [("best of 8, answer known", oracle)]:
        d, se = paired(x - sv1); dm, sem = type_mix(x - sv1, types)
        print(f"| {name} | {x[split == 'train'].mean():.3f} | {x[split == 'val'].mean():.3f} | {x.mean():.3f} | {d:+.3f} ± {se:.3f} | {dm:+.3f} ± {sem:.3f} | "
              f"{(x > sv1 + 1e-9).sum()} / {(x < sv1 - 1e-9).sum()} |")
    print("\n## B. The three rules against the incumbent `endmed` (adoption: largest pooled gain, if above 2 standard errors)\n")
    print("| rule | pooled paired gain | in standard errors | weighted to the test mix | train | val | lines that differ from endmed | better / worse |\n|---|---|---|---|---|---|---|---|")
    base = sc_["endmed"]; best = None
    for r in RULES[1:]:
        dd = sc_[r] - base; d, se = paired(dd); dm, sem = type_mix(dd, types)
        dt, set_ = paired(dd[split == "train"]); dv, sev = paired(dd[split == "val"])
        diff = sum(not np.array_equal(guard(p, sc, G), guard(q, sc, G)) for p, q, sc in zip(picks[r], picks["endmed"], S))
        print(f"| {r} | {d:+.3f} ± {se:.3f} | {d / se if se else 0:+.2f} | {dm:+.3f} ± {sem:.3f} | {dt:+.3f} ± {set_:.3f} | {dv:+.3f} ± {sev:.3f} | "
              f"{diff} of {len(S)} | {(dd > 1e-9).sum()} / {(dd < -1e-9).sum()} |")
        if se and d / se > 2 and (best is None or d > best[1]):
            best = (r, d)
    print(f"\n**Verdict by the rule written before scoring: {'ADOPT ' + best[0] if best else 'endmed stays'}.**")
    chosen = best[0] if best else "endmed"

    print("\n## C. Where the gain is: by instruction group (pooled)\n")
    print("| instruction group | n | share of test | v1 | endmed | " + " | ".join(RULES[1:]) + " | best of 8 |\n|---|---|---|---|---|" + "---|" * len(RULES[1:]) + "---|")
    ig = np.array([planner.igroup(sc["instruction"]) for sc in S]); tig = [planner.igroup(sc["instruction"]) for sc in T]
    for g in sorted(set(ig), key=lambda g: -(ig == g).sum()):
        m = ig == g
        print(f"| {g} | {m.sum()} | {tig.count(g) / len(T):.0%} | {sv1[m].mean():.2f} | {base[m].mean():.2f} | "
              + " | ".join(f"{sc_[r][m].mean():.2f}" for r in RULES[1:]) + f" | {oracle[m].mean():.2f} |")
    print("\nOutcome of each plan (pooled): share of scenarios\n")
    print("| trajectory | expert match (9 or more) | wrong-speed band (5 to 9) | 3.5 to 5 | floor 3.5 | below 3.5 | zero |\n|---|---|---|---|---|---|---|")
    for name, x in [("v1", sv1), ("endmed", base), (chosen, sc_[chosen]), ("best of 8", oracle)]:
        b = [(x >= 9).mean(), ((x >= 5) & (x < 9)).mean(), ((x > 3.5 + 1e-9) & (x < 5)).mean(), (np.abs(x - 3.5) < 1e-9).mean(),
             ((x < 3.5 - 1e-9) & (x > 0)).mean(), (x == 0).mean()]
        print(f"| {name} | " + " | ".join(f"{v:.1%}" for v in b) + " |")

    print("\n## D. Comfort penalties on the picks: the same first and last point joined by a straight line at constant speed\n")
    for r in ("endmed", chosen) if chosen != "endmed" else ("endmed",):
        ch = np.array([mms.score(chord(guard(p, sc, G)), sc) for p, sc in zip(picks[r], S)])
        d, se = paired(ch - sc_[r])
        print(f"- {r}: straight line scores {ch.mean():.3f} against {sc_[r].mean():.3f} for the model's own path: {d:+.3f} ± {se:.3f}; "
              f"higher on {(ch > sc_[r] + 1e-9).sum()} scenarios, lower on {(ch < sc_[r] - 1e-9).sum()}.")

    print("\n## E. Hedge: keep v1's line where v1 already ends inside the pick's window\n")
    print("| pick | lines changed, train + val | lines changed, test | MMS | gain over v1 | share of the full gain kept |\n|---|---|---|---|---|---|")
    Kt = rows(a.rows, "test")
    for r in dict.fromkeys(("endmed", chosen)):
        keep = np.array([vote_matrix(v[None], p[None], sc)[0, 0] >= MATCH for v, p, sc in zip(v1g, picks[r], S)])
        h = np.where(keep, sv1, sc_[r])
        keep_t = [vote_matrix(guard(v1_plan(sc), sc, G)[None], apply(r, Kt[sc["sid"]], sc, G)[None], sc)[0, 0] >= MATCH for sc in T]
        d, se = paired(h - sv1); full = (sc_[r] - sv1).mean()
        print(f"| {r} | {(~keep).sum()} of {len(S)} ({(~keep).mean():.0%}) | {len(T) - sum(keep_t)} of {len(T)} ({1 - np.mean(keep_t):.0%}) | {h.mean():.3f} | {d:+.3f} ± {se:.3f} | {d / full:.0%} |")
        d2, se2 = paired(h - sc_[r])
        print(f"|   hedge minus full {r} | | | | {d2:+.3f} ± {se2:.3f} | |")

    print("\n## F. Would more samples help? Mean MMS of the pick from every subset of the 8 samples (pooled)\n")
    print("| samples used | endmed | vote |\n|---|---|---|")
    for m in (1, 2, 4, 8):
        tot = {"endmed": [], "vote": []}
        for k8, sc, e in zip(K, S, each):
            Mfull = vote_matrix(np.stack([guard(s, sc, G) for s in k8]), k8, sc)
            for sub in itertools.combinations(range(8), m):
                sub = list(sub); ends = k8[sub, -1]
                dmed = np.linalg.norm(ends - np.median(ends, axis=0), axis=1)
                tot["endmed"].append(e[sub[int(dmed.argmin())]])
                v = Mfull[np.ix_(sub, sub)].mean(1)
                tot["vote"].append(e[sub[min(range(m), key=lambda c: (-round(float(v[c]), 9), float(dmed[c]), c))]])
        print(f"| {m} | {np.mean(tot['endmed']):.3f} | {np.mean(tot['vote']):.3f} |")

    print("\n## G. What to expect on test\n")
    for grule, label in (("s1b", "S1b's first-point rule (what scored 4.91)"),):
        v1s = np.array([mms.score(guard(v1_plan(sc), sc, grule), sc) for sc in S])
        e, se = strata_mix(v1s, S, T)
        print(f"- Check of the estimator on the one known number: v1 with {label}, train + val re-weighted to the test mix of "
              f"instruction group x speed class: {e:.2f} ± {se:.2f}. Official: 4.91.")
    print("\n| pick | pooled gain over v1 | re-weighted to the test mix (instruction x speed) | train alone | val alone | expected test MMS = 4.91 + re-weighted gain |\n|---|---|---|---|---|---|")
    for r in dict.fromkeys(("endmed", chosen)):
        dd = sc_[r] - sv1; d, se = paired(dd); e, see = strata_mix(dd, S, T)
        dt, set_ = paired(dd[split == "train"]); dv, sev = paired(dd[split == "val"])
        print(f"| {r} | {d:+.3f} ± {se:.3f} | {e:+.3f} ± {see:.3f} | {dt:+.3f} ± {set_:.3f} | {dv:+.3f} ± {sev:.3f} | {4.91 + e:.2f} ± {np.hypot(see, 0.0):.2f} |")
    print("\nThe gain above is against v1 with the same first-point rule. The error is the sampling error of 599 labelled scenarios. "
          "It does not include how far train and val differ from test: for v1 itself train was 0.3 above and val 0.9 below the official number.")


def cmd_describe(a):
    """Where the model's pick (endmed) gains and loses against v1. A description of two fixed trajectories per scenario:
    no rule is scored or chosen here."""
    G = "follow"
    D = {sp: load(a.data, a.rows, sp) for sp in ("train", "val")}
    T = mms.load(f"{a.data}/test.jsonl")
    S = D["train"][0] + D["val"][0]; K = D["train"][1] + D["val"][1]
    split = np.array(["train"] * len(D["train"][0]) + ["val"] * len(D["val"][0]))
    v1 = [guard(v1_plan(sc), sc, G) for sc in S]
    em = [guard(apply("endmed", k8, sc, G), sc, G) for k8, sc in zip(K, S)]
    s1 = np.array([mms.score(t, sc) for t, sc in zip(v1, S)]); s2 = np.array([mms.score(t, sc) for t, sc in zip(em, S)])
    best8 = np.array([max(score(t, sc, G) for t in k8) for k8, sc in zip(K, S)])
    d = s2 - s1

    def err(t, sc):
        """(lengthwise, sideways) distance of the endpoint from the expert's, in the expert's end frame, and the two windows."""
        c = fastmms.Ctx(sc); e = t[-1] - c.ends[0]
        return c.c[0] * e[0] + c.s[0] * e[1], -c.s[0] * e[0] + c.c[0] * e[1], c.tlon, c.tlat
    E1 = np.array([err(t, sc) for t, sc in zip(v1, S)]); E2 = np.array([err(t, sc) for t, sc in zip(em, S)])
    dist = np.array([np.linalg.norm(sc["refs"]["expert_like"][-1]) for sc in S])

    def table(title, key, tkey):
        print(f"\n## {title}\n")
        print("| group | n | share of test | v1 | model's pick | pick minus v1, paired | in standard errors | train | val | best of 8 | v1 inside the expert's window: lengthwise, sideways | pick: lengthwise, sideways | pick's lengthwise error, median |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for g in sorted(set(key), key=lambda g: -(key == g).sum()):
            m = key == g
            if m.sum() < 5:
                continue
            dm, se = paired(d[m])
            parts = []
            for sp in ("train", "val"):
                mm = m & (split == sp)
                parts.append(f"{d[mm].mean():+.2f} ± {d[mm].std(ddof=1) / np.sqrt(mm.sum()):.2f} (n={mm.sum()})" if mm.sum() > 1 else f"n={mm.sum()}")
            ins = lambda E: f"{(np.abs(E[m, 0]) <= E[m, 2]).mean():.0%}, {(np.abs(E[m, 1]) <= E[m, 3]).mean():.0%}"
            print(f"| {g} | {m.sum()} | {np.mean([k == g for k in tkey]):.0%} | {s1[m].mean():.2f} | {s2[m].mean():.2f} | {dm:+.2f} ± {se:.2f} | {dm / se:+.1f} | "
                  f"{parts[0]} | {parts[1]} | {best8[m].mean():.2f} | {ins(E1)} | {ins(E2)} | {np.median(E2[m, 0]):+.1f} m ({np.median(E2[m, 0] / np.maximum(dist[m], 1.0)):+.1%} of the expert's distance) |")
    ig = np.array([planner.igroup(sc["instruction"]) for sc in S])
    table("By instruction group", ig, [planner.igroup(sc["instruction"]) for sc in T])
    sp_ = np.array([stratum(sc)[1] + " km/h" if stratum(sc)[1] != "slow" else "under 2.5 m/s" for sc in S])
    table("By speed at t = 0", sp_, [stratum(sc)[1] + " km/h" if stratum(sc)[1] != "slow" else "under 2.5 m/s" for sc in T])
    ty = np.array([mms.TYPES[sc["type"]] for sc in S])
    table("By scenario type", ty, [mms.TYPES[sc["type"]] for sc in T])
    print("\n## Comfort penalties on the model's pick, against the reference the metric compares it with\n")
    rows_ = []
    for t, sc in zip(em, S):
        c = fastmms.Ctx(sc)
        diff = t[-1][None] - c.ends
        dlon = np.abs(c.c * diff[:, 0] + c.s * diff[:, 1]); dlat = np.abs(-c.s * diff[:, 0] + c.c * diff[:, 1])
        sim = np.minimum(np.where(dlat > c.tlat, np.maximum(0, 1 - (dlat - c.tlat) / c.tlat), 1.0), np.where(dlon > c.tlon, np.maximum(0, 1 - (dlon - c.tlon) / c.tlon), 1.0))
        b = int(sim.argmax())
        j, o = fastmms.compute_average_jerk(t), fastmms.compute_tortuosity(t)
        rows_.append((j, c.jerk[b], (j - c.jerk[b]) / c.jerk[b] > 0.44, o, c.tort[b], (o - c.tort[b]) / c.tort[b] > 0.06))
    R_ = np.array(rows_, float)
    jv = np.array([fastmms.compute_average_jerk(t) for t in v1])
    print(f"- jerk penalty on {int(R_[:, 2].sum())} of {len(S)} picks, tortuosity penalty on {int(R_[:, 5].sum())}, both on {int((R_[:, 2] * R_[:, 5]).sum())}.")
    print(f"- mean jerk, m/s3: model's pick median {np.median(R_[:, 0]):.2f} (P90 {np.percentile(R_[:, 0], 90):.2f}); its reference median {np.nanmedian(R_[:, 1]):.2f}; v1 median {np.median(jv):.2f}.")
    print(f"- picks with jerk above 1.0 m/s3: {(R_[:, 0] > 1.0).mean():.0%}. Jerk of the picks that take the jerk penalty: median {np.median(R_[R_[:, 2] > 0, 0]):.2f}, lowest {R_[R_[:, 2] > 0, 0].min():.2f}; of their references: median {np.nanmedian(R_[R_[:, 2] > 0, 1]):.2f}.")
    print(f"- tortuosity of the picks that take that penalty: {np.round(R_[R_[:, 5] > 0, 3], 3).tolist()}; of their references: {np.round(R_[R_[:, 5] > 0, 4], 3).tolist()}.")


def cmd_write(a):
    T = sorted(mms.load(f"{a.data}/test.jsonl"), key=lambda s: s["sid"]); R = rows(a.rows, "test")
    assert len(T) == 400 and [sc["sid"] for sc in T] == [f"{i:07d}" for i in range(400)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plan, traj, info = "", "", ""
    for sc in T:
        S = R[sc["sid"]]
        assert S.shape == (8, 25, 2) and np.isfinite(S).all(), sc["sid"]
        p = np.asarray(apply(a.rule, S, sc, a.guard), float).round(4) + 0.0  # + 0.0 turns -0.0 into 0.0 in the file
        g = guard(p, sc, a.guard) + 0.0
        v1 = guard(v1_plan(sc), sc, a.guard)
        _, M, v = pick_vote(S, sc, a.guard)
        own = float(vote_matrix(g[None], S, sc).mean())
        rec = dict(scenario_id=sc["sid"], rule=a.rule, vote=round(own, 3), samples_in_window=int((vote_matrix(g[None], S, sc)[0] >= MATCH).sum()),
                   v1_in_window=bool(vote_matrix(v1[None], p[None], sc)[0, 0] >= MATCH), guard_shift=round(float(g[0, 0] - p[0, 0]), 4),
                   endpoint=g[-1].tolist(), v1_endpoint=v1[-1].tolist())
        plan += json.dumps({"scenario_id": sc["sid"], "future_trajectory": p.tolist()}) + "\n"
        traj += json.dumps({"scenario_id": sc["sid"], "future_trajectory": g.tolist()}) + "\n"
        info += json.dumps(rec) + "\n"
    for name, text in (("test_plan.jsonl", plan), ("test_traj.jsonl", traj), ("test_info.jsonl", info)):
        (out / name).write_text(text)
        print(f"{out / name}: {text.count(chr(10))} lines, sha256 {hashlib.sha256(text.encode()).hexdigest()}")


def cmd_selftest(a):
    t = np.arange(1, 26) * mms.DT
    past = np.c_[10.0 * mms.DT * np.arange(-20, 1), np.zeros(21)]
    sc = dict(sid="x", type=0, instruction="use left lane", past=past, refs={})
    # Real samples have a jerk near 1 m/s3. A jerk of exactly 0 would make 4-decimal rounding count as a jerk penalty.
    x = 10.0 * t + 0.5 * np.sin(1.3 * t)
    straight = np.c_[x, np.zeros(25)]
    left = np.c_[x, 3.5 * (t / 5) ** 2]
    rng = np.random.default_rng(0)
    S = np.stack([left + rng.normal(0, 0.02, 2) * (t / 5)[:, None] for _ in range(3)] + [straight + rng.normal(0, 0.02, 2) * (t / 5)[:, None] for _ in range(5)])
    w, M, v = pick_vote(S, sc, "follow")
    assert np.allclose(np.diag(M), 10.0), "a sample fully matches itself"
    assert w >= 3 and np.isclose(v[w], (5 * 10 + 3 * 3.5) / 8), "vote: the larger group wins, 5 matches and 3 misses"
    c, how = pick_centre(S, sc, "follow")
    assert how == "centre" and np.allclose(c, S[3:].mean(0)), "centre: the mean of the 5 supporters"
    assert [side(s) for s in S] == ["left"] * 3 + ["straight"] * 5 and side(np.zeros((25, 2))) == "straight"
    assert keep_by_instruction(S, "use left lane").tolist() == [True] * 3 + [False] * 5
    assert keep_by_instruction(S, "use right lane").all() and keep_by_instruction(S, "drive straight on").all(), "no sample on that side, or no side named: no filter"
    assert np.allclose(apply("instr", S, sc, "follow"), S[:3].mean(0)), "instruction rule: the mean of the left group"
    assert np.array_equal(apply("endmed", S, sc, "follow"), alpa_baselines(S, S[0])["endmed"])
    assert vote_matrix(guard(straight, sc)[None], np.c_[10.0 * t, np.zeros(25)][None], sc)[0, 0] == 9.0, "a jerk-free reference: one comfort penalty"
    slow = dict(sc, past=np.c_[0.05 * np.arange(-20, 1), np.zeros(21)])
    g = guard(np.c_[0.01 * np.arange(1, 26), np.zeros(25)], slow)
    assert g[0, 0] == 0.75 and np.allclose(np.diff(g[:, 0]), 0.01), "guard: rigid shift to 0.75 m"
    back = dict(sc, past=np.c_[-0.05 * np.arange(-20, 1), np.zeros(21)])
    assert guard(np.zeros((25, 2)), back)[0, 0] == -0.75 and guard(np.zeros((25, 2)), back, "s1b")[0, 0] == 0.75, "follow against the S1b deadband"
    ch = chord(left)
    assert np.array_equal(ch[0], left[0].round(4)) and np.array_equal(ch[-1], left[-1].round(4)) and abs(fastmms.compute_tortuosity(ch) - 1) < 1e-9
    d = np.r_[np.ones(50), np.zeros(50)]
    assert np.isclose(type_mix(d, np.r_[np.zeros(50, int), np.full(50, 4)])[0], 68 / 193), "type mix: weights 68 and 125"
    A = [dict(instruction="turn left", past=past)] * 4 + [dict(instruction="drive straight on", past=past)] * 4
    e, _ = strata_mix(np.r_[np.ones(4), np.zeros(4)], A, [A[0]] * 3 + [A[4]], n_boot=20)
    assert np.isclose(e, 0.75), "strata mix: three quarters of the target set are the first stratum"
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("repro"); q.add_argument("data"); q.add_argument("rows"); q.add_argument("--ref", required=True); q.add_argument("--v1-test")
    q = sub.add_parser("rules"); q.add_argument("data"); q.add_argument("rows")
    q = sub.add_parser("describe"); q.add_argument("data"); q.add_argument("rows")
    q = sub.add_parser("write"); q.add_argument("data"); q.add_argument("rows"); q.add_argument("--rule", required=True, choices=RULES)
    q.add_argument("--out", required=True); q.add_argument("--guard", choices=("follow", "s1b"), default="follow")
    sub.add_parser("selftest")
    a = ap.parse_args()
    warnings.simplefilter("ignore"); np.seterr(all="ignore")
    {"repro": cmd_repro, "rules": cmd_rules, "describe": cmd_describe, "write": cmd_write, "selftest": cmd_selftest}[a.cmd](a)
