"""The official mms_score, vectorised over many trajectories of one scenario, for search loops.

Same arithmetic as mms_official.py. Report final numbers from mms.score. selftest checks that both agree.

  python fastmms.py selftest [META.jsonl ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mms  # noqa: E402
from mms_official import _endpoint_heading, compute_average_jerk, compute_tortuosity, get_current_velocity, scale_thresholds  # noqa: E402


class Ctx:
    """What mms_score needs from one scenario, computed once."""

    def __init__(self, sc):
        refs = sc["refs"]
        vx, vy = get_current_velocity(sc["past"][:, :2])
        self.tlon, self.tlat = scale_thresholds(vx, vy)
        names = ["expert_like"] + [k for k in ("wrong_speed", "neglect_instruction", "off_road", "crash") if k in refs]
        self.e0 = refs["expert_like"][0]
        self.e0n = float(np.linalg.norm(self.e0))
        self.ends = np.array([refs[k][-1] for k in names])
        th = np.array([_endpoint_heading(refs[k]) for k in names])
        self.c, self.s = np.cos(th), np.sin(th)
        self.pts = np.array([float(mms.REF_POINTS[k]) for k in names])
        with np.errstate(all="ignore"):
            self.tort = np.array([compute_tortuosity(refs[k]) for k in names])
            self.jerk = np.array([compute_average_jerk(refs[k]) for k in names])


def score_many(ctx, T):
    """MMS of each trajectory in T, shape (M, 25, 2). Returns (M,)."""
    T = np.asarray(T, float)
    with np.errstate(all="ignore"):
        zero = T[:, 0] @ ctx.e0 < 0.5 * ctx.e0n
        diff = T[:, -1][:, None, :] - ctx.ends[None]
        dlon = np.abs(ctx.c * diff[..., 0] + ctx.s * diff[..., 1])
        dlat = np.abs(-ctx.s * diff[..., 0] + ctx.c * diff[..., 1])
        lat = np.where(dlat > ctx.tlat, np.maximum(0, 1 - (dlat - ctx.tlat) / ctx.tlat), 1.0)
        lon = np.where(dlon > ctx.tlon, np.maximum(0, 1 - (dlon - ctx.tlon) / ctx.tlon), 1.0)
        sim = np.minimum(lat, lon)
        best = sim.argmax(axis=1)
        rows = np.arange(len(T))
        s, pts = sim[rows, best], ctx.pts[best]
        bad = (pts <= 1) & (s >= 0.4)
        d = np.diff(T, axis=1)
        chord = np.linalg.norm(T[:, -1] - T[:, 0], axis=1)
        tort = np.where(chord == 0, np.inf, np.linalg.norm(d, axis=2).sum(axis=1) / np.where(chord == 0, 1.0, chord))
        jerk = np.linalg.norm(np.diff(d / mms.DT, n=2, axis=1) / mms.DT ** 2, axis=2).mean(axis=1)
        rt, rj = ctx.tort[best], ctx.jerk[best]
        cp = ((tort - rt) / rt > 0.06).astype(float) + ((jerk - rj) / rj > 0.44)
        out = np.maximum(s * (pts - cp), 3.5 - cp)
    return np.where(zero, 0.0, np.where(bad, pts, out))


def _synthetic(rng):
    """Scenarios that reach every branch: turning and stopped experts, zero-jerk references, missing references."""
    t = np.arange(1, 26) * mms.DT
    out = []
    for k in range(40):
        v = rng.uniform(0, 30) if k % 5 else 0.0
        w = rng.normal(0, 0.15) if k % 3 else 0.0
        th = w * t
        e = np.cumsum(np.c_[np.cos(th), np.sin(th)] * v * mms.DT, axis=0) + (rng.normal(0, 0.02, (25, 2)) if k % 2 else 0)
        refs = dict(expert_like=e)
        if k % 7:
            refs["wrong_speed"] = e * rng.uniform(0.4, 1.4)
        third = (None, "neglect_instruction", "off_road", "crash")[k % 4]
        if third:
            refs[third] = e + np.outer(t / 5, rng.normal(0, 4, 2))
        out.append(dict(sid=f"s{k}", type=0, instruction="", past=np.c_[v * mms.DT * np.arange(-20, 1), np.zeros(21)], refs=refs))
    return out


def selftest(metas):
    rng = np.random.default_rng(0)
    S = _synthetic(rng) + [sc for m in metas for sc in mms.scorable(mms.load(m))]
    n = worst = exact = 0
    seen = set()
    for sc in S:
        ctx = Ctx(sc)
        e = sc["refs"]["expert_like"]
        T = [r for r in sc["refs"].values()] + [np.zeros((25, 2)), e[::-1].copy(), np.tile(e[-1], (25, 1))]
        for r in list(sc["refs"].values()):
            for scale in (0.3, 1.0, 2.5, 6.0):
                T.append(r + np.outer(np.arange(1, 26) / 25, rng.normal(0, scale, 2)))
            T.append(r + rng.normal(0, 0.05, (25, 2)))
            T.append(r + np.outer(np.sin(np.arange(25)), [0.0, 0.4]))
            T.append(mms.s1b_guard(r * 0.2, sc))
        T = np.stack(T)
        fast = score_many(ctx, T)
        slow = np.array([mms.score(x, sc) for x in T])
        same = (np.abs(fast - slow) < 1e-9) | (np.isnan(fast) & np.isnan(slow))
        worst = max(worst, float(np.nanmax(np.abs(fast - slow))))
        exact += int((fast == slow).sum())
        assert same.all(), (sc["sid"], fast[~same][:5], slow[~same][:5])
        n += len(T)
        seen |= set(np.round(slow[np.isfinite(slow)], 6))
    assert {0.0, 1.0, 3.5, 7.0, 10.0} <= seen and any(2.4 < x < 3.4 for x in seen), "the test set must reach zero, bad-reference, floor, match and penalty cases"
    print(f"SELFTEST OK: {n} trajectories on {len(S)} scenarios agree with the official code within 1e-9 "
          f"({exact} bit-identical, largest difference {worst:.1e}); {len(seen)} distinct scores seen")


if __name__ == "__main__":
    assert sys.argv[1:2] == ["selftest"], __doc__
    selftest(sys.argv[2:])
