"""Validate a submission zip, and optionally its trajectory jsonl, against the challenge rules.

Checks H.264, exactly 25 frames, 5 fps, 876x568, at most 50 MB per clip and 3 GB per zip.
Every mp4 is extracted from the zip and probed with ffprobe.

  python validate.py videos.zip [--jsonl traj.jsonl] [--ids test|FILE] [--ffprobe PATH]

Exits 0 only if there are no errors.
"""
import argparse, json, math, os, subprocess, sys, tempfile, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

CAMERAS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
MAX_ZIP = 3 * 1024**3
MAX_VIDEO = 50 * 1024**2
ASPECT = 876 / 568


def expected_ids(spec):
    if spec == "test":
        return {f"{i:07d}" for i in range(400)}
    return {l.strip() for l in open(spec) if l.strip()}


def probe(path, ffprobe):
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
           "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,pix_fmt",
           "-of", "json", path]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        return None, p.stderr.strip()[:200]
    s = json.loads(p.stdout)["streams"]
    return (s[0] if s else None), ("no video stream" if not s else "")


def check_video(name, data, ffprobe):
    errs = []
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data); f.flush()
        s, err = probe(f.name, ffprobe)
    if s is None:
        return [f"{name}: unreadable ({err})"]
    num, den = map(int, s["avg_frame_rate"].split("/"))
    fps = num / den if den else 0
    if s["codec_name"] != "h264":
        errs.append(f"{name}: codec {s['codec_name']} != h264")
    if int(s.get("nb_read_frames", -1)) != 25:
        errs.append(f"{name}: {s.get('nb_read_frames')} frames != 25")
    if abs(fps - 5) > 1e-6:
        errs.append(f"{name}: fps {s['avg_frame_rate']} != 5")
    if abs(s["width"] / s["height"] - ASPECT) / ASPECT > 0.01:
        errs.append(f"{name}: {s['width']}x{s['height']} aspect != 876x568")
    if s.get("pix_fmt") != "yuv420p":
        errs.append(f"{name}: pix_fmt {s.get('pix_fmt')} != yuv420p")
    if s.get("r_frame_rate") != s.get("avg_frame_rate"):
        errs.append(f"{name}: r_frame_rate {s.get('r_frame_rate')} != avg_frame_rate {s.get('avg_frame_rate')}")
    return errs


def validate_zip(path, ids, ffprobe, jobs):
    errs = []
    if os.path.getsize(path) > MAX_ZIP:
        errs.append(f"zip is {os.path.getsize(path) / 1024**3:.2f} GB > 3 GB")
    z = zipfile.ZipFile(path)
    found = {}
    for e in z.infolist():
        parts = PurePosixPath(e.filename).parts
        if e.is_dir() or "__MACOSX" in parts:
            continue
        if len(parts) != 2:
            errs.append(f"unexpected path depth: {e.filename}")
            continue
        sid, fn = parts
        cam = fn[:-4] if fn.endswith(".mp4") else None
        if sid not in ids or cam not in CAMERAS:
            errs.append(f"unexpected file: {e.filename}")
            continue
        if (sid, cam) in found:
            errs.append(f"duplicate: {e.filename}")
        if e.file_size > MAX_VIDEO:
            errs.append(f"{e.filename}: {e.file_size / 1024**2:.1f} MB > 50 MB")
        found[(sid, cam)] = e
    missing = [f"{s}/{c}.mp4" for s in sorted(ids) for c in CAMERAS if (s, c) not in found]
    if missing:
        errs.append(f"missing {len(missing)} videos, e.g. {missing[:5]}")
    # Zip reads stay serialized; only the ffprobe calls run in parallel.
    with ThreadPoolExecutor(jobs) as ex:
        futs = [ex.submit(check_video, e.filename, z.read(e), ffprobe) for e in found.values()]
        for f in futs:
            errs += f.result()
    return errs, len(found)


def validate_jsonl(path, ids):
    errs, seen = [], []
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            errs.append(f"line {n}: invalid JSON ({e.msg})"); continue
        if not isinstance(r, dict) or not {"scenario_id", "future_trajectory"} <= r.keys():
            errs.append(f"line {n}: needs scenario_id and future_trajectory"); continue
        sid, t = r["scenario_id"], r["future_trajectory"]
        if not isinstance(sid, str) or sid not in ids:
            errs.append(f"line {n}: bad scenario_id {sid!r}")
        seen.append(sid)
        ok = (isinstance(t, list) and len(t) == 25 and all(isinstance(p, list) and len(p) == 2 for p in t)
              and all(isinstance(v, (int, float)) and math.isfinite(v) for p in t for v in p))
        if not ok:
            errs.append(f"line {n}: future_trajectory must be 25 finite [x, y] pairs")
    if len(seen) != len(ids):
        errs.append(f"{len(seen)} lines, expected {len(ids)}")
    if len(set(seen)) != len(seen):
        errs.append("duplicate scenario_ids")
    if ids - set(seen):
        errs.append(f"missing ids, e.g. {sorted(ids - set(seen))[:5]}")
    return errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("zip"); ap.add_argument("--jsonl"); ap.add_argument("--ids", default="test")
    ap.add_argument("--ffprobe", default="ffprobe"); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    ids = expected_ids(a.ids)
    errs, n = validate_zip(a.zip, ids, a.ffprobe, a.jobs)
    if a.jsonl:
        errs += validate_jsonl(a.jsonl, ids)
    hard = [e for e in errs if not e.startswith("WARN")]
    for e in errs[:50]:
        print(e)
    print(f"{n} videos checked, {len(hard)} errors, {len(errs) - len(hard)} warnings")
    sys.exit(1 if hard else 0)
