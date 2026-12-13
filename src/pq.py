"""Local PQ: OneAlign (q-future/one-align) video-quality score per <scenario_id>/<camera>.mp4.

Follows WorldMark qalign_batch.py (decord read, video mode, task "quality").
  1fps : every 5th frame of the 25
  all  : all frames
Raw score = 100 * (rating - 1) / 4, rating in [1, 5].

  python pq.py score --root DIR --out scores.jsonl [--sampling 1fps|all]
  python pq.py selftest --image IMG [--ffmpeg PATH]
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

CAMERAS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
MODEL_ID = "q-future/one-align"
MODEL_REV = "dcc603b95aa0ebd82afa696d4a1e20d11fc80ddb"

_model = None


def model():
    global _model
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=MODEL_REV, trust_remote_code=True,
            torch_dtype=torch.float16, device_map="cuda:0")
    return _model


def read_frames(path, sampling):
    from decord import VideoReader, cpu
    from PIL import Image
    vr = VideoReader(str(path), ctx=cpu(0))
    fps = vr.get_avg_fps() or 16.0
    step = max(1, int(round(fps))) if sampling == "1fps" else 1
    return [Image.fromarray(vr[i].asnumpy()) for i in range(0, len(vr), step)], len(vr), fps


def score_frames(frames):
    rating = float(model().score([frames], task_="quality", input_="video"))
    return rating, 100.0 * (rating - 1.0) / 4.0


def cmd_score(a):
    # Import torch before decord. The reverse order segfaults.
    model()
    out = {}
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line); out[(r["scenario_id"], r["camera"])] = r
    with open(a.out, "a") as f:
        for sdir in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
            for cam in CAMERAS:
                key = (sdir.name, cam)
                vp = sdir / f"{cam}.mp4"
                if key in out or not vp.exists():
                    continue
                try:
                    frames, n, fps = read_frames(vp, a.sampling)
                    rating, pq = score_frames(frames)
                    r = dict(scenario_id=sdir.name, camera=cam, sampling=a.sampling,
                             n_frames=n, fps=fps, n_scored=len(frames), rating=rating, pq_raw=pq)
                except Exception as e:
                    r = dict(scenario_id=sdir.name, camera=cam, sampling=a.sampling,
                             error=f"{type(e).__name__}: {e}", pq_raw=0.0)
                f.write(json.dumps(r) + "\n"); f.flush()
                print(json.dumps(r), flush=True)


def write_mp4(frames_rgb, path, ffmpeg, fps=5, crf=12):
    """H.264 yuv420p mp4 from a list of HxWx3 uint8 arrays, via ffmpeg stdin."""
    h, w = frames_rgb[0].shape[:2]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow", "-r", str(fps), str(path)]
    p = subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames_rgb), capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode())


def cmd_selftest(a):
    import numpy as np
    from PIL import Image, ImageFilter
    img = Image.open(a.image).convert("RGB").resize((876, 568), Image.BICUBIC)
    rng = np.random.default_rng(0)
    base = np.asarray(img.resize((876 + 48, 568), Image.BICUBIC))
    clean = [base[:, 2 * i:2 * i + 876] for i in range(25)]
    variants = {
        "clean": clean,
        "blur": [np.asarray(Image.fromarray(f).filter(ImageFilter.GaussianBlur(6))) for f in clean],
        "noise": [np.clip(f + rng.normal(0, 40, f.shape), 0, 255).astype(np.uint8) for f in clean],
    }
    res = {}
    for name, frs in variants.items():
        for sampling in ("1fps", "all"):
            step = 5 if sampling == "1fps" else 1
            res[(name, sampling)] = score_frames([Image.fromarray(f) for f in frs[::step]])[1]
            print(f"{name:6s} {sampling:4s} pq_raw={res[(name, sampling)]:.2f}", flush=True)
    for s in ("1fps", "all"):
        assert res[("clean", s)] > res[("blur", s)] + 5, "blur should score clearly lower"
        assert res[("clean", s)] > res[("noise", s)] + 5, "noise should score clearly lower"
    if a.ffmpeg:
        with tempfile.TemporaryDirectory() as d:
            vp = Path(d) / "front.mp4"
            write_mp4(clean, vp, a.ffmpeg)
            frames, n, fps = read_frames(vp, "1fps")
            assert n == 25 and abs(fps - 5) < 1e-3 and len(frames) == 5, (n, fps, len(frames))
            pq_mp4 = score_frames(frames)[1]
            print(f"mp4 roundtrip: n={n} fps={fps} scored={len(frames)} pq_raw={pq_mp4:.2f} "
                  f"(vs in-memory {res[('clean', '1fps')]:.2f})", flush=True)
    print("SELFTEST OK", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--root", required=True)
    s.add_argument("--out", required=True); s.add_argument("--sampling", default="1fps", choices=["1fps", "all"])
    t = sub.add_parser("selftest"); t.add_argument("--image", required=True); t.add_argument("--ffmpeg")
    a = ap.parse_args()
    {"score": cmd_score, "selftest": cmd_selftest}[a.cmd](a)
