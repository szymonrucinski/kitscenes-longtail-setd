"""H.264 writer and format checks for challenge clips: 25 frames at 5 fps, 876x568, yuv420p mp4.

The stream matches the organisers' demo mp4: libx264 High, yuv420p, B-frames, untagged colour.
On real val clips a CRF 23 file scores like the uncompressed frames. If the 2,400 clips exceed the
zip budget, fit_zip() moves the clips that save the most bytes per unit of PQ weight to the next CRF step.

  python encode.py selfcheck --ffmpeg PATH --ffprobe PATH
  python encode.py fit-sim ROWS.jsonl [...] [--scale 1.7]
"""
import argparse, json, subprocess, tempfile
from pathlib import Path

import numpy as np

W, H, N_FRAMES, FPS = 876, 568, 25, 5
MAX_VIDEO_BYTES = 50 * 1024**2
MAX_ZIP_BYTES = 3 * 1024**3
ZIP_BUDGET = 2_900_000_000
CRF = 23
CRF_LADDER = (23, 26)


def write_mp4(frames_rgb, path, ffmpeg, fps=FPS, crf=CRF, preset="veryslow", threads=2, extra=(), loglevel="error"):
    """H.264 yuv420p mp4 from HxWx3 uint8 frames via ffmpeg stdin. Same call shape as pq.write_mp4.

    threads is fixed because x264 output bytes depend on the thread count.
    Returns ffmpeg's stderr (with loglevel="info" it holds x264's per-frame-type QP summary).
    """
    h, w = frames_rgb[0].shape[:2]
    cmd = [ffmpeg, "-y", "-loglevel", loglevel, "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", preset, "-crf", str(crf), "-threads", str(threads), *extra, "-r", str(fps), str(path)]
    p = subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames_rgb), capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode())
    return p.stderr.decode(errors="replace")


def probe(path, ffprobe):
    """Stream facts of the real file (frames are counted by decoding, not read from the header)."""
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
           "stream=codec_name,profile,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,has_b_frames",
           "-of", "json", str(path)]
    s = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)["streams"][0]
    s["bytes"] = Path(path).stat().st_size
    return s


def spec_errors(info, w=W, h=H):
    """Challenge rules a video must meet (a failing video zeroes its scenario). Empty list = ok."""
    errs = []
    if info["codec_name"] != "h264":
        errs.append(f"codec {info['codec_name']} != h264")
    if int(info.get("nb_read_frames", -1)) != N_FRAMES:
        errs.append(f"{info.get('nb_read_frames')} frames != {N_FRAMES}")
    if info["avg_frame_rate"] != f"{FPS}/1" or info["r_frame_rate"] != f"{FPS}/1":
        errs.append(f"fps {info['avg_frame_rate']} / {info['r_frame_rate']} != {FPS}/1")
    if (info["width"], info["height"]) != (w, h):
        errs.append(f"{info['width']}x{info['height']} != {w}x{h}")
    if info["pix_fmt"] != "yuv420p":
        errs.append(f"pix_fmt {info['pix_fmt']} != yuv420p")
    if info["bytes"] > MAX_VIDEO_BYTES:
        errs.append(f"{info['bytes']} bytes > 50 MB")
    return errs


def fit_zip(sizes, budget=ZIP_BUDGET, start=CRF):
    """One CRF per clip such that the files total at most `budget` bytes.

    sizes[(scenario_id, camera)] = {crf: bytes}, one entry per rung the clip may use. The caller leaves out
    rungs whose file failed the clip's acceptance test. Everyone starts at the lowest rung >= start. While
    the total is too big, the clip that saves the most bytes per unit of PQ weight (front 0.5, others 0.1)
    moves up one rung. Returns ({clip: crf}, total bytes). Raises if even the top rungs do not fit.
    """
    pick = {k: min(c for c in v if c >= start) for k, v in sizes.items()}
    total = sum(sizes[k][c] for k, c in pick.items())
    while total > budget:
        moves = [((sizes[k][c] - sizes[k][n]) / (0.5 if k[1] == "front" else 0.1), k, n)
                 for k, c in pick.items() for n in [min((x for x in sizes[k] if x > c), default=None)] if n is not None]
        if not moves:
            raise ValueError(f"cannot fit: {total} bytes at the top rungs, budget {budget}")
        _, k, n = max(moves)
        total -= sizes[k][pick[k]] - sizes[k][n]
        pick[k] = n
    return pick, total


def _fit_zip_check():
    cams = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
    sizes = {(s, c): {23: 1000 + 100 * i, 26: 600 + 60 * i} for s in ("a", "b") for i, c in enumerate(cams)}
    full = sum(v[23] for v in sizes.values())
    assert fit_zip(sizes, budget=full) == ({k: 23 for k in sizes}, full), "under budget: nothing moves"
    pick, total = fit_zip(sizes, budget=full - 1000)
    moved = [k for k, c in pick.items() if c == 26]
    assert total <= full - 1000 and moved and all(k[1] != "front" for k in moved), "side cameras move before front"
    assert ("a", "rear_right") in moved or ("b", "rear_right") in moved, "the biggest side clip moves first"
    pick, total = fit_zip(sizes, budget=sum(v[26] for v in sizes.values()))
    assert set(pick.values()) == {26}
    try:
        fit_zip(sizes, budget=100)
        raise AssertionError("an impossible budget must raise")
    except ValueError:
        pass
    assert fit_zip({("a", "front"): {26: 5}}, budget=10) == ({("a", "front"): 26}, 5), "a clip whose CRF 23 file was rejected starts at 26"


def cmd_fit_sim(a):
    """fit_zip on a 2,400-clip set built from real val clips, in the test set's type mix."""
    test_mix = dict(Sel=68, Rain=27, Constr=36, Overt=102, Inters=125, Night=19, Snow=23)
    by = {}
    for path in a.rows:
        for line in open(path):
            r = json.loads(line)
            if r.get("w") == W and r.get("crf") in CRF_LADDER:
                by.setdefault((r["type"], r["cam"] == "front", r["clip"]), {})[r["crf"]] = round(r["bytes"] * N_FRAMES / 21 * a.scale)
    sizes = {}
    for t, n in test_mix.items():
        front = sorted(k for k in by if k[0] == t and k[1]); side = sorted(k for k in by if k[0] == t and not k[1])
        for i in range(n):
            sizes[(f"{t}{i:03d}", "front")] = by[front[i % len(front)]]
            for j in range(5):
                sizes[(f"{t}{i:03d}", f"side{j}")] = by[side[(5 * i + j) % len(side)]]
    start = sum(v[CRF] for v in sizes.values())
    pick, total = fit_zip(sizes)
    n = {(cam, c): sum(1 for k, v in pick.items() if (k[1] == "front") == (cam == "front") and v == c) for cam in ("front", "side") for c in CRF_LADDER}
    print(f"scale {a.scale}: {len(sizes)} clips, {start / 1e9:.2f} GB at CRF {CRF} -> {total / 1e9:.2f} GB after fit_zip (budget {ZIP_BUDGET / 1e9:.1f}); "
          + ", ".join(f"{cam} at CRF {c}: {n[cam, c]}" for cam in ("front", "side") for c in CRF_LADDER))


def decode_rgb(path, ffmpeg, w=W, h=H):
    """All frames as (T, h, w, 3) uint8 via the ffmpeg CLI."""
    cmd = [ffmpeg, "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def best_match(decoded, source):
    """For each decoded frame, the index of the source frame it is closest to (frame-order check)."""
    return [int(np.argmax([psnr(d, s) for s in source])) for d in decoded]


def _moving_clip(n=N_FRAMES):
    """Textured pan plus a moving block: every frame differs, so a swapped or dropped frame shows."""
    rng = np.random.default_rng(0)
    low = rng.integers(0, 255, (H // 8 + 1, (W + 8 * n) // 8 + 1, 3), dtype=np.uint8)
    base = np.kron(low, np.ones((8, 8, 1), np.uint8))[:H]
    frames = []
    for i in range(n):
        f = base[:, 8 * i:8 * i + W].copy()
        f[200:260, 20 + 30 * i:80 + 30 * i] = 255
        frames.append(f)
    return frames


def cmd_selfcheck(a):
    _fit_zip_check()
    print("ok  fit_zip: stays put under budget, moves side cameras first, raises when nothing fits")
    src = _moving_clip()
    with tempfile.TemporaryDirectory(dir=a.tmp) as d:
        vp = Path(d) / "front.mp4"
        write_mp4(src, vp, a.ffmpeg)
        info = probe(vp, a.ffprobe)
        assert spec_errors(info) == [], spec_errors(info)
        assert info["profile"] == "High" and int(info["has_b_frames"]) > 0, info
        dec = decode_rgb(vp, a.ffmpeg)
        assert best_match(dec, src) == list(range(N_FRAMES)), "ffmpeg decode: frame order"
        print(f"ok  encode: {info['bytes']} bytes, {info['profile']}, b-frames={info['has_b_frames']}, "
              f"psnr {min(psnr(x, y) for x, y in zip(dec, src)):.1f} dB min; ffmpeg decode keeps frame order")
        try:
            from decord import VideoReader, cpu
            vr = VideoReader(str(vp), ctx=cpu(0))
            assert len(vr) == N_FRAMES and abs(vr.get_avg_fps() - FPS) < 1e-6, (len(vr), vr.get_avg_fps())
            idx = [0, 5, 10, 15, 20, 24, 3, 17]
            got = best_match([vr[i].asnumpy() for i in idx], src)
            assert got == idx, f"decord vr[i] returned frames {got} for {idx}"
            print(f"ok  decord: {len(vr)} frames, fps {vr.get_avg_fps()}, vr[i] returns frame i")
        except ImportError:
            print("skip decord (not installed)")
        for name, frames, fps, want in (("24 frames", src[:24], FPS, "frames"), ("6 fps", src, 6, "fps"),
                                        ("wrong size", [f[:, :872] for f in src], FPS, "872x568")):
            write_mp4(frames, vp, a.ffmpeg, fps=fps, preset="ultrafast")
            errs = spec_errors(probe(vp, a.ffprobe))
            assert any(want in e for e in errs), (name, errs)
            print(f"ok  planted defect caught: {name} -> {errs}")
    print("SELFCHECK OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selfcheck")
    s.add_argument("--ffmpeg", required=True); s.add_argument("--ffprobe", required=True)
    s.add_argument("--tmp", default=None, help="scratch dir on disk (not /tmp)")
    f = sub.add_parser("fit-sim")
    f.add_argument("rows", nargs="+"); f.add_argument("--scale", type=float, default=1.0, help="multiply every file size")
    a = ap.parse_args()
    {"selfcheck": cmd_selfcheck, "fit-sim": cmd_fit_sim}[a.cmd](a)
