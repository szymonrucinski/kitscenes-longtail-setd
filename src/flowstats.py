"""RAFT-large optical flow between consecutive frames of every <sid>/<cam>.mp4, pooled to an
8x12 grid of (dx, dy) in pixels of a 440x280 frame.

  python flowstats.py --root DIR --out FILE.npz --ffmpeg PATH

Output npz: "<sid>/<cam>" -> float32 (n_pairs, 2, 8, 12).
"""
import argparse, subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

FW, FH = 440, 280


def read(path, ffmpeg):
    """Decode all frames, scaled to FWxFH rgb24, via ffmpeg (no python video dependency)."""
    cmd = [ffmpeg, "-v", "error", "-i", str(path), "-vf", f"scale={FW}:{FH}:flags=bilinear",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, FH, FW, 3))


@torch.no_grad()
def flows(model, frames, dev):
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().to(dev)
    x = x / 127.5 - 1.0
    out = []
    for i in range(0, len(x) - 1, 12):
        a, b = x[i:i + 12], x[i + 1:i + 13]
        n = min(len(a), len(b))
        fl = model(a[:n], b[:n], num_flow_updates=12)[-1]
        out.append(F.adaptive_avg_pool2d(fl, (8, 12)).cpu().numpy().astype(np.float32))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", required=True)
    a = ap.parse_args()
    dev = "cuda"
    model = raft_large(weights=Raft_Large_Weights.DEFAULT).eval().to(dev)
    res = {}
    paths = sorted(Path(a.root).glob("*/*.mp4"))
    for k, p in enumerate(paths):
        res[f"{p.parent.name}/{p.stem}"] = flows(model, read(p, a.ffmpeg), dev)
        if k % 100 == 0:
            print(f"{k}/{len(paths)} {p}", flush=True)
    np.savez_compressed(a.out, **res)
    print(f"flowstats done: {len(res)} videos -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
