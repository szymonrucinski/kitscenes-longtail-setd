"""Generator for the front and rear clips: Wan 2.2 TI2V-5B with the real past locked in 3 latent frames.

Settings: bf16, 9 past frames at 24 fps locked at timestep 0, cfg 5.0, 896x576, unsharp mask 0.3,
libx264 yuv420p CRF 23 at 876x568, 25 frames at 5 fps. Resumable: existing valid clips are skipped.
"""
import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h20_depth_sdedit as h20  # noqa: E402
import p4_multiframe as p4  # noqa: E402
import wan_common  # noqa: E402


def load_manifest(path):
    """Lines: arm sid cam pv steps t_past fast_neg seed_off plan_tag"""
    jobs = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        arm, sid, cam, pv, steps, t_past, fast_neg, seed_off, plan_tag = line.split()
        jobs.append(
            dict(
                arm=arm,
                sid=sid,
                cam=cam,
                pv=pv,
                steps=int(steps),
                t_past=int(t_past),
                fast_neg=bool(int(fast_neg)),
                seed_off=int(seed_off),
                plan_tag=plan_tag,
            )
        )
    return jobs


def balance_shards(jobs, nshard):
    """Greedy LPT bin-packing by diffusion step count so all GPUs finish within ~1 clip."""
    buckets = [[] for _ in range(nshard)]
    loads = [0] * nshard
    for j in sorted(jobs, key=lambda x: (-x["seed_off"], x["steps"], x["t_past"], x["sid"], x["cam"], x["arm"]), reverse=True):
        idx = int(np.argmin(loads))
        buckets[idx].append(j)
        loads[idx] += j["steps"]
    return buckets, loads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--past24-dir", required=True)
    ap.add_argument("--plan-frozen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", required=True)
    ap.add_argument("--lock-file", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=4)
    ap.add_argument("--deadline-epoch", type=float, default=0.0, help="Stop gracefully before starting a new clip after this epoch")
    ap.add_argument("--src-t-past", type=int, default=9)
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--sharpen", type=float, default=0.3)
    ap.add_argument("--crf", type=int, default=23)
    a = ap.parse_args()

    import gc
    import torch
    from diffusers import WanImageToVideoPipeline

    data = Path(a.data)
    meta_name, _ = p4.SPLITS[a.split]
    meta = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(data / "meta" / meta_name)}
    plans = {
        json.loads(l)["scenario_id"]: np.asarray(json.loads(l)["future_trajectory"], float)
        for l in open(a.plan_frozen)
    }

    all_jobs = load_manifest(a.manifest)
    out_root = Path(a.out)
    rem_jobs = [
        j
        for j in all_jobs
        if not (
            (out_root / j["arm"] / j["sid"] / f"{j['cam']}.mp4").exists()
            and (out_root / j["arm"] / j["sid"] / f"{j['cam']}.mp4").stat().st_size > 10000
        )
    ]
    buckets, loads = balance_shards(rem_jobs, a.nshard)
    todo = buckets[a.shard]
    print(
        f"fw_gen shard {a.shard}/{a.nshard}: total_manifest={len(all_jobs)} rem_all={len(rem_jobs)} "
        f"my_todo={len(todo)} step_loads={loads}",
        flush=True,
    )
    if not todo:
        return

    if a.deadline_epoch > 0 and time.time() >= a.deadline_epoch:
        print(f"shard {a.shard}: deadline already reached before model load, exiting cleanly", flush=True)
        return

    # Load the model one shard at a time so 4 shards fit in 90 GB of host RAM.
    Path(a.lock_file).parent.mkdir(parents=True, exist_ok=True)
    with open(a.lock_file, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        t_load0 = time.time()
        pipe = WanImageToVideoPipeline.from_pretrained(
            wan_common.MODEL_ID,
            revision=wan_common.MODEL_REV,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda")
        gc.collect()
        print(f"shard {a.shard}: loaded Wan2.2-TI2V-5B once in {time.time() - t_load0:.1f}s", flush=True)
        fcntl.flock(lf, fcntl.LOCK_UN)

    t_shard0 = time.time()
    for idx_j, j in enumerate(todo, 1):
        if a.deadline_epoch > 0 and time.time() >= a.deadline_epoch:
            print(
                f"shard {a.shard}: reached graceful deadline after {idx_j-1}/{len(todo)} clips "
                f"({(time.time()-t_shard0)/60:.1f}m), exiting cleanly for resume",
                flush=True,
            )
            break
        arm, sid, cam, pv = j["arm"], j["sid"], j["cam"], j["pv"]
        steps, t_past, fast_neg, seed_off = j["steps"], j["t_past"], j["fast_neg"], j["seed_off"]
        arm_dir = out_root / arm
        d = arm_dir / sid
        d.mkdir(parents=True, exist_ok=True)
        out_mp4 = d / f"{cam}.mp4"
        tmp_mp4 = d / f".{cam}.tmp.{os.getpid()}.mp4"

        m = meta[sid]
        tcode = int(str(m.get("scenario_type", "0")).split()[0])
        assert tcode != 5, f"Wave 1 forbids Night scenes, got {sid}"
        traj25 = plans[sid]
        speed = wan_common.plan_speed(traj25)

        pdir = Path(a.past24_dir) / f"{a.width}x{a.height}_t{a.src_t_past}" / sid / cam
        all_past = [
            np.asarray(Image.open(pdir / f"{k:02d}.png").convert("RGB"), dtype=np.uint8)
            for k in range(a.src_t_past)
        ]
        past_frames = all_past[-t_past:]
        nf_tot = t_past + 120

        prompt, neg = h20.build_prompt_fast(cam, m, traj25, pv=pv)
        seed = int(sid) + 1000 * seed_off

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        all_frames = p4.run_wan_multiframe(
            pipe, past_frames, prompt, neg, a.height, a.width, nf_tot, steps, a.cfg, seed
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

        fut_frames = all_frames[t_past - 1 :]
        assert len(fut_frames) == 121, len(fut_frames)
        raw_clip, _ = wan_common.to_clip(fut_frames, alpha=1.0)
        final_clip = wan_common.sharpen(raw_clip, a.sharpen)
        wan_common.write_mp4(final_clip, tmp_mp4, a.ffmpeg, crf=a.crf)
        os.replace(tmp_mp4, out_mp4)

        rec = dict(
            config=arm,
            model="wan22_5b_mf",
            split=a.split,
            sid=sid,
            cam=cam,
            t_past=t_past,
            nf_tot=nf_tot,
            height=a.height,
            width=a.width,
            steps=steps,
            cfg=a.cfg,
            prompt_ver=pv,
            fast_neg=fast_neg,
            seed=seed,
            prompt_speed=round(speed, 3),
            plan="plan_frozen",
            sec=round(dt, 2),
            peak_vram_gb=peak_gb,
            bytes=out_mp4.stat().st_size,
            sharpen=a.sharpen,
            crf=a.crf,
            shard=a.shard,
            done_idx=idx_j,
            todo_tot=len(todo),
        )
        with open(arm_dir / f"timing_shard{a.shard}.jsonl", "a") as log:
            log.write(json.dumps(rec) + "\n")
        if idx_j % 10 == 0 or idx_j == 1 or idx_j == len(todo):
            print(
                f"shard {a.shard}: {idx_j}/{len(todo)} {arm}/{sid}/{cam} ({pv},{steps}s) "
                f"{dt:.1f}s vram={peak_gb}GB elapsed={(time.time()-t_shard0)/60:.1f}m",
                flush=True,
            )


if __name__ == "__main__":
    main()
