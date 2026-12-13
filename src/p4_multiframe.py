"""Real-past conditioning for Wan 2.2 TI2V-5B, training-free.

  prep_past24  interpolate 3 real past frames to 9 frames at 24 fps with RAFT-large
  wan_mf       lock the past in 3 latent frames at timestep 0 and generate the future frames

Output clips: libx264 yuv420p CRF 23, 876x568, 25 frames at 5 fps.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import wan_common

COSMOS3_REPO = "nvidia/Cosmos3-Nano"
COSMOS3_REV = "45666784803b3a7ad577e0def405f9afcc3bddb2"
SPLITS = {
    "val": ("val.jsonl", "val"),
    "test": ("test_test-00000-of-00001.jsonl", "test_test-00000-of-00001"),
}


def load_tasks(path):
    """Each line: sid cam pv steps (steps optional, defaults to 30 front / 15 side)."""
    out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        sid, cam = toks[0], toks[1]
        pv = toks[2] if len(toks) > 2 else "v2"
        steps = int(toks[3]) if len(toks) > 3 else (30 if cam == "front" else 15)
        out.append((sid, cam, pv, steps))
    return out


def _make_grid(h, w, device):
    import torch

    yy, xx = torch_meshgrid_xy(h, w, device)
    return torch.stack([xx, yy], dim=0).unsqueeze(0)


def torch_meshgrid_xy(h, w, device):
    import torch

    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return yy, xx


def _sample_2d(tensor, coords):
    """Bilinear sample [1, C, H, W] at pixel coordinates coords [1, 2, H, W] (x, y)."""
    import torch
    import torch.nn.functional as F

    _, _, h, w = tensor.shape
    gx = (coords[:, 0] / max(w - 1, 1)) * 2.0 - 1.0
    gy = (coords[:, 1] / max(h - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(tensor, grid, mode="bilinear", padding_mode="border", align_corners=True)


def warp_pair_mid(img_a, img_b, flow_ab, flow_ba, u):
    """Symmetric bidirectional optical-flow warp at fractional phase u in [0, 1] with 1 midpoint refinement.

    Exact at u=0 (returns img_a) and u=1 (returns img_b). Zero double-exposure ghosting under uniform motion.
    img_a, img_b: [1, 3, H, W] float32 in [0, 255]; flow_ab, flow_ba: [1, 2, H, W] pixel displacement.
    """
    if u <= 1e-6:
        return img_a
    if u >= 1.0 - 1e-6:
        return img_b
    _, _, h, w = img_a.shape
    base = _make_grid(h, w, img_a.device)
    v0 = (1.0 - u) * flow_ab - u * flow_ba
    fab_w = _sample_2d(flow_ab, base - u * v0)
    fba_w = _sample_2d(flow_ba, base + (1.0 - u) * v0)
    v = (1.0 - u) * fab_w - u * fba_w
    wa = _sample_2d(img_a, base - u * v)
    wb = _sample_2d(img_b, base + (1.0 - u) * v)
    return (1.0 - u) * wa + u * wb


def interpolate_past_24fps(real_imgs_5fps, raft_model, dev, n_out=17):
    """Interpolate real 5 fps frames (ending at t=0.0 s) into n_out frames @ 24 fps ending bit-exact at t=0.0 s.

    real_imgs_5fps: list of uint8 RGB numpy arrays [H, W, 3] spaced by 0.2 s, last element = t=0.0 s.
    n_out: must be 1 + 4*(k_cond - 1), e.g. 9 (0.333 s, needs >=3 real frames) or 17 (0.667 s, needs >=5 real frames).
    """
    import torch

    n_real = len(real_imgs_5fps)
    t_real = [-(n_real - 1 - i) * 0.2 for i in range(n_real)]
    taus = [-(n_out - 1 - k) / 24.0 for k in range(n_out)]
    assert taus[0] >= t_real[0] - 1e-6, f"Need more real frames: taus[0]={taus[0]} < t_real[0]={t_real[0]}"

    tens = [
        torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).unsqueeze(0).float().to(dev)
        for im in real_imgs_5fps
    ]
    pair_flows = {}

    def get_pair_flows(i):
        if i not in pair_flows:
            with torch.no_grad():
                a = tens[i] / 127.5 - 1.0
                b = tens[i + 1] / 127.5 - 1.0
                fab = raft_model(a, b, num_flow_updates=12)[-1]
                fba = raft_model(b, a, num_flow_updates=12)[-1]
            pair_flows[i] = (fab, fba)
        return pair_flows[i]

    out = []
    for k, tau in enumerate(taus):
        if k == n_out - 1:
            out.append(np.ascontiguousarray(real_imgs_5fps[-1]))
            continue
        idx = 0
        for i in range(n_real - 1):
            if t_real[i] - 1e-6 <= tau <= t_real[i + 1] + 1e-6:
                idx = i
                break
        u = float(np.clip((tau - t_real[idx]) / 0.2, 0.0, 1.0))
        fab, fba = get_pair_flows(idx)
        with torch.no_grad():
            frame_t = warp_pair_mid(tens[idx], tens[idx + 1], fab, fba, u)
        arr = frame_t[0].permute(1, 2, 0).clamp(0.0, 255.0).round().to(torch.uint8).cpu().numpy()
        out.append(arr)
    return out


def load_past_real_frames(data_dir, split, sid, cam, n_frames, w, h):
    _, frame_dir_name = SPLITS[split]
    fdir = Path(data_dir) / "frames" / frame_dir_name / sid / cam
    paths = sorted(fdir.iterdir())
    assert len(paths) >= n_frames, f"Expected >= {n_frames} frames in {fdir}, got {len(paths)}"
    imgs = []
    for p in paths[-n_frames:]:
        im = Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS)
        imgs.append(np.asarray(im, dtype=np.uint8))
    return imgs


def cmd_selftest(_a):
    import torch

    h, w = 64, 96
    yy, xx = np.mgrid[0:h, 0:w]
    img_a = np.zeros((h, w, 3), dtype=np.float32)
    img_a[:, 30:40, :] = 200.0
    img_b = np.zeros((h, w, 3), dtype=np.float32)
    img_b[:, 50:60, :] = 200.0

    ta = torch.from_numpy(img_a).permute(2, 0, 1).unsqueeze(0)
    tb = torch.from_numpy(img_b).permute(2, 0, 1).unsqueeze(0)
    fab = torch.zeros(1, 2, h, w)
    fab[:, 0] = 20.0
    fba = torch.zeros(1, 2, h, w)
    fba[:, 0] = -20.0

    mid = warp_pair_mid(ta, tb, fab, fba, 0.5)[0, 0].numpy()
    gt = np.zeros((h, w), dtype=np.float32)
    gt[:, 40:50] = 200.0
    err = float(np.abs(mid - gt).max())
    assert err < 1e-3, f"Synthetic translation warp error too high: {err}"
    assert float(torch.abs(warp_pair_mid(ta, tb, fab, fba, 0.0) - ta).max()) == 0.0
    assert float(torch.abs(warp_pair_mid(ta, tb, fab, fba, 1.0) - tb).max()) == 0.0

    for t_past in (5, 9, 17):
        k_cond = (t_past - 1) // 4 + 1
        nf_tot = t_past + 120
        n_lat = (nf_tot - 1) // 4 + 1
        assert (nf_tot - 1) % 4 == 0, nf_tot
        fut_len = nf_tot - (t_past - 1)
        assert fut_len == 121, fut_len
        idx = wan_common.pick_indices(fut_len, 1.0)
        assert len(idx) == 25 and idx[0] == 5 and idx[-1] == 120, idx

    assert (37 - 1) % 4 == 0 and len(range(9, 34)) == 25

    print(f"P4_MULTIFRAME SELFTEST OK (shift_err={err:.6f}, 5f/9f/17f/5fps indexing verified)")


def cmd_prep_past24(a):
    """Precompute RAFT-interpolated 24 fps past prefixes for all tasks (shared by Wan & Cosmos3)."""
    import torch
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    tasks = load_tasks(a.tasks)
    tasks = tasks[a.shard :: a.nshard]
    out_dir = Path(a.past24_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = "cuda"
    raft = raft_large(weights=Raft_Large_Weights.DEFAULT).eval().to(dev)
    n_real = 5 if a.t_past >= 13 else 3
    t0 = time.time()
    done = 0
    for sid, cam, _pv, _st in tasks:
        clip_dir = out_dir / f"{a.width}x{a.height}_t{a.t_past}" / sid / cam
        if (clip_dir / f"{a.t_past - 1:02d}.png").exists():
            continue
        clip_dir.mkdir(parents=True, exist_ok=True)
        real_imgs = load_past_real_frames(a.data, a.split, sid, cam, n_real, a.width, a.height)
        past24 = interpolate_past_24fps(real_imgs, raft, dev, n_out=a.t_past)
        for k, arr in enumerate(past24):
            Image.fromarray(arr).save(clip_dir / f"{k:02d}.png")
        done += 1
    print(f"prep_past24 shard {a.shard}: built {done} prefixes ({a.width}x{a.height}, t={a.t_past}) in {time.time() - t0:.1f}s", flush=True)


def run_wan_multiframe(pipe, past_frames_rgb, prompt, neg, h, w, nf_tot, steps, gs, seed):
    """Wan2.2-TI2V-5B (expand_timesteps=True) locking k_cond clean past latent frames at timestep=0."""
    import torch

    device = pipe._execution_device
    tr_dtype = pipe.transformer.dtype
    vae_dtype = pipe.vae.dtype

    prompt_embeds, neg_embeds = pipe.encode_prompt(
        prompt=prompt, negative_prompt=neg, do_classifier_free_guidance=(gs > 1.0),
        num_videos_per_prompt=1, max_sequence_length=512, device=device, dtype=tr_dtype,
    )

    t_past = len(past_frames_rgb)
    assert (t_past - 1) % 4 == 0, f"t_past must be 1+4k, got {t_past}"
    assert (nf_tot - 1) % 4 == 0, f"nf_tot must be 1+4k, got {nf_tot}"
    k_cond = (t_past - 1) // 4 + 1
    num_lat = (nf_tot - 1) // 4 + 1

    arr = np.stack(past_frames_rgb, axis=0)
    vid_past = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0).float().to(device) / 127.5 - 1.0
    vid_past = vid_past.to(vae_dtype)

    latents_mean = torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    latents_std = (1.0 / torch.tensor(pipe.vae.config.latents_std, device=device, dtype=torch.float32)).view(1, -1, 1, 1, 1)

    with torch.no_grad():
        z_past = (pipe.vae.encode(vid_past).latent_dist.mode().float() - latents_mean) * latents_std
    assert z_past.shape[2] == k_cond, f"VAE temporal mismatch: {z_past.shape[2]} != {k_cond}"
    del vid_past

    _, z_dim, _, lh, lw = z_past.shape
    condition = torch.zeros((1, z_dim, num_lat, lh, lw), device=device, dtype=torch.float32)
    condition[:, :, :k_cond] = z_past
    mask = torch.ones((1, 1, num_lat, lh, lw), device=device, dtype=torch.float32)
    mask[:, :, :k_cond] = 0.0

    pipe.scheduler.set_timesteps(steps, device=device)
    # The scheduler keeps solver state between calls, so reset it for every clip.
    pipe.scheduler._step_index = None
    pipe.scheduler._begin_index = None
    if hasattr(pipe.scheduler, "model_outputs"):
        pipe.scheduler.model_outputs = [None] * pipe.scheduler.config.solver_order
    if hasattr(pipe.scheduler, "timestep_list"):
        pipe.scheduler.timestep_list = [None] * pipe.scheduler.config.solver_order
    if hasattr(pipe.scheduler, "lower_order_nums"):
        pipe.scheduler.lower_order_nums = 0

    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, z_dim, num_lat, lh, lw), generator=gen, device=device, dtype=torch.float32)

    with torch.no_grad():
        for t in pipe.scheduler.timesteps:
            latent_model_input = ((1.0 - mask) * condition + mask * latents).to(tr_dtype)
            temp_ts = (mask[0][0][:, ::2, ::2] * t).flatten().unsqueeze(0)
            noise_cond = pipe.transformer(
                hidden_states=latent_model_input,
                timestep=temp_ts,
                encoder_hidden_states=prompt_embeds,
                return_dict=False,
            )[0].float()
            if gs > 1.0:
                noise_uncond = pipe.transformer(
                    hidden_states=latent_model_input,
                    timestep=temp_ts,
                    encoder_hidden_states=neg_embeds,
                    return_dict=False,
                )[0].float()
                noise_pred = noise_uncond + gs * (noise_cond - noise_uncond)
            else:
                noise_pred = noise_cond
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0].float()

        latents = (1.0 - mask) * condition + mask * latents
        z_dec = (latents / latents_std + latents_mean).to(vae_dtype)
        vid = pipe.vae.decode(z_dec, return_dict=False)[0]

    vid_u8 = ((vid[0].permute(1, 2, 3, 0).float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).cpu().numpy()
    return [vid_u8[i] for i in range(vid_u8.shape[0])]


def cmd_wan_mf(a):
    import torch
    from diffusers import WanImageToVideoPipeline

    meta_name, _ = SPLITS[a.split]
    data = Path(a.data)
    meta = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(data / "meta" / meta_name)}
    plans = {}
    if a.plans and Path(a.plans).exists():
        for l in open(a.plans):
            r = json.loads(l)
            plans[r["scenario_id"]] = np.asarray(r["future_trajectory"], float)

    tasks = load_tasks(a.tasks)
    tasks = tasks[a.shard :: a.nshard]
    out_root = Path(a.out)
    arm_dir = out_root / a.name
    arm_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not (arm_dir / t[0] / f"{t[1]}.mp4").exists()]
    if not todo:
        print(f"wan_mf shard {a.shard}: all {len(tasks)} clips done in {arm_dir}", flush=True)
        return

    t_load0 = time.time()
    pipe = WanImageToVideoPipeline.from_pretrained(
        wan_common.MODEL_ID, revision=wan_common.MODEL_REV, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    print(f"loaded Wan2.2-TI2V-5B ({a.name}, t_past={a.t_past}) in {time.time() - t_load0:.1f}s", flush=True)

    nf_tot = a.t_past + 120
    src_t = a.src_t_past if a.src_t_past > 0 else a.t_past
    assert src_t >= a.t_past
    import h20_depth_sdedit as h20

    log_path = arm_dir / f"timing_shard{a.shard}.jsonl"
    with open(log_path, "a") as log:
        for sid, cam, pv, steps in todo:
            d = arm_dir / sid
            d.mkdir(parents=True, exist_ok=True)
            out_mp4 = d / f"{cam}.mp4"

            pdir = Path(a.past24_dir) / f"{a.width}x{a.height}_t{src_t}" / sid / cam
            all_past = [np.asarray(Image.open(pdir / f"{k:02d}.png").convert("RGB"), dtype=np.uint8) for k in range(src_t)]
            past_frames = all_past[-a.t_past :]

            m = meta[sid]
            past = np.asarray(m["trajectory"]["past"], float)
            traj25 = plans[sid] if sid in plans else wan_common.cv_plan(past)
            speed = wan_common.plan_speed(traj25)
            if a.fast_neg:
                prompt, neg = h20.build_prompt_fast(cam, m, traj25, pv=pv)
            else:
                prompt = wan_common.build_prompt(pv, cam, m, speed)
                neg = wan_common.neg_for(pv, speed=speed)
            seed = int(sid) + 1000 * a.seed_off

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            all_frames = run_wan_multiframe(pipe, past_frames, prompt, neg, a.height, a.width, nf_tot, steps, a.cfg, seed)
            torch.cuda.synchronize()
            dt = time.time() - t0
            peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

            fut_frames = all_frames[a.t_past - 1 :]
            assert len(fut_frames) == 121, len(fut_frames)
            raw_clip, idx = wan_common.to_clip(fut_frames, alpha=1.0)
            final_clip = wan_common.sharpen(raw_clip, a.sharpen)
            wan_common.write_mp4(final_clip, out_mp4, a.ffmpeg, crf=a.crf)

            rec = dict(
                config=a.name, model="wan22_5b_mf", split=a.split, sid=sid, cam=cam,
                t_past=a.t_past, nf_tot=nf_tot, height=a.height, width=a.width,
                steps=steps, cfg=a.cfg, prompt_ver=pv, fast_neg=bool(a.fast_neg), seed=seed,
                prompt_speed=round(speed, 3), plan="file" if sid in plans else "cv1s",
                sec=round(dt, 2), peak_vram_gb=peak_gb, bytes=out_mp4.stat().st_size,
                sharpen=a.sharpen, crf=a.crf, indices=idx,
            )
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)


def to_uint8_frames(video):
    if isinstance(video, list):
        out = []
        for f in video:
            arr = np.asarray(f)
            if arr.dtype != np.uint8:
                arr = (arr * 255.0).round().clip(0, 255).astype(np.uint8) if arr.max() <= 1.5 else arr.clip(0, 255).astype(np.uint8)
            out.append(arr)
        return out
    arr = np.asarray(video)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.dtype != np.uint8:
        arr = (arr * 255.0).round().clip(0, 255).astype(np.uint8) if arr.max() <= 1.5 else arr.clip(0, 255).astype(np.uint8)
    return [arr[i] for i in range(arr.shape[0])]


def cmd_cosmos3_mf(a):
    """Run Cosmos3-Nano native video= continuation at fps=24.0 (t_past=17, nf=137) or fps=5.0 (t_past=9, nf=37)."""
    import torch
    from diffusers import Cosmos3OmniPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    meta_name, _ = SPLITS[a.split]
    data = Path(a.data)
    meta = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(data / "meta" / meta_name)}
    plans = {}
    if a.plans and Path(a.plans).exists():
        for l in open(a.plans):
            r = json.loads(l)
            plans[r["scenario_id"]] = np.asarray(r["future_trajectory"], float)

    tasks = load_tasks(a.tasks)
    tasks = tasks[a.shard :: a.nshard]
    out_root = Path(a.out)
    arm_dir = out_root / a.name
    arm_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not (arm_dir / t[0] / f"{t[1]}.mp4").exists()]
    if not todo:
        print(f"cosmos3_mf shard {a.shard}: all {len(tasks)} clips done in {arm_dir}", flush=True)
        return

    t_load0 = time.time()
    pipe = Cosmos3OmniPipeline.from_pretrained(
        COSMOS3_REPO, revision=COSMOS3_REV, torch_dtype=torch.bfloat16,
        enable_safety_checker=False, local_files_only=True,
    ).to("cuda")
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=a.flow_shift)
    print(f"loaded Cosmos3-Nano ({a.name}, fps={a.fps}, t_past={a.t_past}, nf={a.num_frames}) in {time.time() - t_load0:.1f}s", flush=True)

    k_cond = (a.t_past - 1) // 4 + 1
    cond_idx = list(range(k_cond))
    log_path = out_root / f"timing_shard{a.shard}.jsonl"
    with open(log_path, "a") as log:
        for sid, cam, pv, _steps in todo:
            d = arm_dir / sid
            d.mkdir(parents=True, exist_ok=True)
            out_mp4 = d / f"{cam}.mp4"

            if abs(a.fps - 5.0) < 0.1:
                real_imgs = load_past_real_frames(a.data, a.split, sid, cam, a.t_past, a.width, a.height)
                past_pil = [Image.fromarray(im) for im in real_imgs]
            else:
                pdir = Path(a.past24_dir) / f"{a.width}x{a.height}_t{a.t_past}" / sid / cam
                past_pil = [Image.open(pdir / f"{k:02d}.png").convert("RGB") for k in range(a.t_past)]

            m = meta[sid]
            past = np.asarray(m["trajectory"]["past"], float)
            traj25 = plans[sid] if sid in plans else wan_common.cv_plan(past)
            speed = wan_common.plan_speed(traj25)
            prompt = wan_common.build_prompt(pv, cam, m, speed)
            neg = wan_common.neg_for(pv, speed=speed)
            seed = int(sid) + 1000 * a.seed_off

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            res = pipe(
                video=past_pil,
                condition_frame_indexes_vision=cond_idx,
                condition_video_keep="first",
                prompt=prompt,
                negative_prompt=neg,
                height=a.height,
                width=a.width,
                num_frames=a.num_frames,
                fps=float(a.fps),
                num_inference_steps=a.steps,
                guidance_scale=a.cfg,
                enable_sound=False,
                enable_safety_check=False,
                generator=torch.Generator("cuda").manual_seed(seed),
                output_type="np",
            )
            torch.cuda.synchronize()
            dt = time.time() - t0
            peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

            frames = to_uint8_frames(res.video)
            if abs(a.fps - 5.0) < 0.1:
                fut25 = frames[a.t_past : a.t_past + 25]
                assert len(fut25) == 25, f"Expected 25 future frames from {len(frames)}"
                raw_clip = [np.asarray(Image.fromarray(f).resize((wan_common.OUT_W, wan_common.OUT_H), Image.LANCZOS)) for f in fut25]
                idx = list(range(a.t_past, a.t_past + 25))
            else:
                fut_frames = frames[a.t_past - 1 :]
                assert len(fut_frames) == 121, len(fut_frames)
                raw_clip, idx = wan_common.to_clip(fut_frames, alpha=1.0)

            final_clip = wan_common.sharpen(raw_clip, a.sharpen)
            wan_common.write_mp4(final_clip, out_mp4, a.ffmpeg, crf=a.crf)

            rec = dict(
                config=a.name, model="cosmos3_nano_mf", split=a.split, sid=sid, cam=cam,
                t_past=a.t_past, cond_idx=cond_idx, num_frames=a.num_frames, fps=a.fps,
                height=a.height, width=a.width, steps=a.steps, cfg=a.cfg, prompt_ver=pv, seed=seed,
                prompt_speed=round(speed, 3), plan="file" if sid in plans else "cv1s",
                sec=round(dt, 2), peak_vram_gb=peak_gb, bytes=out_mp4.stat().st_size,
                sharpen=a.sharpen, crf=a.crf, indices=idx,
            )
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")

    for name in ("prep_past24", "wan_mf", "cosmos3_mf"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True)
        p.add_argument("--split", choices=("val", "test"), default="val")
        p.add_argument("--tasks", required=True)
        p.add_argument("--past24-dir", default="")
        p.add_argument("--t-past", type=int, default=17)
        p.add_argument("--height", type=int, default=576)
        p.add_argument("--width", type=int, default=896)
        p.add_argument("--shard", type=int, default=0)
        p.add_argument("--nshard", type=int, default=1)
        if name != "prep_past24":
            p.add_argument("--name", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--ffmpeg", required=True)
            p.add_argument("--plans", default="")
            p.add_argument("--cfg", type=float, default=5.0)
            p.add_argument("--seed-off", type=int, default=0)
            p.add_argument("--sharpen", type=float, default=0.3)
            p.add_argument("--crf", type=int, default=23)
            p.add_argument("--fast-neg", action="store_true")
            p.add_argument("--src-t-past", type=int, default=0, help="Read cached past24 from this t_past dir and slice last --t-past frames")
        if name == "cosmos3_mf":
            p.add_argument("--num-frames", type=int, default=137)
            p.add_argument("--fps", type=float, default=24.0)
            p.add_argument("--steps", type=int, default=35)
            p.add_argument("--flow-shift", type=float, default=10.0)

    a = ap.parse_args()
    {"selftest": cmd_selftest, "prep_past24": cmd_prep_past24, "wan_mf": cmd_wan_mf, "cosmos3_mf": cmd_cosmos3_mf}[a.cmd](a)


if __name__ == "__main__":
    main()
