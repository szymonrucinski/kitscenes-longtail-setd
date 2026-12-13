"""Shared Wan 2.2 TI2V-5B helpers: model ID and revision, prompts, plan speed, clip resampling,
unsharp mask and mp4 writing.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
import cam_warp

OUT_W, OUT_H, N_FRAMES, FPS = 876, 568, 25, 5
MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
MODEL_REV = "b8fff7315c768468a5333511427288870b2e9635"

NEG_V1 = (
    "blurry, out of focus, low quality, jpeg artifacts, noise, distorted, deformed, warped, smeared, "
    "static, frozen frame, watermark, text, subtitles, overexposed, underexposed, flicker"
)
NEG_V2 = NEG_V1 + (
    ", scene cut, cut to a different place, scene change, transition, teleport, camera switch, montage, "
    "jump cut, time-lapse, fast-forward, speeding up"
)
NEG_V3 = NEG_V2 + (
    ", raindrops on lens, water droplets on glass, wet lens smear, snow blur, snowflakes on lens, "
    "whiteout haze, fog, mist, dark underexposed shadows, motion blur, sensor grain, compression blocks"
)
NEG_V3M = NEG_V2 + (
    ", raindrops on lens, water droplets on glass, wet lens smear, snow blur, snowflakes on lens, "
    "whiteout haze, fog, mist"
)
NEG_V2_DARK = NEG_V2 + (
    ", daylight, daytime, sunny, sunrise, dawn, dusk brightening, brightening, exposure increase, "
    "overbright, blue sky, white sky, glowing sky, bright street lights, daytime road, turning into day"
)
NEG_V4M = (
    NEG_V1
    + ", scene cut, cut to a different place, scene change, transition, teleport, camera switch, montage, jump cut"
    + ", raindrops on lens, water droplets on glass, wet lens smear, snow blur, snowflakes on lens, "
      "whiteout haze, fog, mist, dark underexposed shadows, sensor grain, compression blocks"
)

CAM_VIEW = {
    "front": "Front dashcam view from a car driving forward along the road",
    "front_left": "Front-left side camera view from a moving car; the roadside slides past",
    "front_right": "Front-right side camera view from a moving car; the roadside slides past",
    "rear": "Rear-facing camera view from a car driving forward; the road recedes behind it",
    "rear_left": "Rear-left side camera view from a moving car; the scene slides away backwards",
    "rear_right": "Rear-right side camera view from a moving car; the scene slides away backwards",
}
TYPE_CTX_V2 = {
    "0": "",
    "1": " in heavy rain, wet road",
    "2": " through a road construction zone with cones and barriers",
    "3": " on a multi-lane road with traffic",
    "4": " at an urban intersection with traffic",
    "5": " at night with street lights and headlights",
    "6": " in snow and wintry conditions",
}
TYPE_CTX_V3 = {
    "0": " with clear dry lens and crisp road markings",
    "1": " on a wet road viewed through a clean dry clear camera lens with sharp reflection detail",
    "2": " through a road construction zone with sharp traffic cones, barriers, and clear road markings",
    "3": " on a multi-lane road with sharp vehicle and lane detail",
    "4": " at an urban intersection with sharp road markings and surrounding buildings",
    "5": " under bright street lights and headlights with clean low-noise exposure and sharp contrast",
    "6": " on a winter road viewed through a clean dry clear lens with crisp high-contrast road and roadside detail",
}
TYPE_CTX_V3M = {
    "0": "",
    "1": " on a wet road with clear camera view",
    "2": " through a road construction zone with cones and barriers",
    "3": " on a multi-lane road with traffic",
    "4": " at an urban intersection with traffic",
    "5": " at night with street lights and headlights",
    "6": " on a winter road with clear camera view",
}
MOTION_V2 = {
    "front": ("view ahead", "the road ahead comes closer"),
    "rear": ("view behind", "the road behind recedes"),
    "front_left": ("view to the front-left", "the roadside slides past"),
    "front_right": ("view to the front-right", "the roadside slides past"),
    "rear_left": ("view to the rear-left", "the scene slides away backwards"),
    "rear_right": ("view to the rear-right", "the scene slides away backwards"),
}
MOTION_V4M_FAST = {
    "front": ("view ahead", "the road surface, lane markings, and roadside rush steadily toward the camera"),
    "rear": ("view behind", "the road surface and roadside recede rapidly behind the car"),
    "front_left": ("view to the front-left", "the road surface, guardrails, signs, and trees rush past continuously from right to left"),
    "front_right": ("view to the front-right", "the road surface, guardrails, signs, and trees rush past continuously from left to right"),
    "rear_left": ("view to the rear-left", "the road surface, guardrails, and roadside sweep away continuously"),
    "rear_right": ("view to the rear-right", "the road surface, guardrails, and roadside sweep away continuously"),
}
SPLITS = {
    "val": ("val.jsonl", "val"),
    "test": ("test_test-00000-of-00001.jsonl", "test_test-00000-of-00001"),
}


def build_prompt(pv, cam, meta, speed):
    t = (meta.get("scenario_type") or "0").split()[0]
    instr = meta.get("driving_instruction", "drive on")
    if pv == "v1":
        return (
            f"{CAM_VIEW[cam]}{TYPE_CTX_V2.get(t, '')}. Instruction: {instr}. "
            "Realistic, sharp, detailed, natural lighting, continuous smooth camera motion, other cars moving."
        )
    view, flow = MOTION_V2[cam]
    if pv == "v2":
        if speed < 1.0:
            mot = "The car is standing still and waiting; the camera does not move. Other road users move naturally."
        else:
            kmh = int(round(speed * 3.6 / 5) * 5)
            pace = "slowly" if kmh <= 30 else ("at moderate speed" if kmh <= 70 else "fast")
            mot = f"The car drives {pace}, about {kmh} km/h; {flow} at a steady pace."
        return (
            f"Single continuous shot from a camera fixed on a car, {view}{TYPE_CTX_V2.get(t, '')}, the same street throughout. "
            f"{mot} Instruction: {instr}. Realistic, sharp, detailed, natural lighting."
        )
    if pv == "v3":
        if speed < 1.0:
            mot = (
                f"The car creeps forward very gently at about 3 km/h; {flow} slowly and smoothly "
                "while surrounding road users move naturally."
            )
        else:
            kmh = int(round(speed * 3.6 / 5) * 5)
            pace = "slowly" if kmh <= 30 else ("at moderate speed" if kmh <= 70 else "fast")
            mot = f"The car drives {pace}, about {kmh} km/h; {flow} at a steady pace."
        return (
            f"Single continuous shot from a camera fixed on a car, {view}{TYPE_CTX_V3.get(t, '')}, the same street throughout. "
            f"{mot} Instruction: {instr}. Ultra-sharp, high contrast, clean optical clarity, detailed textures, natural lighting."
        )
    if pv == "v2_dark":
        if speed < 1.0:
            mot = "The car is standing still and waiting; the camera does not move. Other road users move naturally."
        else:
            kmh = int(round(speed * 3.6 / 5) * 5)
            pace = "slowly" if kmh <= 30 else ("at moderate speed" if kmh <= 70 else "fast")
            mot = f"The car drives {pace}, about {kmh} km/h; {flow} at a steady pace."
        return (
            f"Single continuous shot from a camera fixed on a car, {view} at night in very dark low-light conditions "
            "with dim distant lights and dark shadows, preserving the exact dark nighttime exposure and dark sky "
            f"throughout, the same dark street throughout. {mot} Instruction: {instr}. "
            "Realistic dark night dashcam footage, natural low-light exposure, no brightening, no exposure shift."
        )
    if pv == "v3m":
        if speed < 1.0:
            mot = "The car is standing still and waiting; the camera does not move. Other road users move naturally."
        else:
            kmh = int(round(speed * 3.6 / 5) * 5)
            pace = "slowly" if kmh <= 30 else ("at moderate speed" if kmh <= 70 else "fast")
            mot = f"The car drives {pace}, about {kmh} km/h; {flow} at a steady pace."
        return (
            f"Single continuous shot from a camera fixed on a car, {view}{TYPE_CTX_V3M.get(t, '')}, the same street throughout. "
            f"{mot} Instruction: {instr}. Realistic, sharp, detailed, natural lighting."
        )
    if pv == "v3c":
        if speed < 1.0:
            mot = "The car is standing still and waiting; the camera does not move. Other road users move naturally."
        else:
            kmh = int(round(speed * 3.6 / 5) * 5)
            pace = "slowly" if kmh <= 30 else ("at moderate speed" if kmh <= 70 else "fast")
            mot = f"The car drives {pace}, about {kmh} km/h; {flow} at a steady pace."
        return (
            f"Single continuous shot from a camera fixed on a car, {view}{TYPE_CTX_V3.get(t, '')}, the same street throughout. "
            f"{mot} Instruction: {instr}. Ultra-sharp, high contrast, clean optical clarity, detailed textures, natural lighting."
        )
    if pv == "v4m":
        if speed < 1.0:
            mot = "The car is standing still and waiting; the camera does not move. Other road users move naturally."
            anchor = ", the same street throughout"
        elif speed < 5.0:
            kmh = max(5, int(round(speed * 3.6 / 5) * 5))
            mot = f"The car moves forward slowly at about {kmh} km/h; {flow} smoothly."
            anchor = ", the same street throughout"
        else:
            kmh = int(round(speed * 3.6 / 5) * 5)
            _, flow_fast = MOTION_V4M_FAST[cam]
            pace = "briskly" if kmh <= 65 else "fast at highway speed"
            mot = (
                f"The car travels forward continuously {pace} at {kmh} km/h with strong continuous forward parallax; "
                f"{flow_fast}."
            )
            anchor = ""
        return (
            f"Single continuous dashcam shot from a camera fixed on a car, {view}{TYPE_CTX_V3.get(t, '')}{anchor}. "
            f"{mot} Instruction: {instr}. Ultra-sharp, high contrast, clean optical clarity, detailed textures, natural lighting."
        )
    raise ValueError(f"Unknown prompt version: {pv}")


def neg_for(pv, speed=0.0):
    if pv == "v1":
        return NEG_V1
    if pv == "v2":
        return NEG_V2
    if pv == "v2_dark":
        return NEG_V2_DARK
    if pv == "v3m":
        return NEG_V3M
    if pv in ("v3", "v3c"):
        return NEG_V3
    if pv == "v4m":
        return NEG_V4M if speed >= 5.0 else NEG_V3
    raise ValueError(pv)


def cv_plan(past, n=5):
    """Constant velocity over the last 1 s of the past."""
    past = np.asarray(past, float)
    v = (past[-1] - past[-1 - n]) / (n * 0.2)
    return np.outer(np.arange(1, 26) * 0.2, v)


def plan_speed(plan):
    """Mean plan speed in m/s over 0-3 s."""
    p = np.vstack([[0.0, 0.0], np.asarray(plan, float)[:15]])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / 3.0)


def pick_indices(total_frames, alpha=1.0):
    max_idx = total_frames - 1
    assert max_idx >= N_FRAMES, f"Need at least {N_FRAMES + 1} frames, got {total_frames}"
    target_end = min(max_idx, max(N_FRAMES, int(round((total_frames - 1) * alpha))))
    raw = [int(round(target_end * j / N_FRAMES)) for j in range(1, N_FRAMES + 1)]
    idx = [max(1, raw[0])]
    for k in range(1, N_FRAMES):
        idx.append(max(idx[-1] + 1, raw[k]))
    if idx[-1] > max_idx:
        idx[-1] = max_idx
        for k in range(N_FRAMES - 2, -1, -1):
            idx[k] = min(idx[k], idx[k + 1] - 1)
    assert len(idx) == N_FRAMES and idx[0] >= 1 and idx[-1] <= max_idx and all(a < b for a, b in zip(idx, idx[1:])), idx
    return idx


def to_clip(frames, alpha=1.0):
    idx = pick_indices(len(frames), alpha=alpha)
    return [np.asarray(Image.fromarray(frames[i]).resize((OUT_W, OUT_H), Image.LANCZOS)) for i in idx], idx


def sharpen(frames, amount, radius=1.0):
    """Pillow UnsharpMask(radius=1.0, percent=round(amount*100), threshold=0)."""
    if not amount:
        return list(frames)
    f = ImageFilter.UnsharpMask(radius=radius, percent=round(amount * 100), threshold=0)
    return [np.asarray(Image.fromarray(np.ascontiguousarray(x)).filter(f)) for x in frames]


def write_mp4(frames_rgb, path, ffmpeg, fps=FPS, crf=23, preset="veryslow", threads=2):
    h, w = frames_rgb[0].shape[:2]
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", preset, "-crf", str(crf), "-threads", str(threads), "-r", str(fps), str(path),
    ]
    p = subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames_rgb), capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode())


def write_master(frames, path, ffmpeg):
    h, w = frames[0].shape[:2]
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", "24", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "10", "-preset", "fast", str(path),
    ]
    p = subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode())


def decode_master(path, ffmpeg):
    fp = Path(ffmpeg).with_name("ffprobe")
    probe = subprocess.run(
        [str(fp) if fp.exists() else "ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(",")
    w, h = int(probe[0]), int(probe[1])
    raw = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3))


def run_sdedit(pipe, img_pil, cam, traj25, prompt, neg, h, w, nf, steps, gs, seed, target_sigma):
    """Flow-matching SDEdit on Wan2.2-TI2V-5B (expand_timesteps=True) starting from a geometric warp."""
    import torch

    device = pipe._execution_device
    tr_dtype = pipe.transformer.dtype
    vae_dtype = pipe.vae.dtype

    prompt_embeds, neg_embeds = pipe.encode_prompt(
        prompt=prompt, negative_prompt=neg, do_classifier_free_guidance=(gs > 1.0),
        num_videos_per_prompt=1, max_sequence_length=512, device=device, dtype=tr_dtype,
    )

    img_np = np.asarray(img_pil, dtype=np.uint8)
    vid_t = cam_warp.warp_video(img_np, cam, traj25, h, w, n_frames=nf, fps=24.0, device=device).to(vae_dtype)
    img0_t = vid_t[:, :, 0:1]

    latents_mean = torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    latents_std = (1.0 / torch.tensor(pipe.vae.config.latents_std, device=device, dtype=torch.float32)).view(1, -1, 1, 1, 1)

    with torch.no_grad():
        z_warp = (pipe.vae.encode(vid_t).latent_dist.mode().float() - latents_mean) * latents_std
        condition = (pipe.vae.encode(img0_t).latent_dist.mode().float() - latents_mean) * latents_std
    del vid_t, img0_t
    torch.cuda.empty_cache()

    first_frame_mask = torch.ones(1, 1, z_warp.shape[2], z_warp.shape[3], z_warp.shape[4], dtype=torch.float32, device=device)
    first_frame_mask[:, :, 0] = 0.0

    pipe.scheduler.set_timesteps(steps, device=device)
    sigmas = pipe.scheduler.sigmas
    candidates = [i for i in range(len(sigmas) - 1) if float(sigmas[i]) <= target_sigma]
    start_idx = candidates[0] if candidates else len(sigmas) - 2
    sigma_s = float(sigmas[start_idx])

    pipe.scheduler.timesteps = pipe.scheduler.timesteps[start_idx:]
    pipe.scheduler.sigmas = pipe.scheduler.sigmas[start_idx:]
    pipe.scheduler._step_index = None
    pipe.scheduler._begin_index = None
    pipe.scheduler.model_outputs = [None] * pipe.scheduler.config.solver_order
    pipe.scheduler.timestep_list = [None] * pipe.scheduler.config.solver_order
    pipe.scheduler.lower_order_nums = 0

    gen = torch.Generator(device=device).manual_seed(seed)
    eps = torch.randn(z_warp.shape, generator=gen, device=device, dtype=torch.float32)
    latents = (1.0 - sigma_s) * z_warp + sigma_s * eps

    n_active = len(pipe.scheduler.timesteps)
    with torch.no_grad():
        for t in pipe.scheduler.timesteps:
            latent_model_input = ((1.0 - first_frame_mask) * condition + first_frame_mask * latents).to(tr_dtype)
            temp_ts = (first_frame_mask[0][0][:, ::2, ::2] * t).flatten().unsqueeze(0)
            noise_pred = pipe.transformer(
                hidden_states=latent_model_input, timestep=temp_ts,
                encoder_hidden_states=prompt_embeds, return_dict=False,
            )[0]
            if gs > 1.0:
                noise_uncond = pipe.transformer(
                    hidden_states=latent_model_input, timestep=temp_ts,
                    encoder_hidden_states=neg_embeds, return_dict=False,
                )[0]
                noise_pred = noise_uncond + gs * (noise_pred - noise_uncond)
            latents = pipe.scheduler.step(noise_pred.float(), t, latents, return_dict=False)[0]

        latents = (1.0 - first_frame_mask) * condition + first_frame_mask * latents
        dec_in = (latents / latents_std + latents_mean).to(vae_dtype)
        video = pipe.vae.decode(dec_in, return_dict=False)[0]
    out = ((video[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
    return [out[i] for i in range(out.shape[0])], dict(start_idx=start_idx, sigma_s=round(sigma_s, 4), active_steps=n_active)


def cmd_run(a):
    import torch
    from diffusers import WanImageToVideoPipeline

    data = Path(a.data)
    meta_cache = {}
    for sp, (mf, _) in SPLITS.items():
        mp = data / "meta" / mf
        if mp.exists():
            meta_cache[sp] = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(mp)}

    plans_cache = {}
    if a.plans:
        for pl_str in a.plans.split(","):
            pl_p = Path(pl_str.strip())
            if pl_str.strip() and pl_p.exists():
                for l in open(pl_p):
                    r_pl = json.loads(l)
                    plans_cache[r_pl["scenario_id"]] = np.asarray(r_pl["future_trajectory"], float)

    tasks = [l.split() for l in open(a.tasks) if l.strip() and not l.startswith("#")]
    tasks = tasks[a.shard::a.nshard]
    Path(a.out).mkdir(parents=True, exist_ok=True)

    pipe = WanImageToVideoPipeline.from_pretrained(
        MODEL_ID, revision=MODEL_REV, torch_dtype=torch.bfloat16
    ).to("cuda")

    log = open(Path(a.out) / f"timing_shard{a.shard}.jsonl", "a")
    for cfg_spec, split, sid, cam, *flags in tasks:
        parts = cfg_spec.split(":")
        name, h, w, nf, steps, gs, pv, seed_off = parts[:8]
        extra = parts[8] if len(parts) > 8 else ""
        flow_rho = 0.0
        sdedit_sigma = 0.0
        if extra.startswith("flow"):
            flow_rho = float(extra[4:]) if len(extra) > 4 else 0.90
        elif extra:
            sdedit_sigma = float(extra)
        h, w, nf, steps, gs, seed_off = int(h), int(w), int(nf), int(steps), float(gs), int(seed_off)
        d = Path(a.out) / name / sid
        d.mkdir(parents=True, exist_ok=True)
        out_mp4 = d / f"{cam}.mp4"
        if out_mp4.exists():
            continue

        _, frames_dir = SPLITS[split]
        img_path = sorted((data / "frames" / frames_dir / sid / cam).iterdir())[-1]
        img = Image.open(img_path).convert("RGB").resize((w, h), Image.LANCZOS)

        m = meta_cache[split][sid]
        past = np.asarray(m["trajectory"]["past"], float)
        traj25 = plans_cache[sid] if sid in plans_cache else cv_plan(past)
        speed = plan_speed(traj25)
        prompt = build_prompt(pv, cam, m, speed)
        neg = neg_for(pv, speed=speed)
        seed = int(sid) + 1000 * seed_off

        torch.cuda.synchronize()
        t0 = time.time()
        extra_meta = {"prompt_speed": round(speed, 3), "plan": "file" if sid in plans_cache else "cv1s"}
        if sdedit_sigma > 0.0:
            frames, sd_meta = run_sdedit(pipe, img, cam, traj25, prompt, neg, h, w, nf, steps, gs, seed, sdedit_sigma)
            extra_meta.update(sd_meta)
        elif flow_rho > 0.0:
            z_ch = pipe.vae.config.z_dim
            t_lat = (nf - 1) // pipe.vae_scale_factor_temporal + 1
            h_lat = h // pipe.vae_scale_factor_spatial
            w_lat = w // pipe.vae_scale_factor_spatial
            latents = cam_warp.generate_flow_noise(
                cam, traj25, z_ch, t_lat, h_lat, w_lat, seed=seed, rho=flow_rho, upsample=4, device="cuda"
            )
            extra_meta["flow_rho"] = flow_rho
            extra_meta["lat_std"] = round(float(latents.std()), 4)
            out = pipe(
                image=img, prompt=prompt, negative_prompt=neg, height=h, width=w,
                num_frames=nf, num_inference_steps=steps, guidance_scale=gs,
                latents=latents, output_type="np",
            ).frames[0]
            frames = [(f * 255).round().clip(0, 255).astype(np.uint8) for f in out]
        else:
            out = pipe(
                image=img, prompt=prompt, negative_prompt=neg, height=h, width=w,
                num_frames=nf, num_inference_steps=steps, guidance_scale=gs,
                generator=torch.Generator("cuda").manual_seed(seed), output_type="np",
            ).frames[0]
            frames = [(f * 255).round().clip(0, 255).astype(np.uint8) for f in out]
        torch.cuda.synchronize()
        dt = time.time() - t0

        raw_clip, idx = to_clip(frames, alpha=1.0)
        if "lossless" in flags:
            np.savez_compressed(d / f"{cam}_frames.npz", frames=np.stack(raw_clip))
        final_clip = sharpen(raw_clip, a.sharpen)
        write_mp4(final_clip, out_mp4, a.ffmpeg, crf=a.crf)

        if a.master or "master" in flags:
            md = Path(str(Path(a.out)) + "_masters") / name / sid
            md.mkdir(parents=True, exist_ok=True)
            write_master(frames, md / f"{cam}.mp4", a.ffmpeg)

        r = dict(
            config=name, split=split, sid=sid, cam=cam, num_frames=nf, steps=steps,
            cfg=gs, prompt_ver=pv, seed=seed, sdedit_sigma=sdedit_sigma, sec=round(dt, 2),
            bytes=out_mp4.stat().st_size, sharpen=a.sharpen, crf=a.crf, indices=idx, **extra_meta,
        )
        log.write(json.dumps(r) + "\n")
        log.flush()
        print(json.dumps(r), flush=True)


def _retime_one(args):
    src, out_dir, ffmpeg, amount, crf, alpha = args
    frames = decode_master(src, ffmpeg)
    raw_clip, idx = to_clip(frames, alpha=alpha)
    final_clip = sharpen(raw_clip, amount)
    o = Path(out_dir) / src.parent.name
    o.mkdir(parents=True, exist_ok=True)
    out_mp4 = o / src.name
    write_mp4(final_clip, out_mp4, ffmpeg, crf=crf)
    return dict(
        sid=src.parent.name, cam=src.stem, master_frames=len(frames),
        alpha=round(alpha, 4), indices=idx, sharpen=amount, crf=crf,
        bytes=out_mp4.stat().st_size,
    )


def cmd_retime(a):
    meta = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(a.meta)}
    plans = {}
    if a.plans and Path(a.plans).exists():
        plans = {json.loads(l)["scenario_id"]: np.asarray(json.loads(l)["future_trajectory"], float) for l in open(a.plans)}

    cams = {"front", "front_left", "front_right", "rear", "rear_left", "rear_right"}
    srcs = sorted(p for p in Path(a.src).glob("*/*.mp4") if p.stem in cams)
    jobs = []
    for p in srcs:
        sid = p.parent.name
        if sid in plans:
            pl = plans[sid]
            v_plan = float(np.mean(np.linalg.norm(np.diff(pl, axis=0), axis=1)) / 0.2)
        else:
            past = np.asarray(meta[sid]["trajectory"]["past"], float)
            v_plan = float(np.linalg.norm(past[-1] - past[-2]) / 0.2)
        alpha = a.fixed_alpha if a.fixed_alpha > 0 else float(np.clip((v_plan + 2.0) / (a.v_ref + 2.0), 0.40, 1.00))
        jobs.append((p, a.out, a.ffmpeg, a.sharpen, a.crf, alpha))

    Path(a.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex, open(Path(a.out) / "retime_manifest.jsonl", "w") as mf:
        for r in ex.map(_retime_one, jobs):
            mf.write(json.dumps(r) + "\n")
    print(f"retime: {len(jobs)} masters -> {a.out} (sharpen={a.sharpen}, crf={a.crf})", flush=True)


def cmd_selftest():
    y, x = np.mgrid[0:568, 0:876]
    pat = np.stack([
        (x // 8 * 37 + y // 8 * 101) % 256,
        (x * 3 + y * 5) % 256,
        ((x // 16 + y // 16) % 2) * 180 + 40,
    ], axis=2).astype(np.uint8)
    h = hashlib.sha256(sharpen([pat], 0.3)[0].tobytes()).hexdigest()
    expected = "d30a3ecf968a3f99e933969ad1d47c1b1786c6a173462f36b4e93acc617776d1"
    assert h == expected, f"Sharpen hash mismatch: {h} != {expected}"

    idx_121 = pick_indices(121, alpha=1.0)
    assert idx_121 == [round(24 * 0.2 * j) for j in range(1, 26)], idx_121
    for nf in (81, 121, 161):
        for alpha in (0.35, 0.5, 0.75, 1.0):
            idx = pick_indices(nf, alpha=alpha)
            assert len(idx) == 25 and idx[0] >= 1 and idx[-1] <= nf - 1
            assert all(a < b for a, b in zip(idx, idx[1:]))

    m_snow = {"scenario_type": "6 Snow", "driving_instruction": "use left lane"}
    p3c_stop = build_prompt("v3c", "front", m_snow, 0.0)
    assert "camera does not move" in p3c_stop and "creeps forward" not in p3c_stop, p3c_stop
    assert "clean dry clear lens" in p3c_stop, p3c_stop

    p4m_hwy = build_prompt("v4m", "front_left", {"scenario_type": "3 Overt", "driving_instruction": "drive on"}, 30.0)
    n4m_hwy = neg_for("v4m", 30.0)
    assert "rush past continuously" in p4m_hwy and "the same street throughout" not in p4m_hwy, p4m_hwy
    assert "scene cut" in n4m_hwy and "fast-forward" not in n4m_hwy, n4m_hwy

    p_dark = build_prompt("v2_dark", "front_left", {"scenario_type": "0 Sel", "driving_instruction": "drive on"}, 8.0)
    n_dark = neg_for("v2_dark", 8.0)
    assert "very dark low-light conditions" in p_dark and "no brightening" in p_dark, p_dark
    assert "daylight" in n_dark and "brightening" in n_dark and "bright street lights" in n_dark, n_dark

    p_v3m_snow = build_prompt("v3m", "front", m_snow, 5.0)
    n_v3m = neg_for("v3m", 5.0)
    assert "winter road with clear camera view" in p_v3m_snow and "Ultra-sharp" not in p_v3m_snow, p_v3m_snow
    assert "snow blur" in n_v3m and "dark underexposed shadows" not in n_v3m, n_v3m

    assert abs(plan_speed(np.outer(np.arange(1, 26) * 0.2, [10.0, 0.0])) - 10.0) < 1e-6

    cam_warp.selftest()
    print("WAN_COMMON SELFTEST OK", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--tasks", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--ffmpeg", required=True)
    r.add_argument("--plans", default="")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshard", type=int, default=1)
    r.add_argument("--master", action="store_true")
    r.add_argument("--sharpen", type=float, default=0.3)
    r.add_argument("--crf", type=int, default=23)

    rt = sub.add_parser("retime")
    rt.add_argument("--src", required=True)
    rt.add_argument("--out", required=True)
    rt.add_argument("--meta", required=True)
    rt.add_argument("--plans", default="")
    rt.add_argument("--ffmpeg", required=True)
    rt.add_argument("--sharpen", type=float, default=0.3)
    rt.add_argument("--crf", type=int, default=23)
    rt.add_argument("--v-ref", type=float, default=14.0)
    rt.add_argument("--fixed-alpha", type=float, default=-1.0)
    rt.add_argument("--jobs", type=int, default=8)

    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        cmd_selftest()
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "retime":
        cmd_retime(a)
