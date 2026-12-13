"""Prompt builder and depth-reprojection SDEdit for Wan 2.2 TI2V-5B.

fw_gen.py and wave1_gen.py use build_prompt_fast. The SDEdit path reprojects the 6 cameras through
Depth-Anything-V2 metric depth and was not used for the submitted clips.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import wan_common
import cam_warp

CAMERAS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
DA2_REPO = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
SPLITS = {
    "val": ("val.jsonl", "val"),
    "test": ("test_test-00000-of-00001.jsonl", "test_test-00000-of-00001"),
}

# NEG_V2 without "time-lapse, fast-forward, speeding up": those phrases suppress camera motion.
NEG_V2_FAST = (
    wan_common.NEG_V1
    + ", scene cut, cut to a different place, scene change, transition, teleport, camera switch, montage, jump cut"
)


def build_prompt_fast(cam, meta, traj25, pv="v2"):
    """Prompt with speed + explicit steering/acceleration cue from traj25; keeps v2 stationary clause when stopped."""
    speed = wan_common.plan_speed(traj25)
    if speed < 1.5:
        return wan_common.build_prompt(pv, cam, meta, speed), wan_common.neg_for(pv, speed=speed)

    d = np.diff(np.vstack([[0.0, 0.0], np.asarray(traj25, float)]), axis=0)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    dyaw_deg = float(np.degrees(h[-1] - h[0]))
    if dyaw_deg > 10.0:
        turn_txt = " turning smoothly to the left"
    elif dyaw_deg < -10.0:
        turn_txt = " turning smoothly to the right"
    else:
        turn_txt = ""

    t = (meta.get("scenario_type") or "0").split()[0]
    instr = meta.get("driving_instruction", "drive on")
    view, flow = wan_common.MOTION_V2[cam]
    kmh = int(round(speed * 3.6 / 5) * 5)
    pace = "slowly" if kmh <= 30 else ("at moderate speed" if kmh <= 70 else "fast")
    ctx_map = wan_common.TYPE_CTX_V3M if pv == "v3m" else wan_common.TYPE_CTX_V2
    mot = f"The car drives {pace}{turn_txt}, about {kmh} km/h; {flow} smoothly."
    prompt = (
        f"Single continuous shot from a camera fixed on a car, {view}{ctx_map.get(t, '')}, the same street throughout. "
        f"{mot} Instruction: {instr}. Realistic, sharp, detailed, natural lighting."
    )
    neg = NEG_V2_FAST
    if pv == "v3m":
        neg = NEG_V2_FAST + ", raindrops on lens, water droplets on glass, wet lens smear, snow blur, snowflakes on lens, whiteout haze, fog, mist"
    return prompt, neg


@torch.no_grad()
def estimate_depths_6cam(imgs_by_cam, da2_proc, da2_model, h, w, dev):
    """Run Depth-Anything-V2-Metric-Outdoor on all 6 t=0 images -> {cam: float32 [H, W] depth in meters}."""
    depths = {}
    pil_list = [Image.fromarray(imgs_by_cam[c]) for c in CAMERAS]
    inputs = da2_proc(images=pil_list, return_tensors="pt").to(dev)
    pred = da2_model(**inputs).predicted_depth
    pred = F.interpolate(pred.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)[:, 0]
    pred = pred.clamp(min=1.0, max=120.0)
    for i, c in enumerate(CAMERAS):
        depths[c] = pred[i]

    fx, fy, cx, cy = cam_warp.intrinsics_px("front", h, w)
    R = torch.tensor(cam_warp.CALIB["front"]["R"], dtype=torch.float32, device=dev)
    tc = torch.tensor(cam_warp.CALIB["front"]["t"], dtype=torch.float32, device=dev)
    o_z = float(-(R.T @ tc)[2].item())
    v0, v1 = int(0.72 * h), int(0.92 * h)
    u0, u1 = int(0.35 * w), int(0.65 * w)
    vv, uu = torch.meshgrid(
        torch.arange(v0, v1, device=dev, dtype=torch.float32) + 0.5,
        torch.arange(u0, u1, device=dev, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    z_patch = depths["front"][v0:v1, u0:u1]
    d_cam = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(uu)], dim=-1)
    d_loc_z = torch.einsum("j,hwj->hw", R[:, 2], d_cam)
    valid = (d_loc_z < -0.05) & (z_patch < 40.0)
    scale = 1.0
    if int(valid.sum()) >= 100:
        h_est = -(o_z + z_patch[valid] * d_loc_z[valid])
        med_h = float(h_est.median().item())
        if 0.6 <= med_h <= 4.5:
            scale = float(np.clip(cam_warp.CAM_HEIGHT_M / med_h, 0.70, 1.50))
            for c in CAMERAS:
                depths[c] = (depths[c] * scale).clamp(min=1.0, max=150.0)
    return depths, scale


@torch.no_grad()
def build_point_cloud_6cam(imgs_by_cam, depths_by_cam, h, w, dev):
    """Unproject all 6 cameras into unified t=0 vehicle frame.

    Returns (P_veh [N, 3] float32, RGB [N, 3] uint8, cam_ids [N] int16).
    Far sky points (Z >= 95 m) are pushed to 400 m so they rotate purely with yaw without tearing.
    """
    pts_list, rgb_list, cid_list = [], [], []
    vv, uu = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32) + 0.5,
        torch.arange(w, device=dev, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    for cid, cam in enumerate(CAMERAS):
        fx, fy, cx, cy = cam_warp.intrinsics_px(cam, h, w)
        R = torch.tensor(cam_warp.CALIB[cam]["R"], dtype=torch.float32, device=dev)
        tc = torch.tensor(cam_warp.CALIB[cam]["t"], dtype=torch.float32, device=dev)
        Z = depths_by_cam[cam].float()
        Z_eff = torch.where(Z >= 95.0, torch.full_like(Z, 400.0), Z)
        px = Z_eff * (uu - cx) / fx
        py = Z_eff * (vv - cy) / fy
        pz = Z_eff
        P_cam = torch.stack([px, py, pz], dim=-1).reshape(-1, 3)
        P_veh = (P_cam - tc[None, :]) @ R
        rgb = torch.from_numpy(np.ascontiguousarray(imgs_by_cam[cam])).to(dev).reshape(-1, 3)
        pts_list.append(P_veh)
        rgb_list.append(rgb)
        cid_list.append(torch.full((P_veh.shape[0],), cid, dtype=torch.int16, device=dev))
    return torch.cat(pts_list, dim=0), torch.cat(rgb_list, dim=0), torch.cat(cid_list, dim=0)


@torch.no_grad()
def pyramid_hole_fill(img_f32, valid_f32):
    """Fill zero-mask holes from a valid-weighted multiscale pyramid while keeping valid pixels 100% intact.

    img_f32: [1, 3, H, W] float32 in [0, 255]; valid_f32: [1, 1, H, W] float32 in {0, 1}.
    """
    if float(valid_f32.min().item()) > 0.5:
        return img_f32
    pyr_img = [img_f32 * valid_f32]
    pyr_w = [valid_f32]
    cur_i, cur_w = pyr_img[0], pyr_w[0]
    for _ in range(5):
        if cur_i.shape[-2] < 16 or cur_i.shape[-1] < 16:
            break
        cur_i = F.avg_pool2d(cur_i, kernel_size=2, stride=2, ceil_mode=True)
        cur_w = F.avg_pool2d(cur_w, kernel_size=2, stride=2, ceil_mode=True)
        pyr_img.append(cur_i)
        pyr_w.append(cur_w)

    bg = pyr_img[-1] / pyr_w[-1].clamp(min=1e-6)
    for lvl in range(len(pyr_img) - 2, -1, -1):
        h_l, w_l = pyr_img[lvl].shape[-2:]
        bg_up = F.interpolate(bg, size=(h_l, w_l), mode="bilinear", align_corners=False)
        wl = pyr_w[lvl]
        has_v = (wl > 1e-4).float()
        cur_est = pyr_img[lvl] / wl.clamp(min=1e-6)
        bg = has_v * cur_est + (1.0 - has_v) * bg_up
    return valid_f32 * img_f32 + (1.0 - valid_f32) * bg


@torch.no_grad()
def render_camera_video(P_veh, RGB, cam_ids, img0_u8, cam, traj25, h, w, n_frames=121, fps=24.0, dev="cuda"):
    """Z-buffered 360-degree 6-cam splat render along traj25 -> uint8 [T, H, W, 3] and mean valid fraction."""
    cid_target = CAMERAS.index(cam)
    fx, fy, cx, cy = cam_warp.intrinsics_px(cam, h, w)
    R = torch.tensor(cam_warp.CALIB[cam]["R"], dtype=torch.float32, device=dev)
    tc = torch.tensor(cam_warp.CALIB[cam]["t"], dtype=torch.float32, device=dev)
    pos_np, psi_np = cam_warp.ego_states(traj25, n_frames=n_frames, fps=fps)

    is_self = (cam_ids == cid_target)
    Px, Py, Pz = P_veh[:, 0], P_veh[:, 1], P_veh[:, 2]
    n_pts = P_veh.shape[0]
    assert n_pts < (1 << 24), f"Point count exceeds 24-bit Z-buffer index: {n_pts}"
    pt_idx_all = torch.arange(n_pts, device=dev, dtype=torch.int64)
    sentinel = (1 << 62) - 1
    hw = h * w

    frames_out = [np.ascontiguousarray(img0_u8)]
    valid_fracs = []
    offsets = ((0, 0, 0), (1, 0, 20), (-1, 0, 20), (0, 1, 20), (0, -1, 20))

    def splat_subset(u0, v0, z_int, pidx):
        zb = torch.full((hw,), sentinel, dtype=torch.int64, device=dev)
        if u0.numel() == 0:
            return zb
        for du, dv, z_pen in offsets:
            uu = u0 + du
            vv = v0 + dv
            ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            flat = vv[ok] * w + uu[ok]
            packed = ((z_int[ok] + z_pen) << 24) | pidx[ok]
            zb.scatter_reduce_(0, flat, packed, reduce="amin", include_self=True)
        return zb

    for t in range(1, n_frames):
        px_t, py_t = float(pos_np[t, 0]), float(pos_np[t, 1])
        c_psi, s_psi = float(np.cos(psi_np[t])), float(np.sin(psi_np[t]))
        dx = Px - px_t
        dy = Py - py_t
        lx = c_psi * dx + s_psi * dy
        ly = -s_psi * dx + c_psi * dy
        lz = Pz

        zc = R[2, 0] * lx + R[2, 1] * ly + R[2, 2] * lz + tc[2]
        in_front = zc > 0.5
        if not bool(in_front.any()):
            frames_out.append(frames_out[-1].copy())
            valid_fracs.append(0.0)
            continue

        xc = R[0, 0] * lx + R[0, 1] * ly + R[0, 2] * lz + tc[0]
        yc = R[1, 0] * lx + R[1, 1] * ly + R[1, 2] * lz + tc[1]
        inv_z = 1.0 / zc.clamp(min=0.5)
        uf = fx * xc * inv_z + cx - 0.5
        vf = fy * yc * inv_z + cy - 0.5

        keep = in_front & (uf >= -1.0) & (uf < float(w)) & (vf >= -1.0) & (vf < float(h))
        keep_self = keep & is_self
        keep_other = keep & (~is_self)

        zb_self = splat_subset(
            torch.round(uf[keep_self]).to(torch.int64),
            torch.round(vf[keep_self]).to(torch.int64),
            (zc[keep_self].clamp(min=0.1, max=500.0) * 1000.0).to(torch.int64),
            pt_idx_all[keep_self],
        )
        zb_other = splat_subset(
            torch.round(uf[keep_other]).to(torch.int64),
            torch.round(vf[keep_other]).to(torch.int64),
            (zc[keep_other].clamp(min=0.1, max=500.0) * 1000.0).to(torch.int64),
            pt_idx_all[keep_other],
        )
        zbuf = torch.where(zb_self < sentinel, zb_self, zb_other)

        valid_1d = zbuf < sentinel
        valid_fracs.append(float(valid_1d.float().mean().item()))
        win_idx = (zbuf & 0xFFFFFF).clamp(max=n_pts - 1)
        img_flat = torch.where(valid_1d[:, None], RGB[win_idx], torch.zeros((hw, 3), dtype=torch.uint8, device=dev))
        img_f32 = img_flat.reshape(h, w, 3).permute(2, 0, 1).unsqueeze(0).float()
        val_f32 = valid_1d.reshape(1, 1, h, w).float()
        filled = pyramid_hole_fill(img_f32, val_f32)
        arr = filled[0].permute(1, 2, 0).clamp(0.0, 255.0).round().to(torch.uint8).cpu().numpy()
        frames_out.append(arr)

    return frames_out, float(np.mean(valid_fracs)) if valid_fracs else 1.0


def run_wan_sdedit_from_frames(pipe, guide_frames_u8, prompt, neg, steps, gs, seed, target_sigma):
    """Flow-matching SDEdit on Wan2.2-TI2V-5B (expand_timesteps=True) starting at first sigma <= target_sigma."""
    device = pipe._execution_device
    tr_dtype = pipe.transformer.dtype
    vae_dtype = pipe.vae.dtype

    prompt_embeds, neg_embeds = pipe.encode_prompt(
        prompt=prompt, negative_prompt=neg, do_classifier_free_guidance=(gs > 1.0),
        num_videos_per_prompt=1, max_sequence_length=512, device=device, dtype=tr_dtype,
    )

    arr = np.stack(guide_frames_u8, axis=0)
    vid_t = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0).float().to(device) / 127.5 - 1.0
    vid_t = vid_t.to(vae_dtype)
    img0_t = vid_t[:, :, 0:1]

    latents_mean = torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    latents_std = (1.0 / torch.tensor(pipe.vae.config.latents_std, device=device, dtype=torch.float32)).view(1, -1, 1, 1, 1)

    with torch.no_grad():
        z_guide = (pipe.vae.encode(vid_t).latent_dist.mode().float() - latents_mean) * latents_std
        condition = (pipe.vae.encode(img0_t).latent_dist.mode().float() - latents_mean) * latents_std
    del vid_t, img0_t

    first_frame_mask = torch.ones(1, 1, z_guide.shape[2], z_guide.shape[3], z_guide.shape[4], dtype=torch.float32, device=device)
    first_frame_mask[:, :, 0] = 0.0

    pipe.scheduler.set_timesteps(steps, device=device)
    sigmas = pipe.scheduler.sigmas
    cands = [i for i in range(len(sigmas) - 1) if float(sigmas[i]) <= target_sigma]
    start_idx = cands[0] if cands else len(sigmas) - 2
    sigma_s = float(sigmas[start_idx])

    pipe.scheduler.timesteps = pipe.scheduler.timesteps[start_idx:]
    pipe.scheduler.sigmas = pipe.scheduler.sigmas[start_idx:]
    pipe.scheduler._step_index = None
    pipe.scheduler._begin_index = None
    if hasattr(pipe.scheduler, "model_outputs"):
        pipe.scheduler.model_outputs = [None] * pipe.scheduler.config.solver_order
    if hasattr(pipe.scheduler, "timestep_list"):
        pipe.scheduler.timestep_list = [None] * pipe.scheduler.config.solver_order
    if hasattr(pipe.scheduler, "lower_order_nums"):
        pipe.scheduler.lower_order_nums = 0

    gen = torch.Generator(device=device).manual_seed(seed)
    eps = torch.randn(z_guide.shape, generator=gen, device=device, dtype=torch.float32)
    if target_sigma >= 0.999:
        latents = eps
    else:
        latents = (1.0 - sigma_s) * z_guide + sigma_s * eps

    n_active = len(pipe.scheduler.timesteps)
    with torch.no_grad():
        for t in pipe.scheduler.timesteps:
            latent_model_input = ((1.0 - first_frame_mask) * condition + first_frame_mask * latents).to(tr_dtype)
            temp_ts = (first_frame_mask[0][0][:, ::2, ::2] * t).flatten().unsqueeze(0)
            noise_cond = pipe.transformer(
                hidden_states=latent_model_input, timestep=temp_ts,
                encoder_hidden_states=prompt_embeds, return_dict=False,
            )[0].float()
            if gs > 1.0:
                noise_uncond = pipe.transformer(
                    hidden_states=latent_model_input, timestep=temp_ts,
                    encoder_hidden_states=neg_embeds, return_dict=False,
                )[0].float()
                noise_pred = noise_uncond + gs * (noise_cond - noise_uncond)
            else:
                noise_pred = noise_cond
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0].float()

        latents = (1.0 - first_frame_mask) * condition + mask_or_one(first_frame_mask) * latents
        z_dec = (latents / latents_std + latents_mean).to(vae_dtype)
        vid = pipe.vae.decode(z_dec, return_dict=False)[0]

    vid_u8 = ((vid[0].permute(1, 2, 3, 0).float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).cpu().numpy()
    return [vid_u8[i] for i in range(vid_u8.shape[0])], sigma_s, n_active


def mask_or_one(m):
    return m


def cmd_selftest(_a):
    dev = "cpu"
    h, w = 72, 112
    rng = np.random.default_rng(0)
    imgs = {c: rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8) for c in CAMERAS}
    depths = {c: torch.full((h, w), 15.0, dtype=torch.float32) for c in CAMERAS}
    P, RGB, cids = build_point_cloud_6cam(imgs, depths, h, w, dev)
    traj0 = np.zeros((25, 2), dtype=float)
    frames, vfrac = render_camera_video(P, RGB, cids, imgs["front"], "front", traj0, h, w, n_frames=5, fps=5.0, dev=dev)
    assert np.array_equal(frames[0], imgs["front"]), "Frame 0 must be bit-exact"
    diff1 = float(np.abs(frames[1].astype(float) - imgs["front"].astype(float)).mean())
    assert diff1 < 1.0 and vfrac > 0.99, f"Zero-motion render mismatch: diff={diff1}, vfrac={vfrac}"

    imgs2 = {c: np.full((h, w, 3), [0, 0, 250], dtype=np.uint8) for c in CAMERAS}
    imgs2["front"] = np.full((h, w, 3), [250, 0, 0], dtype=np.uint8)
    P2, RGB2, cids2 = build_point_cloud_6cam(imgs2, depths, h, w, dev)
    traj_fwd = np.stack([np.linspace(0.4, 10.0, 25), np.zeros(25)], axis=1)
    fr_fl, vf_fl = render_camera_video(P2, RGB2, cids2, imgs2["front_left"], "front_left", traj_fwd, h, w, n_frames=5, fps=5.0, dev=dev)
    red_px = int((fr_fl[-1][:, :, 0] > 200).sum())
    assert red_px > 50, f"Expected cross-camera red handoff from front->front_left, got {red_px} red px"

    imgs3 = {c: np.full((h, w, 3), 240, dtype=np.uint8) for c in CAMERAS}
    depths3 = {c: torch.full((h, w), 50.0, dtype=torch.float32) for c in CAMERAS}
    imgs3["front"][25:45, 45:65] = [0, 250, 0]
    depths3["front"][25:45, 45:65] = 5.0
    P3, RGB3, cids3 = build_point_cloud_6cam(imgs3, depths3, h, w, dev)
    fr_occ, _ = render_camera_video(P3, RGB3, cids3, imgs3["front"], "front", traj0, h, w, n_frames=2, fps=5.0, dev=dev)
    center_g = float(fr_occ[1][35, 55, 1])
    assert center_g > 200.0, f"Z-buffer failed to keep near green object in front: {center_g}"

    assert "scene cut" in NEG_V2_FAST and "jump cut" in NEG_V2_FAST
    assert "time-lapse" not in NEG_V2_FAST and "fast-forward" not in NEG_V2_FAST and "speeding up" not in NEG_V2_FAST

    print(f"H20_DEPTH_SDEDIT SELFTEST OK (id_diff={diff1:.3f}, vfrac={vfrac:.3f}, cross_cam_red={red_px}px, zbuf_g={center_g:.0f})")


def cmd_run(a):
    from diffusers import WanImageToVideoPipeline
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    meta_name, frame_dir_name = SPLITS[a.split]
    data = Path(a.data)
    meta = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(data / "meta" / meta_name)}
    plans = {}
    if a.plans and Path(a.plans).exists():
        for l in open(a.plans):
            r = json.loads(l)
            plans[r["scenario_id"]] = np.asarray(r["future_trajectory"], float)

    sids = [s.strip() for s in a.sids.split(",") if s.strip()]
    sids = sids[a.shard :: a.nshard]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    dev = "cuda"

    need_da2 = any(x != "H20a_fastneg" for x in arms)
    da2_proc = da2_model = None
    if need_da2:
        t0 = time.time()
        da2_proc = AutoImageProcessor.from_pretrained(DA2_REPO, cache_dir=a.da2_cache, local_files_only=True)
        da2_model = AutoModelForDepthEstimation.from_pretrained(DA2_REPO, cache_dir=a.da2_cache, local_files_only=True).eval().to(dev)
        print(f"loaded {DA2_REPO} in {time.time() - t0:.1f}s", flush=True)

    need_wan = any(x != "H20b_reproj_raw" for x in arms)
    pipe = None
    if need_wan:
        t0 = time.time()
        pipe = WanImageToVideoPipeline.from_pretrained(
            wan_common.MODEL_ID, revision=wan_common.MODEL_REV, torch_dtype=torch.bfloat16, local_files_only=True
        ).to(dev)
        print(f"loaded Wan2.2-TI2V-5B in {time.time() - t0:.1f}s", flush=True)

    log_path = out_root / f"timing_shard{a.shard}.jsonl"
    with open(log_path, "a") as log:
        for sid in sids:
            m = meta[sid]
            past = np.asarray(m["trajectory"]["past"], float)
            traj25 = plans[sid] if sid in plans else wan_common.cv_plan(past)
            speed = wan_common.plan_speed(traj25)

            imgs_6 = {}
            for c in CAMERAS:
                p0 = sorted((data / "frames" / frame_dir_name / sid / c).iterdir())[-1]
                imgs_6[c] = np.asarray(Image.open(p0).convert("RGB").resize((a.width, a.height), Image.LANCZOS), dtype=np.uint8)

            guide_videos = {}
            vfracs = {}
            d_scale = 1.0
            if need_da2 and speed >= 1.5:
                t_pc = time.time()
                depths_6, d_scale = estimate_depths_6cam(imgs_6, da2_proc, da2_model, a.height, a.width, dev)
                P_veh, RGB, cids = build_point_cloud_6cam(imgs_6, depths_6, a.height, a.width, dev)
                for c in CAMERAS:
                    guide_videos[c], vfracs[c] = render_camera_video(
                        P_veh, RGB, cids, imgs_6[c], c, traj25, a.height, a.width, n_frames=121, fps=24.0, dev=dev
                    )
                del P_veh, RGB, cids, depths_6
                torch.cuda.empty_cache()
                print(f"sid={sid} 360-deg 6-cam point-cloud render done in {time.time()-t_pc:.1f}s (scale={d_scale:.2f}, vfrac_med={np.median(list(vfracs.values())):.3f})", flush=True)

            for arm in arms:
                arm_dir = out_root / arm / sid
                arm_dir.mkdir(parents=True, exist_ok=True)
                for cam in CAMERAS:
                    out_mp4 = arm_dir / f"{cam}.mp4"
                    if out_mp4.exists():
                        continue
                    steps = 30 if cam == "front" else 15
                    seed = int(sid) + 1000 * a.seed_off
                    prompt, neg = build_prompt_fast(cam, m, traj25, pv=a.pv)

                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t0 = time.time()
                    sigma_used = 0.0
                    n_act = 0

                    if arm == "H20b_reproj_raw":
                        frames = guide_videos[cam] if cam in guide_videos else [imgs_6[cam]] * 121
                    elif arm == "H20a_fastneg":
                        frames, sigma_used, n_act = run_wan_sdedit_from_frames(
                            pipe, [imgs_6[cam]] * 121, prompt, neg, steps, a.cfg, seed, target_sigma=1.0
                        )
                    elif arm == "H20c_reproj_5b_s55":
                        if cam in guide_videos:
                            frames, sigma_used, n_act = run_wan_sdedit_from_frames(
                                pipe, guide_videos[cam], prompt, neg, 24, a.cfg, seed, target_sigma=0.55
                            )
                        else:
                            frames, sigma_used, n_act = run_wan_sdedit_from_frames(
                                pipe, [imgs_6[cam]] * 121, prompt, neg, steps, a.cfg, seed, target_sigma=1.0
                            )
                    elif arm == "H20d_reproj_5b_s70":
                        if cam in guide_videos:
                            frames, sigma_used, n_act = run_wan_sdedit_from_frames(
                                pipe, guide_videos[cam], prompt, neg, 24, a.cfg, seed, target_sigma=0.70
                            )
                        else:
                            frames, sigma_used, n_act = run_wan_sdedit_from_frames(
                                pipe, [imgs_6[cam]] * 121, prompt, neg, steps, a.cfg, seed, target_sigma=1.0
                            )
                    else:
                        raise ValueError(f"Unknown arm: {arm}")

                    torch.cuda.synchronize()
                    dt = time.time() - t0
                    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

                    raw_clip, idx = wan_common.to_clip(frames, alpha=1.0)
                    final_clip = wan_common.sharpen(raw_clip, a.sharpen)
                    wan_common.write_mp4(final_clip, out_mp4, a.ffmpeg, crf=a.crf)

                    rec = dict(
                        config=arm, model="h20_da2_wan5b", split=a.split, sid=sid, cam=cam,
                        height=a.height, width=a.width, steps=steps, active_steps=n_act,
                        sigma=round(sigma_used, 4), depth_scale=round(d_scale, 3),
                        vfrac=round(vfracs.get(cam, 1.0), 3), cfg=a.cfg, seed=seed,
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
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--split", choices=("val", "test"), default="val")
    r.add_argument("--sids", required=True)
    r.add_argument("--arms", default="H20a_fastneg,H20b_reproj_raw,H20c_reproj_5b_s55,H20d_reproj_5b_s70")
    r.add_argument("--plans", default="")
    r.add_argument("--da2-cache", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--ffmpeg", required=True)
    r.add_argument("--height", type=int, default=576)
    r.add_argument("--width", type=int, default=896)
    r.add_argument("--cfg", type=float, default=5.0)
    r.add_argument("--pv", default="v2")
    r.add_argument("--seed-off", type=int, default=0)
    r.add_argument("--sharpen", type=float, default=0.3)
    r.add_argument("--crf", type=int, default=23)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    {"selftest": cmd_selftest, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
