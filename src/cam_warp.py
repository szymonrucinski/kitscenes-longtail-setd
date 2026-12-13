"""Geometric camera-motion warp for SDEdit guidance and flow-correlated noise.

Uses the KITScenes LongTail camera intrinsics and extrinsics and a simple 3D scene (flat road at
z = -1.65 m, side walls, far sky) to warp the last past frame along a planned 25-point ego trajectory.
"""
import numpy as np
import torch
import torch.nn.functional as F

IMG_W, IMG_H = 3504, 2272
CAM_HEIGHT_M = 1.65
WALL_LAT_M = 10.0
FAR_M = 120.0

CALIB = {
    "front": dict(
        f=(1841.0, 1841.0), c=(1765.0, 1139.0),
        R=[[0.01709344, -0.99983669, 0.00586657], [0.00538969, -0.0057752, -0.9999688], [0.99983937, 0.01712452, 0.00529009]],
        t=[-0.0183397, -0.18646863, -0.20817565],
    ),
    "front_left": dict(
        f=(1844.0, 1844.0), c=(1764.0, 1131.0),
        R=[[0.87490947, -0.48422726, 0.00757555], [0.00382071, -0.00874058, -0.9999545], [0.48427144, 0.87489861, -0.00579713]],
        t=[-0.00990917, -0.18619818, -0.19092926],
    ),
    "front_right": dict(
        f=(1845.0, 1845.0), c=(1749.0, 1138.0),
        R=[[-8.51906736e-01, -5.23693303e-01, 4.85398655e-04], [1.04631263e-03, -2.62893385e-03, -9.99995998e-01], [5.23692486e-01, -8.51902824e-01, 2.78755405e-03]],
        t=[-0.00863543, -0.18592461, -0.22478478],
    ),
    "rear": dict(
        f=(1845.0, 1845.0), c=(1765.0, 1135.0),
        R=[[-2.32531565e-02, 9.99699927e-01, -7.70433147e-03], [-9.34666883e-04, -7.72815425e-03, -9.99969706e-01], [-9.99729168e-01, -2.32452442e-02, 1.11409296e-03]],
        t=[0.01893959, -0.18635925, -0.20259226],
    ),
    "rear_left": dict(
        f=(1843.0, 1843.0), c=(1769.0, 1136.0),
        R=[[0.85288016, 0.52210461, 0.00148434], [0.00680007, -0.00826537, -0.99994272], [-0.52206244, 0.85284141, -0.01059972]],
        t=[0.00806251, -0.18614501, -0.18860823],
    ),
    "rear_right": dict(
        f=(1847.0, 1847.0), c=(1756.0, 1148.0),
        R=[[-8.81148667e-01, 4.72814031e-01, 4.89123238e-03], [-4.20872288e-03, 2.50132715e-03, -9.99988016e-01], [-4.72820592e-01, -8.81158694e-01, -2.14095393e-04]],
        t=[0.01272224, -0.18561945, -0.22249366],
    ),
}


def ego_states(traj25, n_frames=121, fps=24.0):
    """Interpolate (x, y) position and heading psi at t = i / fps from 25 future points at 0.2..5.0 s."""
    pts = np.vstack([[0.0, 0.0], np.asarray(traj25, float)])
    tp = np.arange(26) * 0.2
    d = np.diff(pts, axis=0)
    hs, last = [], 0.0
    for dx, dy in d:
        if np.hypot(dx, dy) > 0.02:
            last = float(np.arctan2(dy, dx))
        hs.append(last)
    h_pt = np.unwrap(np.concatenate([[0.0], hs]))
    t = np.arange(n_frames) / float(fps)
    pos = np.stack([np.interp(t, tp, pts[:, 0]), np.interp(t, tp, pts[:, 1])], axis=1)
    psi = np.interp(t, tp, h_pt)
    return pos, psi


def intrinsics_px(cam, h, w):
    (fx, fy), (cx, cy) = CALIB[cam]["f"], CALIB[cam]["c"]
    return float(fx * w / IMG_W), float(fy * h / IMG_H), float(cx * w / IMG_W), float(cy * h / IMG_H)


def compute_sample_grid(cam, traj25, h, w, n_frames=121, fps=24.0, wall_lat=WALL_LAT_M, device="cpu"):
    """Return normalized grid_sample coordinates (n_frames, h, w, 2) in [-1, 1] mapping target pixels to frame 0."""
    fx, fy, cx, cy = intrinsics_px(cam, h, w)
    R = torch.tensor(CALIB[cam]["R"], dtype=torch.float32, device=device)
    tc = torch.tensor(CALIB[cam]["t"], dtype=torch.float32, device=device)
    pos_np, psi_np = ego_states(traj25, n_frames=n_frames, fps=fps)
    pos = torch.tensor(pos_np, dtype=torch.float32, device=device)
    psi = torch.tensor(psi_np, dtype=torch.float32, device=device)

    v = torch.arange(h, dtype=torch.float32, device=device) + 0.5
    u = torch.arange(w, dtype=torch.float32, device=device) + 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    d_cam = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(uu)], dim=-1)

    d_local = torch.einsum("ij,hwj->hwi", R.T, d_cam)
    dz = d_local[..., 2]
    dy = d_local[..., 1].abs()
    o_local_z = float(-(R.T @ tc)[2].item())
    tau_ground = torch.where(
        dz < -0.015,
        (-CAM_HEIGHT_M - o_local_z) / dz.clamp(max=-0.015),
        torch.full_like(dz, FAR_M),
    )
    tau_wall = (wall_lat / dy.clamp(min=0.05)).clamp(min=3.0, max=FAR_M)
    tau_below = torch.minimum(tau_ground, tau_wall).clamp(min=2.5, max=FAR_M)
    w_sky = (dz / 0.25).clamp(0.0, 1.0)
    tau_above = (1.0 - w_sky) * tau_wall + w_sky * FAR_M
    tau = torch.where(dz < 0.0, tau_below, tau_above)

    o_local = -(R.T @ tc)
    P_local = o_local[None, None, :] + tau[..., None] * d_local

    c = torch.cos(psi)[:, None, None]
    s = torch.sin(psi)[:, None, None]
    lx, ly, lz = P_local[..., 0][None], P_local[..., 1][None], P_local[..., 2][None]
    vx = c * lx - s * ly + pos[:, 0][:, None, None]
    vy = s * lx + c * ly + pos[:, 1][:, None, None]
    vz = lz.expand(n_frames, -1, -1)

    cx0 = R[0, 0] * vx + R[0, 1] * vy + R[0, 2] * vz + tc[0]
    cy0 = R[1, 0] * vx + R[1, 1] * vy + R[1, 2] * vz + tc[1]
    cz0 = (R[2, 0] * vx + R[2, 1] * vy + R[2, 2] * vz + tc[2]).clamp(min=0.25)

    u0 = fx * (cx0 / cz0) + cx
    v0 = fy * (cy0 / cz0) + cy
    gx = 2.0 * (u0 / float(w)) - 1.0
    gy = 2.0 * (v0 / float(h)) - 1.0
    return torch.stack([gx, gy], dim=-1)


def warp_video(img_rgb_u8, cam, traj25, h, w, n_frames=121, fps=24.0, wall_lat=WALL_LAT_M, device="cpu"):
    """Warp a single (h, w, 3) uint8 frame along traj25 -> float32 tensor (1, 3, n_frames, h, w) in [-1, 1]."""
    grid = compute_sample_grid(cam, traj25, h, w, n_frames=n_frames, fps=fps, wall_lat=wall_lat, device=device)
    img_t = torch.from_numpy(np.ascontiguousarray(img_rgb_u8)).to(device=device, dtype=torch.float32)
    img_t = (img_t.permute(2, 0, 1) / 127.5 - 1.0).unsqueeze(0).expand(n_frames, -1, -1, -1)
    outs = []
    for i in range(0, n_frames, 32):
        outs.append(F.grid_sample(img_t[i:i + 32], grid[i:i + 32], mode="bilinear", padding_mode="reflection", align_corners=False))
    vid = torch.cat(outs, dim=0)
    vid[0] = img_t[0]
    return vid.permute(1, 0, 2, 3).unsqueeze(0)


def compute_step_coords(cam, traj25, h, w, n_frames=31, fps=6.0, wall_lat=WALL_LAT_M, device="cpu"):
    """Return pixel-space backward source coordinates (u_prev, v_prev) of shape (n_frames-1, h, w)
    mapping each pixel in latent frame k (k=1..n_frames-1) back to its 3D-corridor source in frame k-1."""
    fx, fy, cx, cy = intrinsics_px(cam, h, w)
    R = torch.tensor(CALIB[cam]["R"], dtype=torch.float32, device=device)
    tc = torch.tensor(CALIB[cam]["t"], dtype=torch.float32, device=device)
    pos_np, psi_np = ego_states(traj25, n_frames=n_frames, fps=fps)

    dp_world = pos_np[1:] - pos_np[:-1]
    psi_prev = psi_np[:-1]
    dpsi = psi_np[1:] - psi_np[:-1]
    cp, sp = np.cos(psi_prev), np.sin(psi_prev)
    dpx = cp * dp_world[:, 0] + sp * dp_world[:, 1]
    dpy = -sp * dp_world[:, 0] + cp * dp_world[:, 1]

    dpos = torch.tensor(np.stack([dpx, dpy], axis=1), dtype=torch.float32, device=device)
    dpsi_t = torch.tensor(dpsi, dtype=torch.float32, device=device)

    v = torch.arange(h, dtype=torch.float32, device=device) + 0.5
    u = torch.arange(w, dtype=torch.float32, device=device) + 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    d_cam = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(uu)], dim=-1)
    d_local = torch.einsum("ij,hwj->hwi", R.T, d_cam)
    dz = d_local[..., 2]
    dy = d_local[..., 1].abs()
    o_local = -(R.T @ tc)
    o_local_z = float(o_local[2].item())
    tau_ground = torch.where(
        dz < -0.015,
        (-CAM_HEIGHT_M - o_local_z) / dz.clamp(max=-0.015),
        torch.full_like(dz, FAR_M),
    )
    tau_wall = (wall_lat / dy.clamp(min=0.05)).clamp(min=3.0, max=FAR_M)
    tau_below = torch.minimum(tau_ground, tau_wall).clamp(min=2.5, max=FAR_M)
    w_sky = (dz / 0.25).clamp(0.0, 1.0)
    tau_above = (1.0 - w_sky) * tau_wall + w_sky * FAR_M
    tau = torch.where(dz < 0.0, tau_below, tau_above)
    P_local = o_local[None, None, :] + tau[..., None] * d_local

    c = torch.cos(dpsi_t)[:, None, None]
    s = torch.sin(dpsi_t)[:, None, None]
    lx, ly, lz = P_local[..., 0][None], P_local[..., 1][None], P_local[..., 2][None]
    vx = c * lx - s * ly + dpos[:, 0][:, None, None]
    vy = s * lx + c * ly + dpos[:, 1][:, None, None]
    vz = lz.expand(n_frames - 1, -1, -1)

    cx0 = R[0, 0] * vx + R[0, 1] * vy + R[0, 2] * vz + tc[0]
    cy0 = R[1, 0] * vx + R[1, 1] * vy + R[1, 2] * vz + tc[1]
    cz0 = (R[2, 0] * vx + R[2, 1] * vy + R[2, 2] * vz + tc[2]).clamp(min=0.25)
    u_prev = fx * (cx0 / cz0) + cx - 0.5
    v_prev = fy * (cy0 / cz0) + cy - 0.5
    return u_prev, v_prev


def generate_flow_noise(
    cam, traj25, channels, t_lat, h_lat, w_lat, seed,
    rho=0.90, upsample=4, wall_lat=WALL_LAT_M, device="cpu",
):
    """Exact N(0,1) spatially-white, flow-correlated Gaussian latent noise (Go-with-the-Flow style).

    Advects an upsampled (upsample*h_lat, upsample*w_lat) i.i.d. N(0,1) noise grid frame-by-frame
    using collision-free nearest-neighbor transport (each source subpixel maps to at most one
    destination subpixel, via deterministic scatter_reduce amin on subpixel rounding error; OOB and
    colliding pixels receive fresh i.i.d. N(0,1)), mixes with temporal innovation sqrt(1-rho), and
    downsamples by exact variance-preserving block sum / upsample.

    Result shape: (1, channels, t_lat, h_lat, w_lat), float32, exact spatial i.i.d. N(0,1).
    """
    S = int(upsample)
    Hs, Ws = h_lat * S, w_lat * S
    n_pix = Hs * Ws
    lat_fps = float(t_lat - 1) / 5.0
    u_prev, v_prev = compute_step_coords(cam, traj25, Hs, Ws, n_frames=t_lat, fps=lat_fps, wall_lat=wall_lat, device=device)

    gen = torch.Generator(device=device).manual_seed(int(seed))
    E = torch.randn((channels, Hs, Ws), generator=gen, device=device, dtype=torch.float32)
    z_frames = [E.view(channels, h_lat, S, w_lat, S).sum(dim=(2, 4)) / float(S)]

    a_keep = float(np.sqrt(rho))
    a_fresh = float(np.sqrt(max(0.0, 1.0 - rho)))
    dst_all = torch.arange(n_pix, device=device, dtype=torch.long)

    for k in range(t_lat - 1):
        uk = u_prev[k].reshape(-1)
        vk = v_prev[k].reshape(-1)
        ji = torch.round(uk).long()
        ii = torch.round(vk).long()
        valid = (ji >= 0) & (ji < Ws) & (ii >= 0) & (ii < Hs)

        fresh = torch.randn((channels, Hs, Ws), generator=gen, device=device, dtype=torch.float32)
        E_adv = fresh.reshape(channels, n_pix).clone()

        if valid.any():
            dst_v = dst_all[valid]
            src_v = ii[valid] * Ws + ji[valid]
            err_v = (uk[valid] - ji[valid].float()).square() + (vk[valid] - ii[valid].float()).square()
            order = torch.argsort(err_v, stable=True)
            src_ord = src_v[order]
            dst_ord = dst_v[order]
            pos = torch.arange(src_ord.numel(), device=device, dtype=torch.long)
            winner = torch.full((n_pix,), src_ord.numel(), dtype=torch.long, device=device)
            winner.scatter_reduce_(0, src_ord, pos, reduce="amin", include_self=True)
            is_win = winner[src_ord] == pos
            E_adv[:, dst_ord[is_win]] = E.reshape(channels, n_pix)[:, src_ord[is_win]]

        E_adv = E_adv.view(channels, Hs, Ws)
        if a_fresh > 0.0:
            innov = torch.randn((channels, Hs, Ws), generator=gen, device=device, dtype=torch.float32)
            E = a_keep * E_adv + a_fresh * innov
        else:
            E = E_adv
        z_frames.append(E.view(channels, h_lat, S, w_lat, S).sum(dim=(2, 4)) / float(S))

    return torch.stack(z_frames, dim=1).unsqueeze(0)


def selftest():
    h, w = 144, 224
    straight = np.outer(np.arange(1, 26) * 0.2, [15.0, 0.0])
    for cam in CALIB:
        grid = compute_sample_grid(cam, straight, h, w, n_frames=13, fps=2.4)
        u = (torch.arange(w, dtype=torch.float32) + 0.5) * 2.0 / w - 1.0
        v = (torch.arange(h, dtype=torch.float32) + 0.5) * 2.0 / h - 1.0
        gv, gu = torch.meshgrid(v, u, indexing="ij")
        err0 = float((grid[0, ..., 0] - gu).abs().max() + (grid[0, ..., 1] - gv).abs().max())
        assert err0 < 1e-4, f"{cam} frame 0 non-identity err={err0}"

    gl = compute_sample_grid("front_left", straight, h, w, n_frames=13, fps=2.4)
    gr = compute_sample_grid("front_right", straight, h, w, n_frames=13, fps=2.4)
    dx_fl = float((gl[0, h // 2:, :, 0] - gl[2, h // 2:, :, 0]).median())
    dx_fr = float((gr[0, h // 2:, :, 0] - gr[2, h // 2:, :, 0]).median())
    assert dx_fl < -0.02 and dx_fr > 0.02, f"side parallax sign wrong: fl={dx_fl:.4f}, fr={dx_fr:.4f}"

    th = np.arange(1, 26) * 0.2 / 5.0 * 0.4
    left = np.stack([40.0 * np.sin(th), 40.0 * (1.0 - np.cos(th))], axis=1)
    gf = compute_sample_grid("front", left, h, w, n_frames=13, fps=2.4)
    gb = compute_sample_grid("rear", left, h, w, n_frames=13, fps=2.4)
    yaw_f = float((gf[0, h // 3:2 * h // 3, :, 0] - gf[2, h // 3:2 * h // 3, :, 0]).median())
    yaw_r = float((gb[0, h // 3:2 * h // 3, :, 0] - gb[2, h // 3:2 * h // 3, :, 0]).median())
    assert yaw_f > 0.01 and yaw_r > 0.01, f"left turn yaw sign mismatch: front={yaw_f:.4f}, rear={yaw_r:.4f}"

    img = np.full((h, w, 3), 128, dtype=np.uint8)
    vid = warp_video(img, "front", straight, h, w, n_frames=9, fps=24.0)
    assert vid.shape == (1, 3, 9, h, w) and vid.min() >= -1.01 and vid.max() <= 1.01

    z = generate_flow_noise("front_left", straight, channels=48, t_lat=31, h_lat=36, w_lat=56, seed=42, rho=0.90)
    assert z.shape == (1, 48, 31, 36, 56)
    z_last = z[0, :, -1]
    m_val, s_val = float(z_last.mean()), float(z_last.std())
    sp_corr = float((z_last[:, :, :-1] * z_last[:, :, 1:]).mean())
    assert abs(m_val) < 0.03 and abs(s_val - 1.0) < 0.03, f"Non-N(0,1) marginal: mean={m_val:.4f}, std={s_val:.4f}"
    assert abs(sp_corr) < 0.03, f"Spatial whiteness broken: lag1_corr={sp_corr:.4f}"
    zero_traj = np.zeros((25, 2), dtype=float)
    z_stat = generate_flow_noise("front", zero_traj, channels=48, t_lat=5, h_lat=36, w_lat=56, seed=42, rho=0.90)
    t_corr = float((z_stat[0, :, 0] * z_stat[0, :, 1]).mean())
    assert 0.91 < t_corr < 0.98, f"Stationary temporal corr wrong: {t_corr:.4f}"
    print(
        f"CAM_WARP SELFTEST OK (dx_fl={dx_fl:+.3f}, dx_fr={dx_fr:+.3f}, yaw_f={yaw_f:+.3f}, yaw_r={yaw_r:+.3f}, "
        f"flow_noise mean={m_val:+.4f}, std={s_val:.4f}, sp_corr={sp_corr:+.4f}, t_corr={t_corr:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    selftest()
