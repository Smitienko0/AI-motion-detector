"""Генератор обучающих сцен: фон, объекты, физика, маски."""
import numpy as np
import cv2
import torch

from config import GenConfig, T_FRAMES, H_IMG, W_IMG
from image_pool import get_pool

_YY, _XX = np.mgrid[0:H_IMG, 0:W_IMG].astype(np.float32)


def _value_noise(H, W, scale, rng):
    gh, gw = H // scale + 2, W // scale + 2
    grid = rng.random((gh, gw)).astype(np.float32)
    ys = np.linspace(0, gh - 1, H)
    xs = np.linspace(0, gw - 1, W)
    yi = np.clip(ys.astype(int), 0, gh - 2)
    xi = np.clip(xs.astype(int), 0, gw - 2)
    yf = (ys - yi)[:, None]
    xf = (xs - xi)[None, :]
    v00 = grid[yi[:, None], xi[None, :]]
    v10 = grid[yi[:, None], xi[None, :] + 1]
    v01 = grid[yi[:, None] + 1, xi[None, :]]
    v11 = grid[yi[:, None] + 1, xi[None, :] + 1]
    return (v00 * (1 - yf) * (1 - xf)
            + v10 * (1 - yf) * xf
            + v01 * yf * (1 - xf)
            + v11 * yf * xf)


def _fbm(H, W, rng, octaves=4):
    out = np.zeros((H, W), np.float32)
    amp = 1.0
    for i in range(octaves):
        out += amp * _value_noise(H, W, max(2, 2 ** (octaves - i + 1)), rng)
        amp *= 0.5
    return out / (out.max() + 1e-6)


def _pick_color(rng, cfg, bg_mean=None):
    """Цвет объекта: HSV-диапазоны + grayscale + hue-сдвиг + jitter."""
    if bg_mean is not None and rng.random() < cfg.blend_with_bg_prob:
        return np.clip(bg_mean + rng.normal(0, 0.12, 3), 0, 1).astype(np.float32)

    vmin = min(cfg.color_val_min, cfg.color_val_max)
    vmax = max(cfg.color_val_min, cfg.color_val_max)

    if rng.random() < cfg.grayscale_prob:
        v = float(rng.uniform(vmin, vmax))
        c = np.array([v, v, v], np.float32)
    else:
        smin = min(cfg.color_sat_min, cfg.color_sat_max)
        smax = max(cfg.color_sat_min, cfg.color_sat_max)
        h = (float(rng.uniform(0.0, 1.0)) + cfg.color_hue_shift) % 1.0
        s = float(rng.uniform(smin, smax))
        v = float(rng.uniform(vmin, vmax))
        hsv = np.uint8([[[h * 179, s * 255, v * 255]]])
        c = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32) / 255.0

    if cfg.color_jitter > 0:
        c = np.clip(c + rng.normal(0, cfg.color_jitter, 3), 0, 1).astype(np.float32)
    return c


def _pick_object_kind(rng, cfg):
    weights = np.array([cfg.w_blob_compound, cfg.w_limb, cfg.w_rounded_poly,
                        cfg.w_star_branch, cfg.w_composite], np.float32)
    if weights.sum() <= 0:
        weights[:] = 1.0
    weights /= weights.sum()
    return int(rng.choice(5, p=weights))


def _gen_object_params(kind, size, aspect, rng):
    if kind == 0:
        n = int(rng.integers(3, 7))
        ells = []
        for _ in range(n):
            ox = float(rng.uniform(-0.35, 0.35))
            oy = float(rng.uniform(-0.35, 0.35))
            a = float(rng.uniform(0.35, 0.75))
            b = float(rng.uniform(0.35, 0.75))
            ang = float(rng.uniform(0, np.pi))
            ells.append((ox, oy, a, b, ang))
        return {"ellipses": ells}

    if kind == 1:
        span = 1.1
        p0 = rng.uniform(-span, span, 2)
        p3 = rng.uniform(-span, span, 2)
        p1 = p0 + rng.uniform(-0.5, 0.5, 2)
        p2 = p3 + rng.uniform(-0.5, 0.5, 2)
        thick = float(rng.uniform(0.22, 0.42))
        return {"points": np.stack([p0, p1, p2, p3]).tolist(),
                "thickness": thick}

    if kind == 2:
        n = int(rng.integers(5, 10))
        angles = np.sort(rng.uniform(0, 2 * np.pi, n))
        radii = rng.uniform(0.65, 1.35, n)
        return {"angles": angles.tolist(), "radii": radii.tolist(),
                "round_frac": float(rng.uniform(0.25, 0.45))}

    if kind == 3:
        n = int(rng.integers(3, 7))
        base = rng.uniform(0, 2 * np.pi)
        branches = []
        for i in range(n):
            ang = base + 2 * np.pi * i / n + rng.uniform(-0.3, 0.3)
            length = float(rng.uniform(0.9, 1.7))
            thick = float(rng.uniform(0.16, 0.34))
            branches.append((float(ang), length, thick))
        return {"core": float(rng.uniform(0.35, 0.6)), "branches": branches}

    n = int(rng.integers(2, 5))
    subs = []
    for i in range(n):
        kp = int(rng.integers(0, 3))
        if i == 0:
            ox, oy = 0.0, 0.0
        else:
            ox = float(rng.uniform(-0.6, 0.6))
            oy = float(rng.uniform(-0.6, 0.6))
        if kp == 0:
            sz = float(rng.uniform(0.55, 1.0)) if i == 0 else float(rng.uniform(0.3, 0.65))
            subs.append((0, ox, oy, sz, (1.0, 1.0, 0.0)))
        elif kp == 1:
            sz = float(rng.uniform(0.45, 0.85))
            asp = float(rng.uniform(0.5, 2.0))
            ang = float(rng.uniform(0, np.pi))
            subs.append((1, ox, oy, sz, (asp, 1.0, ang)))
        else:
            sz = float(rng.uniform(0.4, 0.75))
            asp = float(rng.uniform(0.5, 2.0))
            subs.append((2, ox, oy, sz, (asp, 1.0, 0.0)))
    return {"subs": subs}


def _object_side(kind, size, aspect, params):
    if kind == 0:
        return int(2.6 * size + 10)
    if kind == 1:
        return int(4.8 * size + 16)
    if kind == 2:
        return int(2.9 * size + 10)
    if kind == 3:
        max_len = max((b[1] for b in params.get("branches", [])), default=1.6)
        return int(2 * (max_len * size + size * 0.7) + 16)
    return int(3.6 * size + 12)
def _render_shape_local(kind, size, params, aspect, side):
    c = side / 2.0

    if kind == 0:
        m = np.zeros((side, side), np.uint8)
        for (ox, oy, a, b, ang) in params["ellipses"]:
            cv2.ellipse(m,
                        (int(round(c + ox * size)), int(round(c + oy * size))),
                        (max(1, int(round(a * size))), max(1, int(round(b * size)))),
                        float(np.degrees(ang)), 0, 360, 1, -1)
        return m.astype(np.float32)

    if kind == 1:
        pts = np.asarray(params["points"], np.float32) * size
        th = params["thickness"] * size
        m = np.zeros((side, side), np.uint8)
        for t in np.linspace(0, 1, 28):
            mt = 1 - t
            p = (mt ** 3 * pts[0] + 3 * mt ** 2 * t * pts[1]
                 + 3 * mt * t ** 2 * pts[2] + t ** 3 * pts[3])
            r = th * (0.65 + 0.35 * np.sin(np.pi * t))
            r = max(1, int(round(r)))
            cv2.circle(m, (int(round(c + p[0])), int(round(c + p[1]))), r, 1, -1)
        return m.astype(np.float32)

    if kind == 2:
        angles = np.asarray(params["angles"], np.float32)
        radii = np.asarray(params["radii"], np.float32) * size
        pts = np.stack([c + radii * np.cos(angles),
                        c + radii * np.sin(angles)], axis=1).astype(np.int32)
        m = np.zeros((side, side), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        blur = max(3, int(size * params["round_frac"])) | 1
        m_f = cv2.GaussianBlur(m.astype(np.float32),
                               (blur * 2 + 1, blur * 2 + 1), 0)
        return (m_f > 0.5).astype(np.float32)

    if kind == 3:
        m = np.zeros((side, side), np.uint8)
        core = int(round(params["core"] * size))
        cv2.circle(m, (int(round(c)), int(round(c))), max(1, core), 1, -1)
        for ang, length, thick in params["branches"]:
            r0 = size * 0.35
            x0 = int(round(c + np.cos(ang) * r0))
            y0 = int(round(c + np.sin(ang) * r0))
            x1 = int(round(c + np.cos(ang) * length * size))
            y1 = int(round(c + np.sin(ang) * length * size))
            t = max(1, int(round(thick * size)))
            cv2.line(m, (x0, y0), (x1, y1), 1, t)
            cv2.circle(m, (x1, y1), max(1, t // 2), 1, -1)
        return m.astype(np.float32)

    m = np.zeros((side, side), np.uint8)
    for (kp, ox, oy, sz, ang_params) in params["subs"]:
        cx = int(round(c + ox * size))
        cy = int(round(c + oy * size))
        if kp == 0:
            cv2.circle(m, (cx, cy), max(1, int(round(sz * size))), 1, -1)
        elif kp == 1:
            asp, _u, ang = ang_params
            cv2.ellipse(m, (cx, cy),
                        (max(1, int(round(sz * size * asp))),
                         max(1, int(round(sz * size)))),
                        float(np.degrees(ang)), 0, 360, 1, -1)
        else:
            asp, _u, _a = ang_params
            hw = int(round(sz * size * asp))
            hh = int(round(sz * size))
            cv2.rectangle(m, (cx - hw, cy - hh), (cx + hw, cy + hh), 1, -1)
    return m.astype(np.float32)
def _object_texture(color, rng, side):
    kind = int(rng.integers(0, 4))
    c = np.asarray(color, np.float32)
    if kind == 0:
        return np.broadcast_to(c, (side, side, 3)).copy()
    if kind == 1:
        return np.clip(c[None, None, :] + rng.normal(0, 0.15, (side, side, 3)), 0, 1)
    if kind == 2:
        t = np.linspace(0, 1, side)[None, :, None]
        c2 = np.clip(1 - c + rng.normal(0, 0.1, 3), 0, 1)
        return np.clip(c[None, None, :] * (1 - t) + c2[None, None, :] * t, 0, 1)
    period = int(rng.integers(3, 8))
    stripes_1d = ((np.arange(side) // period) % 2).astype(np.float32)
    stripes = np.broadcast_to(stripes_1d[None, :], (side, side))
    c2 = np.clip(c * rng.uniform(0.4, 1.4), 0, 1)
    return (c[None, None, :] * (1 - stripes[..., None])
            + c2[None, None, :] * stripes[..., None]).astype(np.float32)


def _paste_patch(frame, patch, mask, px, py):
    H, W = frame.shape[:2]
    ph, pw = mask.shape[:2]
    if patch.shape[:2] != (ph, pw):
        if patch.ndim == 2:
            patch = np.broadcast_to(patch[..., None], (ph, pw, 3))
        else:
            patch = np.broadcast_to(patch, (ph, pw, patch.shape[-1]))
    fx0, fy0 = max(0, px), max(0, py)
    fx1, fy1 = min(W, px + pw), min(H, py + ph)
    if fx0 >= fx1 or fy0 >= fy1:
        return frame
    mx0, my0 = fx0 - px, fy0 - py
    mx1, my1 = mx0 + (fx1 - fx0), my0 + (fy1 - fy0)
    m = mask[my0:my1, mx0:mx1, None]
    p = patch[my0:my1, mx0:mx1]
    region = frame[fy0:fy1, fx0:fx1]
    frame[fy0:fy1, fx0:fx1] = region * (1 - m) + p * m
    return frame


def _local_mask_to_full(local_mask, px, py, H, W):
    full = np.zeros((H, W), np.float32)
    ph, pw = local_mask.shape
    fx0, fy0 = max(0, px), max(0, py)
    fx1, fy1 = min(W, px + pw), min(H, py + ph)
    if fx0 >= fx1 or fy0 >= fy1:
        return full
    mx0, my0 = fx0 - px, fy0 - py
    mx1, my1 = mx0 + (fx1 - fx0), my0 + (fy1 - fy0)
    full[fy0:fy1, fx0:fx1] = local_mask[my0:my1, mx0:mx1]
    return full


def _pick_object(rng, cfg, bg_mean=None):
    kind = _pick_object_kind(rng, cfg)
    size = int(rng.integers(cfg.obj_size_min, cfg.obj_size_max + 1))
    aspect = float(rng.uniform(0.5, 2.0))
    params = _gen_object_params(kind, size, aspect, rng)
    side = _object_side(kind, size, aspect, params)
    return {
        "shape": kind,
        "size": size,
        "color": _pick_color(rng, cfg, bg_mean),
        "aspect": aspect,
        "tex_seed": int(rng.integers(0, 10 ** 9)),
        "params": params,
        "side": side,
    }
def _make_procedural_bg(rng, cfg):
    H, W = H_IMG, W_IMG
    bg = np.zeros((H, W, 3), np.float32)
    if rng.random() < cfg.bg_gradient:
        c1 = rng.uniform(0, 1, 3); c2 = rng.uniform(0, 1, 3)
        t = np.linspace(0, 1, H)[:, None, None] if rng.random() < 0.5 else \
            np.linspace(0, 1, W)[None, :, None]
        bg = np.broadcast_to(c1 * (1 - t) + c2 * t, (H, W, 3)).copy()
    else:
        bg[:] = rng.uniform(0.15, 0.85, 3)

    if rng.random() < cfg.bg_sky:
        horizon = int(H * rng.uniform(0.3, 0.7))
        sky_c = rng.uniform(0.4, 1.0, 3)
        sky = np.clip(sky_c[None, None, :] + np.linspace(0, 0.3, H)[:, None, None], 0, 1)
        ground_c = rng.uniform(0.0, 0.5, 3)
        ground = np.broadcast_to(ground_c, (H - horizon, W, 3)).copy()
        bg[:horizon] = sky[:horizon]
        bg[horizon:] = ground

    if cfg.bg_texture > 0:
        for _ in range(max(1, int(cfg.bg_texture * 4))):
            tex = _fbm(H, W, rng, octaves=3)
            tint = (rng.uniform(0, 1, 3) - 0.5) * 2 * cfg.bg_texture * 0.4
            bg = bg + tex[..., None] * tint

    if cfg.bg_texture > 0.2:
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
            r = rng.uniform(5, 15)
            spot = (((_XX - cx) ** 2 + (_YY - cy) ** 2) <= r ** 2).astype(np.float32)
            spot = spot * rng.uniform(0.1, 0.3)
            tint = (rng.uniform(0, 1, 3) - 0.5)
            bg = bg + spot[..., None] * tint

    if cfg.bg_noise > 0:
        bg = bg + rng.normal(0, cfg.bg_noise * 0.08, bg.shape)
    return np.clip(bg, 0, 1).astype(np.float32)


def _postprocess_background(bg, rng, cfg):
    """Случайные цветокоррекции: яркость, контраст, насыщенность, оттенок, тинт."""
    j = float(cfg.bg_color_jitter)
    b = float(cfg.bg_brightness)
    hs = float(cfg.bg_hue_shift)
    tp = float(cfg.bg_tint_prob)
    if j <= 1e-4 and abs(b) <= 1e-4 and abs(hs) <= 1e-4 and tp <= 1e-4:
        return bg

    bg = np.clip(bg, 0, 1).astype(np.float32)

    # 1. Яркость и контраст (RGB линейно)
    bright = b + rng.uniform(-j, j) * 0.6
    if abs(bright) > 1e-4:
        bg = bg * (1.0 + bright)
    contrast = 1.0 + rng.uniform(-j, j) * 0.8
    if abs(contrast - 1.0) > 1e-4:
        bg = 0.5 + (bg - 0.5) * contrast
    bg = np.clip(bg, 0, 1)

    # 2. HSV: насыщенность и оттенок
    if j > 0.01 or abs(hs) > 1e-4:
        hsv = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_RGB2HSV)
        s_mult = max(0.0, 1.0 + rng.uniform(-j, j) * 0.8)
        hsv[..., 1] = np.clip(hsv[..., 1] * s_mult, 0, 1)
        h_shift = hs + rng.uniform(-j, j) * 0.25
        if abs(h_shift) > 1e-4:
            hsv[..., 0] = (hsv[..., 0] + h_shift * 360.0) % 360.0
        bg = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # 3. RGB-канальный тинт (цветовой каст)
    if rng.random() < tp:
        tint = rng.uniform(0.75, 1.25, 3).astype(np.float32)
        bg = bg * tint[None, None, :]

    return np.clip(bg, 0, 1).astype(np.float32)
def _make_background(rng, cfg):
    H, W = H_IMG, W_IMG
    pool = get_pool()
    use_real = pool is not None and len(pool.images) > 0

    if use_real:
        bg = pool.random_crop(rng, H)
        if cfg.bg_gradient > 0 and rng.random() < cfg.bg_gradient:
            c1 = rng.uniform(0, 1, 3); c2 = rng.uniform(0, 1, 3)
            t = np.linspace(0, 1, H)[:, None, None] if rng.random() < 0.5 else \
                np.linspace(0, 1, W)[None, :, None]
            g = np.broadcast_to(c1 * (1 - t) + c2 * t, (H, W, 3)).copy()
            alpha = float(rng.uniform(0.15, 0.4)) * cfg.bg_gradient
            bg = bg * (1 - alpha) + g * alpha
        if cfg.bg_sky > 0 and rng.random() < cfg.bg_sky:
            horizon = int(H * rng.uniform(0.3, 0.7))
            sky_c = rng.uniform(0.4, 1.0, 3)
            sky = np.broadcast_to(sky_c[None, None, :], (horizon, W, 3)).copy()
            alpha = float(rng.uniform(0.2, 0.5)) * cfg.bg_sky
            bg[:horizon] = bg[:horizon] * (1 - alpha) + sky * alpha
        if cfg.bg_texture > 0:
            tex = _fbm(H, W, rng, octaves=3)
            tint = (rng.uniform(0, 1, 3) - 0.5) * 2 * cfg.bg_texture * 0.3
            bg = bg + (tex[..., None] - 0.5) * tint
    else:
        bg = _make_procedural_bg(rng, cfg)

    bg = _postprocess_background(bg, rng, cfg)

    if cfg.noise_std > 0:
        bg = bg + rng.normal(0, cfg.noise_std, bg.shape)
    return np.clip(bg, 0, 1).astype(np.float32)


def _step_inertial(pos, vel, mass, size, rng, cfg):
    if rng.random() < cfg.mass_change_prob:
        mass = float(rng.uniform(cfg.mass_min, cfg.mass_max))
    if rng.random() < cfg.brake_prob:
        vel = vel * 0.1
    force = rng.normal(0, cfg.force_std, 2).astype(np.float32)
    accel = force / max(mass, 1e-3)
    vel = vel * (1.0 - cfg.damping) + accel
    pos = pos + vel

    for i in range(2):
        lo = size + 2
        hi = (W_IMG if i == 0 else H_IMG) - size - 2
        if pos[i] < lo:
            pos[i] = lo; vel[i] = abs(vel[i]) * 0.85
        elif pos[i] > hi:
            pos[i] = hi; vel[i] = -abs(vel[i]) * 0.85

    vmax = max(cfg.speed_max * 2.0, 2.0)
    sp = float(np.linalg.norm(vel))
    if sp > vmax:
        vel = vel * (vmax / sp)
    return pos, vel, mass
def generate_scene(seed=None, cfg=None, T=T_FRAMES):
    if cfg is None:
        cfg = GenConfig()
    rng = np.random.default_rng(seed)

    bg = _make_background(rng, cfg)
    bg_mean = bg.mean(axis=(0, 1))

    # статические объекты без маски -> впекаем в фон
    for _ in range(cfg.static_objects):
        sd = _pick_object(rng, cfg, bg_mean)
        sx = float(rng.uniform(sd["size"] + 5, W_IMG - sd["size"] - 5))
        sy = float(rng.uniform(sd["size"] + 5, H_IMG - sd["size"] - 5))
        slm = _render_shape_local(sd["shape"], sd["size"], sd["params"],
                                  sd["aspect"], sd["side"])
        spx = int(round(sx - sd["side"] / 2.0))
        spy = int(round(sy - sd["side"] / 2.0))
        srng = np.random.default_rng(sd["tex_seed"])
        stex = _object_texture(sd["color"], srng, sd["side"])
        bg = _paste_patch(bg, stex, slm, spx, spy)

    # движущиеся объекты -> все в маске (union)
    is_empty = rng.random() < cfg.empty_scene_prob
    n_moving = 0 if is_empty else max(1, int(cfg.moving_objects))
    movers = []
    for _ in range(n_moving):
        d = _pick_object(rng, cfg, bg_mean)
        sp = rng.uniform(cfg.speed_min, cfg.speed_max)
        a = rng.uniform(0, 2 * np.pi)
        d["pos"] = rng.uniform(
            [d["size"] + 5, d["size"] + 5],
            [W_IMG - d["size"] - 5, H_IMG - d["size"] - 5]
        ).astype(np.float32)
        d["vel"] = np.array([sp * np.cos(a), sp * np.sin(a)], np.float32)
        d["mass"] = float(rng.uniform(cfg.mass_min, cfg.mass_max))
        drng = np.random.default_rng(d["tex_seed"])
        d["tex"] = _object_texture(d["color"], drng, d["side"])
        movers.append(d)

    frames, masks = [], []
    for t in range(T):
        frame = bg.copy()
        full_mask = np.zeros((H_IMG, W_IMG), np.float32)

        for d in movers:
            d["pos"], d["vel"], d["mass"] = _step_inertial(
                d["pos"], d["vel"], d["mass"], d["size"], rng, cfg
            )
            lm = _render_shape_local(d["shape"], d["size"], d["params"],
                                     d["aspect"], d["side"])
            px = int(round(d["pos"][0] - d["side"] / 2.0))
            py = int(round(d["pos"][1] - d["side"] / 2.0))
            frame = _paste_patch(frame, d["tex"], lm, px, py)
            fm = _local_mask_to_full(lm, px, py, H_IMG, W_IMG)
            full_mask = np.maximum(full_mask, fm)

        if cfg.temporal_noise_std > 0:
            frame = frame + rng.normal(0, cfg.temporal_noise_std, frame.shape)
        frame = np.clip(frame, 0, 1)

        frames.append(frame.transpose(2, 0, 1).astype(np.float32))
        masks.append(full_mask)

    return np.stack(frames), np.stack(masks)


def generate_batch(batch_size, cfg=None, T=T_FRAMES):
    fs, ms = [], []
    for _ in range(batch_size):
        f, m = generate_scene(cfg=cfg, T=T)
        fs.append(f)
        ms.append(m[-1])
    return (torch.from_numpy(np.stack(fs)),
            torch.from_numpy(np.stack(ms)).unsqueeze(1))