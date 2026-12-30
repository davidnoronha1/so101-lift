"""Render the figures on the web demo page from the simulator itself.

Every image is a MuJoCo render of the benchmark plant; the wrist-camera figure
overlays what the repository's ArUco pipeline actually detects in that frame.

    MUJOCO_GL=egl python scripts/web/render_figures.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from so101_lift import aruco_pose as AP
from so101_lift.sim.lift_env import SO101LiftEnv
from so101_lift.training.policy import load_policy

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_demo import CKPT, benchmark_cfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NOSITE = mujoco.MjvOption()
NOSITE.sitegroup[:] = 0
OUT = ROOT / "web" / "img"
BG = np.array([0.94, 0.945, 0.95])


def studio(model: mujoco.MjModel):
    """Light, neutral look for figures; physics untouched."""
    for t in range(model.ntex):
        if model.tex_type[t] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            a, n = model.tex_adr[t], model.tex_width[t] * model.tex_height[t] * model.tex_nchannel[t]
            model.tex_data[a:a + n] = (BG * 255).astype(np.uint8).repeat(1)[np.arange(n) % 3]
    model.vis.headlight.ambient[:] = 0.25
    model.vis.headlight.diffuse[:] = 0.35
    model.light_diffuse[0] = 0.55
    model.light_diffuse[1] = 0.2
    model.vis.quality.shadowsize = 8192
    model.vis.quality.offsamples = 8
    for name, rgba in (("white", (0.95, 0.94, 0.91, 1)), ("black", (0.17, 0.17, 0.19, 1)),
                       ("table", (0.86, 0.85, 0.82, 1))):
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
        model.mat_rgba[mid] = rgba
        model.mat_reflectance[mid] = 0.0


def cam(lookat, distance, azimuth, elevation):
    c = mujoco.MjvCamera()
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


def save(img: np.ndarray | Image.Image, name: str, quality=86):
    im = img if isinstance(img, Image.Image) else Image.fromarray(img)
    im.save(OUT / name, quality=quality, method=6)
    print("wrote", name, im.size)


def font(size, bold=False):
    for f in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",):
        for d in ("/usr/share/fonts/TTF", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu"):
            p = Path(d) / f
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


def rollout(env, model, normalize, pos, yaw):
    """Benchmark-style episode; returns qpos per control step and lift height."""
    env.reset(seed=1003)
    s = env.cube_qadr
    cfg = env.cfg
    env.data.qpos[s:s + 7] = [pos[0], pos[1], cfg.cube_half + 1e-4 - cfg.base_riser_m,
                              np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(env.model, env.data)
    env._cube_est, env._cube_yaw_est = env._cube_pos(), env._cube_yaw_true()
    obs, frames = env._obs(), [env.data.qpos.copy()]
    grasp, height = [False], [0.0]
    while True:
        a, _ = model.predict(normalize(obs), deterministic=True)
        obs, _, term, trunc, info = env.step(a)
        frames.append(env.data.qpos.copy())
        grasp.append(info["grasped"] > 0.5)
        height.append(info["height"])
        if term or trunc:
            break
    # keep holding the final pose a moment longer so the last frame reads as "held"
    return frames, grasp, height, info


def filmstrip(env, r, frames, grasp, height):
    """Four phases of one lift, labelled."""
    n = len(frames)
    first_grasp = next(i for i, g in enumerate(grasp) if g)
    picks = [("Reach", int(first_grasp * 0.45)), ("Close", first_grasp),
             ("Lift", first_grasp + (n - 1 - first_grasp) // 2), ("Hold", n - 1)]
    c = cam([0.0, -0.13, 0.09], 0.68, 125, -16)
    tiles = []
    for label, i in picks:
        env.data.qpos[:] = frames[i]
        mujoco.mj_forward(env.model, env.data)
        r.update_scene(env.data, camera=c, scene_option=NOSITE)
        im = Image.fromarray(r.render())
        im = im.crop((230, 40, 230 + 860, 40 + 860))
        if label == "Hold":
            save(im.resize((1000, 1000), Image.LANCZOS), "hold.webp")
        d = ImageDraw.Draw(im)
        t = f"{i / 20:.1f} s · +{max(0, height[i]) * 1000:.0f} mm"
        w = max(d.textlength(label, font=font(60, True)), d.textlength(t, font=font(36)))
        d.rounded_rectangle((18, 18, 18 + w + 36, 18 + 140), 16, fill=(255, 255, 255))
        d.text((36, 26), label, fill=(29, 31, 35), font=font(60, True))
        d.text((37, 104), t, fill=(70, 75, 84), font=font(36))
        tiles.append(im.resize((560, 560), Image.LANCZOS))
    strip = Image.new("RGB", (560 * 4 + 12 * 3, 560), (247, 247, 245))
    for k, t in enumerate(tiles):
        strip.paste(t, (k * 572, 0))
    save(strip, "filmstrip.webp")
    return picks


def wristcam(env):
    """What the wrist camera sees at home, with the live detector's output drawn on."""
    env.reset(seed=1000)
    cfg = env.cfg
    s = env.cube_qadr
    yaw = np.radians(20)
    env.data.qpos[s:s + 7] = [0.0, -0.225, cfg.cube_half + 1e-4 - cfg.base_riser_m,
                              np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(env.model, env.data)
    W, H = 640, 480
    rr = mujoco.Renderer(env.model, H, W)
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    rr.update_scene(env.data, camera="wrist", scene_option=NOSITE)
    rgb = rr.render().copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    K = AP.intrinsics_from_fovy(env.model.cam_fovy[cid], W, H)
    T = AP.mujoco_camera_to_cv(env.data.cam_xpos[cid], env.data.cam_xmat[cid])
    det = AP.make_detector(refine=True)
    est = AP.estimate_cube_pose(gray, K, np.zeros(5), T, detector=det)
    corners, ids, _ = det.detectMarkers(gray)
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    tags = []
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            pts = c.reshape(-1, 2).astype(int)
            cv2.polylines(out, [pts], True, (222, 111, 47), 3, cv2.LINE_AA)
            tags.append((f"id {i}", pts.mean(0)))
    truth = env._cube_pos()
    if est is not None:
        # draw the estimated cube centre and axes, projected back into the image
        T_inv = np.linalg.inv(T)
        def proj(p):
            pc = T_inv[:3, :3] @ p + T_inv[:3, 3]
            uv = K @ pc
            return (uv[:2] / uv[2]).astype(int)
        o = proj(est.position)
        for axis, col in ((0, (60, 60, 220)), (1, (80, 170, 60))):
            tip = proj(est.position + 0.03 * est.rotation[:, axis])
            cv2.arrowedLine(out, tuple(o), tuple(tip), col, 3, cv2.LINE_AA, tipLength=0.2)
        cv2.circle(out, tuple(o), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, tuple(o), 6, (29, 31, 35), 2, cv2.LINE_AA)
        err_mm = np.linalg.norm(est.position - truth) * 1000
        yaw_err = np.degrees(abs(est.yaw - env._cube_yaw_true()))
        label = f"{est.n_markers} faces · position error {err_mm:.1f} mm · yaw error {yaw_err:.1f} deg"
    else:
        label = "no detection"
    img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).resize((960, 720), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    for text, (cx, cy) in tags:
        cx, cy = cx * 1.5, cy * 1.5 - 52
        w = d.textlength(text, font=font(22, True))
        d.rounded_rectangle((cx - w / 2 - 8, cy - 15, cx + w / 2 + 8, cy + 15), 7, fill=(47, 111, 222))
        d.text((cx - w / 2, cy - 13), text, fill=(255, 255, 255), font=font(22, True))
    d.rounded_rectangle((16, 666, 16 + 12 + d.textlength(label, font=font(24)) + 12, 706), 8, fill=(29, 31, 35))
    d.text((28, 671), label, fill=(255, 255, 255), font=font(24))
    save(img, "wristcam.webp")
    rr.close()
    return label


def self_collision(env, r):
    """A pose where the moving jaw folds into the upper arm, contacts highlighted."""
    m, d = env.model, env.data
    bid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("Moving_Jaw", "Upper_Arm", "Fixed_Jaw")}
    rng = np.random.default_rng(3)
    lim = m.jnt_range[env.qadr.tolist() if False else [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")]]
    from so101_lift import so101_calib as C
    safe = C.safe_joint_limits()
    best = None
    for _ in range(20000):
        q = rng.uniform(safe[:, 0], safe[:, 1])
        q[0] = -0.175
        d.qpos[env.qadr] = q
        mujoco.mj_forward(m, d)
        hit = []
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            pair = {b1, b2}
            if bid["Upper_Arm"] in pair and (bid["Moving_Jaw"] in pair or bid["Fixed_Jaw"] in pair) and c.dist < 0:
                hit.append(c)
        if hit:
            pen = -min(c.dist for c in hit)
            # mild interpenetration reads as "touching"; prefer poses near the elbow-folded jam
            if 0.002 < pen < 0.008 and q[2] > 1.2:
                best = q.copy()
                break
    del lim
    if best is None:
        print("no self-collision pose found"); return
    d.qpos[env.qadr] = best
    d.qpos[env.cube_qadr:env.cube_qadr + 3] = [0.0, -0.4, -1.0]   # cube out of shot
    mujoco.mj_forward(m, d)
    hl = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if bid["Upper_Arm"] in (b1, b2) and b1 != b2 and c.dist < 0:
            for b in (b1, b2):
                hl.add(b)
    saved = m.geom_rgba.copy()
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in hl and m.geom_group[g] == 2 and m.geom_matid[g] == 0:
            m.geom_matid[g] = -1
            m.geom_rgba[g] = (0.85, 0.3, 0.22, 1)
    pos = np.mean([d.contact[i].pos for i in range(d.ncon)
                   if bid["Upper_Arm"] in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2])], axis=0)
    r.update_scene(d, camera=cam(pos + np.array([0, 0, 0.045]), 0.6, 0, -14), scene_option=NOSITE)
    im = Image.fromarray(r.render()).crop((140, 80, 140 + 1000, 80 + 625))
    m.geom_rgba[:] = saved
    save(im.resize((800, 500), Image.LANCZOS), "self-collision.webp")


def riser(env, r):
    """Close side view of the base on its 15 mm plate above the table."""
    m, d = env.model, env.data
    env.reset(seed=1000)
    d.qpos[env.cube_qadr:env.cube_qadr + 3] = [0.0, -0.2, -1.0]
    mujoco.mj_forward(m, d)
    r.update_scene(d, camera=cam([0.0, -0.02, -0.005], 0.22, 0, -4), scene_option=NOSITE)
    im = Image.fromarray(r.render()).crop((140, 150, 140 + 1000, 150 + 625))
    draw = ImageDraw.Draw(im)
    # project table (z=-0.015) and base (z=0) heights onto the image rows
    def row(z):
        cam_ = r.scene.camera[0]
        # vertical row of a world point at x=0,y=0 in this almost-level view
        f = 0.5 * 960 / np.tan(np.radians(m.vis.global_.fovy) / 2)
        pos = np.array(cam_.pos); fwd = np.array(cam_.forward); up = np.array(cam_.up)
        p = np.array([0.0, 0.0, z]) - pos
        return int(480 - f * (p @ up) / (p @ fwd)) - 150
    y0, y1 = row(0.0), row(-0.015)
    x = 590
    for yy in (y0, y1):
        draw.line((x - 50, yy, x + 50, yy), fill=(47, 111, 222), width=6)
    draw.line((x, y0, x, y1), fill=(47, 111, 222), width=6)
    draw.text((x + 64, (y0 + y1) / 2 - 40), "15 mm", fill=(47, 111, 222), font=font(72, True))
    save(im.resize((800, 500), Image.LANCZOS), "riser.webp")


def social_card(hold_path: Path, rate: str):
    W, H = 1200, 630
    card = Image.new("RGB", (W, H), (247, 247, 245))
    hold = Image.open(hold_path).resize((630, 630), Image.LANCZOS).crop((70, 0, 630, 630))
    card.paste(hold, (W - 560, 0))
    d = ImageDraw.Draw(card)
    d.text((64, 150), "so101-lift", fill=(29, 31, 35), font=font(76, True))
    lines = ["A learned pick-and-lift for a", "low-cost six-servo arm,", "running live in your browser."]
    for k, l in enumerate(lines):
        d.text((64, 265 + 46 * k), l, fill=(93, 99, 108), font=font(32))
    d.text((64, 448), rate, fill=(46, 139, 87), font=font(56, True))
    d.text((64, 520), "held-lift success in simulation", fill=(93, 99, 108), font=font(26))
    card.save(OUT / "social.png", optimize=True)
    print("wrote social.png", card.size)


def main():
    logging.basicConfig(level=logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = benchmark_cfg()
    model, normalize = load_policy(str(CKPT), "auto", logging.getLogger(__name__))
    env = SO101LiftEnv(cfg)
    studio(env.model)
    r = mujoco.Renderer(env.model, 960, 1280)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True

    frames, grasp, height, info = rollout(env, model, normalize, (0.0, -0.225), np.radians(15))
    print("rollout:", "held lift" if info["is_success"] else "miss", f"{info['height'] * 1000:.0f} mm")
    filmstrip(env, r, frames, grasp, height)
    print("wristcam:", wristcam(env))
    self_collision(env, r)
    riser(env, r)
    social_card(OUT / "hold.webp", "85.3%")
    r.close()
    env.close()


if __name__ == "__main__":
    main()
