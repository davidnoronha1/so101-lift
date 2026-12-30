"""Export everything the browser demo in ``web/`` needs to run CB live.

The page runs MuJoCo compiled to WebAssembly and evaluates CB's actor network
in JavaScript, so it needs:

* ``scene.xml`` plus meshes and marker textures: the benchmark plant baked
  into one standalone model (fitted servo gains and friction, the deploy joint
  envelope, the table lowered by the base riser). The baked model is checked
  against the training environment before anything is written.
* ``policy.bin`` / ``policy.json``: actor weights and CB's paired observation
  normalization.
* ``config.json``: control constants (limits, home pose, backlash, delay band,
  spawn region) and the 150-trial benchmark result per cube position.
* ``reference.json``: a few benchmark rollouts recorded here, for checking the
  JavaScript port (``web/test_port.js``).

    MUJOCO_GL=egl python scripts/web/export_demo.py
"""
from __future__ import annotations

import json
import logging
import pickle
import shutil
from pathlib import Path

import mujoco
import numpy as np

from so101_lift.sim.lift_env import SCENE_PATH, SO101LiftEnv
from so101_lift.training.benchmark import DEFAULT_CHECKPOINT, YAW_SAMPLES
from so101_lift.training.policy import load_policy
from so101_lift.training import benchmark as bench

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "sim"
CKPT = ROOT / DEFAULT_CHECKPOINT


def benchmark_cfg():
    """The settings benchmark.py scores CB with, without running it."""
    captured = {}

    class Stop(Exception):
        pass

    def grab(cfg):
        captured["cfg"] = cfg
        raise Stop

    orig = bench.SO101LiftEnv
    bench.SO101LiftEnv = grab
    try:
        bench.load_policy = lambda *a, **k: (None, None)
        bench.benchmark(str(CKPT), 0.08)
    except Stop:
        pass
    finally:
        bench.SO101LiftEnv = orig
        bench.load_policy = load_policy
    return captured["cfg"]


def bake_scene(env: SO101LiftEnv, path: Path):
    """Write the runtime-edited plant back into an MjSpec, save it, and check it."""
    m = env.model
    spec = mujoco.MjSpec.from_file(SCENE_PATH)
    for j in spec.joints:
        if j.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j.name)
        dof = m.jnt_dofadr[jid]
        j.range = m.jnt_range[jid]
        j.frictionloss = m.dof_frictionloss[dof]
        j.damping[0] = m.dof_damping[dof]
    for a in spec.actuators:
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a.name)
        a.ctrlrange = m.actuator_ctrlrange[aid]
        a.gainprm[:3] = m.actuator_gainprm[aid, :3]
        a.biasprm[:3] = m.actuator_biasprm[aid, :3]
    spec.geom("table").pos = m.geom_pos[env.table_gid]
    # to_xml resolves assets relative to scenes/; flatten them into assets/ after.
    xml = spec.to_xml().replace("../assets/aruco/", "").replace("../assets/", "assets/")
    xml = xml.replace('meshdir="assets/"', 'meshdir="assets/" texturedir="assets/"')
    path.write_text(xml)
    baked = mujoco.MjModel.from_xml_path(str(path))

    for field in ("jnt_range", "actuator_ctrlrange", "actuator_gainprm", "actuator_biasprm",
                  "dof_frictionloss", "dof_damping", "body_mass", "geom_friction",
                  "geom_pos", "geom_size", "body_pos", "body_quat", "actuator_forcerange"):
        a, b = getattr(baked, field), getattr(m, field)
        assert a.shape == b.shape and np.allclose(a, b, atol=1e-9), field


def export_policy(model, vn_path: Path):
    """Actor MLP (tanh hidden layers, linear head) as little-endian float32."""
    net = model.policy
    layers = [l for l in net.mlp_extractor.policy_net if hasattr(l, "weight")] + [net.action_net]
    blobs, meta = [], []
    for layer in layers:
        w = layer.weight.detach().cpu().numpy().astype("<f4")   # (out, in)
        b = layer.bias.detach().cpu().numpy().astype("<f4")
        meta.append(dict(out=int(w.shape[0]), inp=int(w.shape[1])))
        blobs += [w.tobytes(), b.tobytes()]
    (OUT / "policy.bin").write_bytes(b"".join(blobs))
    with open(vn_path, "rb") as f:
        vn = pickle.load(f)
    return dict(layers=meta, activation="tanh",
                obs_mean=vn.obs_rms.mean.tolist(), obs_var=vn.obs_rms.var.tolist(),
                epsilon=float(vn.epsilon), clip_obs=float(vn.clip_obs))


def run_trial(env, model, normalize, pos, yaw, seed, cube_z, record=False):
    env.reset(seed=seed)
    s = env.cube_qadr
    env.data.qpos[s:s + 7] = [pos[0], pos[1], cube_z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(env.model, env.data)
    env._cube_est = env._cube_pos()
    env._cube_yaw_est = env._cube_yaw_true()
    rec = dict(q0=env.data.qpos[env.qadr].tolist(), delay=int(env._delay),
               cube=env.data.qpos[s:s + 7].tolist(), obs=[], actions=[], qpos=[], lift=[])
    obs = env._obs()
    while True:
        action, _ = model.predict(normalize(obs), deterministic=True)
        if record:
            rec["obs"].append(obs.tolist())
            rec["actions"].append(np.asarray(action, float).tolist())
        obs, _, term, trunc, info = env.step(action)
        if record:
            rec["qpos"].append(env.data.qpos.tolist())
            rec["lift"].append(float(env._cube_pos()[2] - env._obj_z0))
        if term or trunc:
            break
    rec.update(success=bool(info["is_success"] > 0.5),
               lift_mm=float((env._cube_pos()[2] - env._obj_z0) * 1000), steps=env._t)
    return rec


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "assets").mkdir(parents=True)

    cfg = benchmark_cfg()
    model, normalize = load_policy(str(CKPT), "auto", logging.getLogger(__name__))
    env = SO101LiftEnv(cfg)
    env.reset(seed=0)

    for f in (ROOT / "assets").glob("*.stl"):
        shutil.copy(f, OUT / "assets" / f.name)
    for f in (ROOT / "assets" / "aruco").glob("*.png"):
        shutil.copy(f, OUT / "assets" / f.name)
    bake_scene(env, OUT / "scene.xml")
    policy_meta = export_policy(model, CKPT.parent / "best_vecnormalize.pkl")
    (OUT / "policy.json").write_text(json.dumps(policy_meta))

    radii = np.linspace(cfg.spawn_radius[0] + 0.005, cfg.spawn_radius[1] - 0.005, 5)
    angles = np.linspace(*cfg.spawn_angle, 5)
    cube_z = cfg.cube_half + 1e-4 - cfg.base_riser_m
    grid, refs = [], []
    for ri, radius in enumerate(radii):
        for ai, angle in enumerate(angles):
            pos = (radius * np.cos(angle), radius * np.sin(angle))
            cell = []
            for k in range(YAW_SAMPLES):
                yaw = k * 2 * np.pi / YAW_SAMPLES - np.pi
                record = (ri, ai) in ((2, 2), (0, 0), (4, 4)) and k in (0, 3)
                r = run_trial(env, model, normalize, pos, yaw, 1000 + k, cube_z, record)
                cell.append(dict(yaw=float(yaw), success=r["success"], lift_mm=round(r["lift_mm"], 1)))
                if record:
                    refs.append(r)
            grid.append(dict(x=float(pos[0]), y=float(pos[1]), r=float(radius),
                             theta=float(angle), trials=cell))
    env.close()
    ok = sum(t["success"] for c in grid for t in c["trials"])
    print(f"benchmark: {ok}/{len(grid) * YAW_SAMPLES} held lifts")

    dr = cfg.dr
    config = dict(
        joints=list(__import__("so101_lift.so101_calib", fromlist=["MJCF"]).MJCF),
        jlim=env.jlim.tolist(), home=env._home.tolist(), home_noise=0.02,
        max_delta_rad=cfg.max_delta_rad, backlash_rad=list(dr.backlash_rad),
        action_delay_steps=list(dr.action_delay_steps), control_hz=cfg.control_hz,
        n_substeps=env.n_substeps, max_steps=env.max_steps,
        floor_pen_m=cfg.floor_pen_m, cube_half=cfg.cube_half, base_riser_m=cfg.base_riser_m,
        cube_z=cube_z, spawn_radius=list(cfg.spawn_radius), spawn_angle=list(cfg.spawn_angle),
        lift_height=cfg.lift_height, success_hold_steps=cfg.success_hold_steps,
        grasp_force_threshold=cfg.grasp_force_threshold,
        grasp_opposing_normal_threshold=cfg.grasp_opposing_normal_threshold,
        qd_scale=0.1, benchmark=dict(grid=grid, successes=ok, trials=len(grid) * YAW_SAMPLES),
    )
    assert not cfg.dr.enabled and cfg.zero_load and cfg.floor_clamp and cfg.obs_source != "aruco"
    (OUT / "config.json").write_text(json.dumps(config, indent=1))
    (OUT / "reference.json").write_text(json.dumps(refs))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
