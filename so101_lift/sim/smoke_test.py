#!/usr/bin/env python3
"""Pre-flight checks for SO101Lift. Run before every training campaign.

The load-bearing one is `scripted_grasp`: a hand-written controller with
ground-truth state must be able to do the task. If it cannot, the problem is in
the MJCF, the joint limits or the spawn region, and no amount of RL will fix it.
Training against a task that is not solvable open-loop wastes hours and produces
a flat grasp_rate that looks like a hyperparameter problem.

`reward_ordering` is the regression test for the reward rewrite: completing the
lift must out-score hovering just below the success height. The original reward
failed this 5/5 (hover 155, lift 76) because reaching, grasping and lifting were
raw state values rather than potential deltas.

    MUJOCO_GL=egl python -m so101_lift.sim.smoke_test
"""
from __future__ import annotations

import argparse
import sys
import time

import mujoco
import numpy as np

from so101_lift import so101_calib as C
from so101_lift.sim.config import DRConfig, TaskConfig
from so101_lift.sim.lift_env import SO101LiftEnv

GRASP_GATE = 0.85
PASS, FAIL = "PASS", "FAIL"
_results: list[tuple[str, bool, str]] = []


def record(name, ok, detail=""):
    _results.append((name, ok, detail))
    print(f"  [{PASS if ok else FAIL}] {name}" + (f" -- {detail}" if detail else ""))


# --------------------------------------------------------------------- helpers
def _grasp_jac(env):
    Ja = np.zeros((3, env.model.nv))
    Jb = np.zeros((3, env.model.nv))
    mujoco.mj_jacGeom(env.model, env.data, Ja, None, env.fixed_pads[2])
    mujoco.mj_jacGeom(env.model, env.data, Jb, None, env.moving_pads[2])
    return 0.5 * (Ja + Jb)[:, env.dadr]


def _jaw_axis_angle(env) -> float:
    """Heading of the jaw opening axis in the XY plane, wrapped to +/- pi/4."""
    v = (env.data.geom_xpos[env.moving_pads[2]] - env.data.geom_xpos[env.fixed_pads[2]])
    a = float(np.arctan2(v[1], v[0]))
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def _ik_action(env, target, jaw, yaw=None, roll_gain=1.0, lam=0.15):
    """Damped-least-squares step toward `target`, optionally aligning jaw yaw.

    Position-only IK scored 75%; every failure was the jaw meeting a cube corner
    instead of a face. The extra term rotates wrist_roll so the jaw opening axis
    lines up with a cube face normal.
    """
    err = target - env._ee_pos()
    J = _grasp_jac(env)
    dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(3), err)
    q = env.data.qpos[env.qadr] + np.clip(dq, -0.08, 0.08)
    if yaw is not None:
        e = yaw - _jaw_axis_angle(env)
        e = (e + np.pi / 4) % (np.pi / 2) - np.pi / 4
        q[4] += roll_gain * e
    q = np.clip(q, env.jlim[:, 0], env.jlim[:, 1])
    q[5] = jaw
    return np.clip((q - env._target) / env.cfg.max_delta_rad, -1.0, 1.0)


def _rollout(env, seed, mode="lift", align=True):
    """Scripted approach -> descend -> close -> lift. Returns (return, success)."""
    env.reset(seed=seed)
    cube = env._cube_pos().copy()
    yaw = env._cube_yaw_true() if align else None
    hover_z = cube[2] + 0.079
    total, success = 0.0, 0.0
    for t in range(env.max_steps):
        if t < 30:
            a = _ik_action(env, cube + [0, 0, 0.07], 1.4, yaw)
        elif t < 55:
            a = _ik_action(env, cube + [0, 0, 0.005], 1.4, yaw)
        elif t < 78:
            a = np.zeros(6)
            a[5] = -1.0
        else:
            tgt = (cube + [0, 0, 0.15] if mode == "lift"
                   else np.array([cube[0], cube[1], hover_z]))
            a = _ik_action(env, tgt, 0.02, None)
            a[5] = -1.0
        _, r, term, trunc, info = env.step(a)
        total += r
        success = max(success, info["is_success"])
        if term or trunc:
            break
    return total, success


# ----------------------------------------------------------------------- checks
def check_calibration():
    print("\n== calibration ==")
    lim = C.safe_joint_limits()
    tl, th = C.rad_to_ticks(lim[:, 0]), C.rad_to_ticks(lim[:, 1])
    bad = []
    for i, n in enumerate(C.NAMES):
        lo, hi = sorted([tl[i], th[i]])
        if lo < C.TICK_LO[i] - 1 or hi > C.TICK_HI[i] + 1:
            bad.append(n)
    record("safe limits round-trip inside hardware tick range", not bad,
           f"violations: {bad}" if bad else f"{len(C.NAMES)} joints OK")
    t = np.random.uniform(C.TICK_LO, C.TICK_HI, (500, 6))
    ok = np.allclose(C.rad_to_ticks(C.ticks_to_rad(t)), t, atol=1e-6)
    record("tick<->rad round-trip", ok)


def check_model(env):
    print("\n== model ==")
    obs, _ = env.reset(seed=0)
    record("observation shape matches space",
           obs.shape == env.observation_space.shape,
           f"{obs.shape} vs {env.observation_space.shape}")
    ee = env._ee_pos()
    record("grasp point in front of base at home", ee[1] < -0.15,
           f"ee={np.round(ee, 3).tolist()}")
    seps = []
    for jaw in (-0.174, 0.0, 0.5, 1.75):
        env.data.ctrl[env.aid] = env._home
        env.data.ctrl[env.aid[5]] = jaw
        for _ in range(400):
            mujoco.mj_step(env.model, env.data)
        seps.append(np.linalg.norm(env.data.geom_xpos[env.fixed_pads[2]]
                                   - env.data.geom_xpos[env.moving_pads[2]]))
    record("jaw opens with increasing Jaw angle", all(np.diff(seps) > 0),
           " -> ".join(f"{s*1000:.0f}mm" for s in seps))
    record("closed jaw narrower than the 30mm cube", seps[0] < 0.030,
           f"{seps[0]*1000:.1f}mm at Jaw=-0.174")


def check_collision(env):
    print("\n== collision classification ==")
    env.reset(seed=0)
    env.data.qpos[env.qadr] = env._home
    mujoco.mj_forward(env.model, env.data)
    record("home is collision-free", not env._in_collision())

    # Recorded pose with a jaw touching the tabletop during a grasp.
    env.data.qpos[env.qadr] = [
        -0.0868367233, -1.1689980885, 1.5618278636,
        1.3240007938, -1.9124770747, 0.4854182141,
    ]
    start = env.cube_qadr
    env.data.qpos[start:start + 7] = [
        -0.0305254668, -0.2316777486, 0.0163223854,
        -0.1820249185, 0.2113487215, -0.6754196337, 0.6826470284,
    ]
    mujoco.mj_forward(env.model, env.data)
    record("table graze counts only with table checks enabled",
           env._in_collision() and not env._in_collision(include_table=False))

    # The upper-arm jam that motivated the training penalty.
    env.data.qpos[env.qadr] = [-0.175, -0.5, 2.6, 1.6, -1.57, 1.4]
    mujoco.mj_forward(env.model, env.data)
    record("folded-arm jam counts as self-collision",
           env._in_collision(include_table=False))


def check_spawn(env, n=120):
    print("\n== spawn region ==")
    reach, det = [], []
    for s in range(n):
        _, info = env.reset(seed=s)
        c = env._cube_pos()
        reach.append(np.linalg.norm(c[:2]))
        det.append(info["detect_ok"])
    record("spawn radii inside configured annulus",
           min(reach) >= env.cfg.spawn_radius[0] - 1e-3
           and max(reach) <= env.cfg.spawn_radius[1] + 1e-3,
           f"r {min(reach):.3f}..{max(reach):.3f}")
    if env.cfg.obs_source == "aruco":
        rate = float(np.mean(det))
        record("cube visible to the wrist camera at reset", rate >= 0.95,
               f"{rate*100:.1f}% over {n} resets")


def check_throughput(env, steps=1500):
    print("\n== throughput ==")
    env.reset(seed=0)
    t0 = time.time()
    for i in range(steps):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset(seed=i)
    fps = steps / (time.time() - t0)
    record("env steps fast enough to train", fps > 500, f"{fps:.0f} steps/s single env")


def scripted_grasp(env, n=40, align=True):
    print(f"\n== scripted grasp ({'yaw-aligned' if align else 'position-only'}) ==")
    succ = sum(_rollout(env, s, "lift", align)[1] for s in range(n))
    rate = succ / n
    record(f"scripted grasp >= {GRASP_GATE:.0%}", rate >= GRASP_GATE,
           f"{int(succ)}/{n} = {rate:.0%}")
    return rate


def reward_ordering(env, n=25):
    print("\n== reward ordering ==")
    lift = [_rollout(env, s, "lift") for s in range(n)]
    hover = [_rollout(env, s, "hover") for s in range(n)]
    rand = []
    for s in range(n):
        env.reset(seed=s)
        tot = 0.0
        for _ in range(env.max_steps):
            _, r, term, trunc, _ = env.step(env.action_space.sample())
            tot += r
            if term or trunc:
                break
        rand.append(tot)
    won = [l for (l, s), (h, _) in zip(lift, hover) if s and l > h]
    ns = sum(1 for _, s in lift if s)
    record("completing the lift out-scores hovering", len(won) == ns and ns > 0,
           f"{len(won)}/{ns} successful episodes")
    ml, mh, mr = (np.mean([x for x, _ in lift]), np.mean([x for x, _ in hover]),
                  np.mean(rand))
    record("lift > hover > random", ml > mh > mr,
           f"{ml:.3f} > {mh:.3f} > {mr:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obs", default="aruco", choices=["privileged", "aruco"])
    p.add_argument("--dr", action="store_true", help="run with domain randomisation on")
    p.add_argument("--n", type=int, default=40)
    a = p.parse_args()

    cfg = TaskConfig()
    cfg.obs_source = a.obs
    if not a.dr:
        cfg.dr = DRConfig(enabled=False)
    print(f"SO101Lift smoke test  [obs_source={a.obs}, DR={'on' if a.dr else 'off'}]")

    check_calibration()
    env = SO101LiftEnv(cfg)
    check_model(env)
    check_collision(env)
    check_spawn(env)
    check_throughput(env)
    scripted_grasp(env, a.n)
    reward_ordering(env)
    env.close()

    failed = [n for n, ok, _ in _results if not ok]
    print(f"\n{len(_results) - len(failed)}/{len(_results)} checks passed")
    if failed:
        print("FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
