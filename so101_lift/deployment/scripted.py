"""Scripted motion primitives used by the hybrid controller."""
from __future__ import annotations

import time

import numpy as np

from so101_lift import so101_calib as C

from .camera import wrist_kinematics
from .servos import read_rad, write_rad

_IK = None
def ik_position(target_xyz, seed_q, limits, iters=200, tol=1e-4, lam=0.05):
    """Damped-least-squares IK for the grasp point (mid-pad midpoint). Moves the 5
    ARM joints only (gripper fixed); seeded from seed_q so the nearest solution
    keeps the wrist pointing down (cube places flat). Verified <0.1mm in sim.
    Returns (q, residual_m)."""
    import mujoco

    from so101_lift.sim.model import SCENE_PATH
    global _IK
    if _IK is None:
        m = mujoco.MjModel.from_xml_path(SCENE_PATH)
        d = mujoco.MjData(m)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
        qadr = np.array([m.jnt_qposadr[j] for j in jid])
        dadr = np.array([m.jnt_dofadr[j] for j in jid])
        fp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_3")
        mp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad_3")
        _IK = (m, d, qadr, dadr, fp, mp)
    m, d, qadr, dadr, fp, mp = _IK
    def ee_of(q):
        d.qpos[qadr] = q; mujoco.mj_forward(m, d)
        return 0.5 * (d.geom_xpos[fp] + d.geom_xpos[mp])
    q = np.asarray(seed_q, float).copy()
    target = np.asarray(target_xyz, float)
    for _ in range(iters):
        ee = ee_of(q)
        err = target - ee
        if np.linalg.norm(err) < tol:
            break
        Ja = np.zeros((3, m.nv)); Jb = np.zeros((3, m.nv))
        mujoco.mj_jacGeom(m, d, Ja, None, fp)
        mujoco.mj_jacGeom(m, d, Jb, None, mp)
        J = 0.5 * (Ja + Jb)[:, dadr][:, :5]          # arm joints 0..4
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(3), err)
        q[:5] = np.clip(q[:5] + dq, limits[:5, 0], limits[:5, 1])
    return q, float(np.linalg.norm(target - ee_of(q)))


def scripted_lift(bus, q, latch_target, limits, max_delta, control_hz,
                  stopkey=None, log=None):
    """Hybrid lift: after the learned grasp latches (arm frozen, gripper shut),
    raise the cube by marching the ARM joints (shoulder/bicep/elbow/wrist) toward
    their home (up) angles while HOLDING the base at the grasp azimuth and the
    gripper fully closed. Home is ~11cm up, so the gripped cube rises with the
    arm. Deterministic -- sidesteps the RL lift-exploration problem. Marches the
    commanded target (not measured q) like ramp_to_home so a joint lifting the
    cube against gravity gets growing position error -> full torque."""
    from so101_lift.sim.config import TaskConfig
    home = np.array([TaskConfig().home_base_rot, -1.57, 1.57, 1.57, -1.57, 1.4])
    goal = latch_target.copy()
    goal[1:5] = home[1:5]                 # raise shoulder/bicep/elbow/wrist
    goal[0] = latch_target[0]             # keep base azimuth where it grasped
    goal[5] = limits[5, 0]                # keep gripper fully closed on the cube
    goal = np.clip(goal, limits[:, 0], limits[:, 1])
    dt = 1.0 / control_hz
    print(f"\n*** SCRIPTED LIFT -- raising to {np.round(goal, 2).tolist()} "
          f"(gripper held closed) ***")
    if log is not None:
        log.info("scripted lift start goal=%s", np.round(goal, 3).tolist())
    target = q.copy()
    target[5] = limits[5, 0]
    for _ in range(int(20 * control_hz)):            # hard cap ~20s
        t0 = time.time()
        target = np.clip(target + np.clip(goal - target, -max_delta, max_delta),
                         limits[:, 0], limits[:, 1])
        target[5] = limits[5, 0]                     # never let the grip reopen
        write_rad(bus, target, limits)
        if stopkey is not None and stopkey.pressed():
            write_rad(bus, read_rad(bus), limits)
            print("\n*** STOP (space) during lift -- holding. ***")
            if log is not None:
                log.info("STOP (space) during lift -- holding")
            return read_rad(bus)
        time.sleep(max(0.0, dt - (time.time() - t0)))
        if np.max(np.abs((goal - target)[:5])) <= 1e-3:
            break
    # Hold at the top so lagging joints finish under full position error.
    for _ in range(int(1.5 * control_hz)):
        t0 = time.time()
        write_rad(bus, goal, limits)
        time.sleep(max(0.0, dt - (time.time() - t0)))
    q = read_rad(bus)
    print(f"lifted: q={np.round(q, 3).tolist()}")
    if log is not None:
        log.info("scripted lift done q=%s", np.round(q, 3).tolist())
    return q


def _ramp_arm(bus, goal_q, grip_val, limits, max_delta, control_hz,
              stopkey=None, hold_s=0.8):
    """March the commanded arm target to goal_q at <=max_delta/tick while pinning
    the gripper at grip_val, then hold. Marches the target (not measured q) so a
    loaded joint gets growing error -> full torque (see ramp_to_home)."""
    dt = 1.0 / control_hz
    target = read_rad(bus)
    for _ in range(int(20 * control_hz)):
        t0 = time.time()
        step = np.clip(goal_q - target, -max_delta, max_delta)
        target = np.clip(target + step, limits[:, 0], limits[:, 1])
        target[5] = grip_val
        write_rad(bus, target, limits)
        if stopkey is not None and stopkey.pressed():
            write_rad(bus, read_rad(bus), limits)
            return None
        time.sleep(max(0.0, dt - (time.time() - t0)))
        if np.max(np.abs((goal_q - target)[:5])) <= 1e-3:
            break
    for _ in range(int(hold_s * control_hz)):
        t0 = time.time()
        g = goal_q.copy(); g[5] = grip_val
        write_rad(bus, g, limits)
        time.sleep(max(0.0, dt - (time.time() - t0)))
    return read_rad(bus)


def scripted_place(bus, q, place_xy, place_z, limits, max_delta, control_hz,
                   open_val, stopkey=None, log=None, hover=0.06):
    """Grasp->lift->PLACE: carry the gripped cube to a target (x,y) in the base
    frame and set it down. IK (grip held closed) to a hover above the target, lower
    to the grasp height, release, retract. place_z is the ee height at grasp (cube
    centre); the cube ends centred on (place_xy, table)."""
    closed = limits[5, 0]
    hover_xyz = np.array([place_xy[0], place_xy[1], place_z + hover])
    place_xyz = np.array([place_xy[0], place_xy[1], place_z])
    q_hover, r1 = ik_position(hover_xyz, q, limits)
    q_place, r2 = ik_position(place_xyz, q_hover, limits)
    print(f"\n*** SCRIPTED PLACE -> ({place_xy[0]:+.3f},{place_xy[1]:+.3f}) "
          f"IK resid hover={r1*1000:.1f}mm place={r2*1000:.1f}mm ***")
    if log is not None:
        log.info("place target xy=%s z=%.4f ik_resid_mm=(%.1f,%.1f) "
                 "q_hover=%s q_place=%s", place_xy, place_z, r1*1000, r2*1000,
                 np.round(q_hover, 3).tolist(), np.round(q_place, 3).tolist())
    if max(r1, r2) > 0.01:
        print("  WARNING: IK did not converge (>10mm) -- place target likely "
              "unreachable. Aborting place, holding grip.")
        if log is not None:
            log.warning("place IK unconverged resid_mm=(%.1f,%.1f) -- abort",
                        r1*1000, r2*1000)
        return q
    # 1. carry to hover above target (grip closed). 2. lower to place height.
    if _ramp_arm(bus, q_hover, closed, limits, max_delta, control_hz, stopkey) is None:
        return read_rad(bus)
    if _ramp_arm(bus, q_place, closed, limits, max_delta, control_hz, stopkey,
                 hold_s=0.5) is None:
        return read_rad(bus)
    # 3. release: open the gripper and let it settle on the table.
    print("*** RELEASE ***")
    if log is not None:
        log.info("place: releasing gripper -> %.3f", open_val)
    _ramp_arm(bus, q_place, open_val, limits, max_delta, control_hz, stopkey,
              hold_s=1.0)
    # 4. retract straight up (gripper open) so the arm clears the placed cube.
    _ramp_arm(bus, q_hover, open_val, limits, max_delta, control_hz, stopkey)
    q = read_rad(bus)
    print(f"placed and retracted: q={np.round(q, 3).tolist()}")
    if log is not None:
        log.info("scripted place done q=%s", np.round(q, 3).tolist())
    return q


_JAWG = None   # (fixed_pad3_gid, moving_pad3_gid), cached on first use


def jaw_yaw(q: np.ndarray) -> float:
    """World yaw (rad) of the gripper's closing axis, from the two mid jaw pads.

    Mirrors lift_env._jaw_yaw exactly (same MJCF, same geoms) so sim and
    hardware agree on what "jaws aligned to a cube face" means. Not a single
    joint angle -- the closing axis direction depends on the whole chain (see
    lift_env._jaw_yaw docstring), so this goes through full FK.
    """
    import mujoco
    global _JAWG
    m, d, qadr, cam = wrist_kinematics()
    if _JAWG is None:
        g = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        _JAWG = (g("fixed_jaw_pad_3"), g("moving_jaw_pad_3"))
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    fg, mg = _JAWG
    v = d.geom_xpos[mg] - d.geom_xpos[fg]
    return float(np.arctan2(v[1], v[0]))


def _wrap_quarter_turn(err: float) -> float:
    """Wrap a yaw error to [-pi/4, pi/4) -- a cube is 90-degree symmetric, same
    wrap aruco_pose and lift_env use."""
    return (err + np.pi / 4) % (np.pi / 2) - np.pi / 4


def scripted_align(bus, q, cube_yaw, limits, max_delta, control_hz,
                   stopkey=None, log=None, max_correction=0.6):
    """Rotate the wrist (joint 4, Wrist_Roll) so the jaw closing axis lines up
    with the cube face before closing, instead of trusting the policy's own
    approach yaw.

    Root cause (2026-08-28): BQ's training reward (lift_env align_floor=0.5)
    only ever gives partial credit for staying diagonal, so the policy
    converges to a real but nonzero ~13deg yaw error at grasp (see
    yaw_err_deg in run BQ's training log) -- on a 30mm cube that is
    enough to consistently clip a corner instead of a face. This is a stopgap:
    it does not touch the policy, it just corrects the wrist angle at the last
    moment using the SAME cube-yaw estimate the policy already had. The real
    fix is retraining with a stricter align_floor so the policy needs no help
    (later tried in run CC; it collapsed lift success, so this stays a deploy-side
    correction).

    Estimates d(jaw_yaw)/d(q4) by finite difference (not assumed 1:1) since
    jaw_yaw depends on the whole chain, then solves for the joint-4 delta that
    zeroes the wrapped yaw error. Only joint 4 moves; other joints and the
    gripper hold. Clipped to +-max_correction rad (~34 deg) as a sanity bound.
    """
    err = _wrap_quarter_turn(jaw_yaw(q) - cube_yaw)
    eps = 0.02
    q_eps = q.copy(); q_eps[4] += eps
    sens = (jaw_yaw(q_eps) - jaw_yaw(q)) / eps   # d(jaw_yaw)/d(q4), rad/rad
    if abs(sens) < 1e-3:
        if log:
            log.info("align: degenerate sensitivity %.4f, skipping", sens)
        return q
    delta_q4 = float(np.clip(-err / sens, -max_correction, max_correction))
    goal_q = q.copy()
    goal_q[4] = np.clip(q[4] + delta_q4, limits[4, 0], limits[4, 1])
    if log:
        log.info("align: yaw_err=%.1fdeg sens=%.2f delta_q4=%.1fdeg",
                 np.degrees(err), sens, np.degrees(delta_q4))
    print(f"*** ALIGN: yaw_err={np.degrees(err):+.1f}deg -> "
          f"rotating wrist {np.degrees(delta_q4):+.1f}deg ***")
    new_q = _ramp_arm(bus, goal_q, q[5], limits, max_delta, control_hz,
                      stopkey, hold_s=0.15)
    return new_q if new_q is not None else q
