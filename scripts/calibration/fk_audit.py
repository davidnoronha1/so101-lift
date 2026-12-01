#!/usr/bin/env python3
"""FK ground-truth audit: does the MJCF forward-kinematics grasp point match the
REAL gripper position for the same servo angles?

Motivated by deploy-20260825: the BH policy grasps cleanly in sim at the exact
latched cube pose (replay_latch.py: success=1.0, aims to 5.6mm) but on hardware the
gripper lands ~2.3cm too far out RADIALLY. Servos reach goal (present==goal), so the
model and the real arm disagree about where a given set of joint angles puts the
hand. This finds the offset and, by its structure, says whether it is a joint-zero
CALIBRATION error (recalibrate that joint) or LINK geometry (model fix).

Procedure: drive the arm to a few safe, spread-out poses (each collision-checked
before it moves). At each, read the ACTUAL present joint angles, compute the
MJCF-FK grasp point (the jaw-pad-3 midpoint _ee_pos uses), print it, and PAUSE.
You measure the real grasp-point x/y/z from the base origin with a ruler/tape and
note it against the printed prediction. Compare afterwards:
  - a constant offset that grows with reach  -> link geometry (remodel)
  - an offset that tracks one joint's angle   -> that joint's zero (recalibrate)

Reads present position; drives servos gently (bounded march + hold). KEEP A HAND
ON POWER. Ctrl-C freezes and exits.

    python scripts/calibration/fk_audit.py --port /dev/ttyACM0
"""
from __future__ import annotations
import argparse, sys, time
import numpy as np
import mujoco

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift import so101_calib as C
from so101_lift.deployment.servos import build_bus, read_rad, write_rad
from so101_lift.deployment.collision import would_collide
from so101_lift.sim.model import SCENE_PATH
from so101_lift.sim.config import TaskConfig

HOME = np.array([TaskConfig().home_base_rot, -1.57, 1.57, 1.57, -1.57, 1.4])

_FK = None
def fk_grasp(q: np.ndarray) -> np.ndarray:
    """MJCF grasp point (midpoint of fixed_jaw_pad_3 / moving_jaw_pad_3) for the
    six joint angles q -- exactly lift_env._ee_pos on scratch data."""
    global _FK
    if _FK is None:
        m = mujoco.MjModel.from_xml_path(SCENE_PATH)
        d = mujoco.MjData(m)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
        qadr = np.array([m.jnt_qposadr[j] for j in jid])
        gid = lambda s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, s)
        pads = (gid("fixed_jaw_pad_3"), gid("moving_jaw_pad_3"))
        _FK = (m, d, qadr, pads)
    m, d, qadr, pads = _FK
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    return 0.5 * (d.geom_xpos[pads[0]] + d.geom_xpos[pads[1]])


def safe(q) -> bool:
    """Reject any pose that self-collides or drives a link into the table."""
    return not would_collide(q, include_table=True)


def candidate_poses(limits):
    """Straight-ahead poses (base=0 so x~0 and 'forward' is a single tape line),
    at increasing forward reach and hover height, so a reach-dependent FK error is
    visible in a measurement you can actually take: how far forward the jaws stick
    out and how high off the table they are. Each kept only if collision-free."""
    cands = [
        ("near",    np.array([0.0, -1.30, 1.57, 1.57, -1.57, 1.4])),
        ("mid",     np.array([0.0, -1.57, 1.57, 1.57, -1.57, 1.4])),
        ("far",     np.array([0.0, -1.57, 1.30, 1.30, -1.30, 1.4])),
        ("farther", np.array([0.0, -1.40, 1.10, 1.20, -1.30, 1.4])),
    ]
    out = []
    for name, q in cands:
        q = np.clip(q, limits[:, 0], limits[:, 1])
        p = fk_grasp(q)
        if safe(q) and p[2] > 0.05:
            out.append((name, q, p))
    return out


def ramp_to(bus, q_goal, limits, max_delta, hz):
    """Bounded-speed march of the COMMANDED target to q_goal, then hold (same
    scheme as deploy.ramp_to_home). Servo holds at goal after; no need to keep
    writing during the measurement pause."""
    dt = 1.0 / hz
    target = read_rad(bus)
    for _ in range(int(30 * hz)):
        t0 = time.time()
        target = np.clip(target + np.clip(q_goal - target, -max_delta, max_delta),
                         limits[:, 0], limits[:, 1])
        write_rad(bus, target, limits)
        time.sleep(max(0.0, dt - (time.time() - t0)))
        if np.max(np.abs(q_goal - target)) <= 1e-3:
            break
    for _ in range(int(1.5 * hz)):          # settle at full position error
        write_rad(bus, q_goal, limits)
        time.sleep(dt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--max-delta", type=float, default=0.02, help="rad/tick march")
    p.add_argument("--control-hz", type=float, default=20.0)
    a = p.parse_args()

    limits = C.deploy_joint_limits()
    poses = candidate_poses(limits)
    print(f"\n{len(poses)} safe straight-ahead poses. MJCF prediction (cm):")
    print(f"  {'#':>2} {'pose':<8} {'FORWARD (cm)':>13} {'HEIGHT (cm)':>12}")
    for i, (name, q, pr) in enumerate(poses):
        print(f"  {i:>2} {name:<8} {(-pr[1])*100:>13.1f} {pr[2]*100:>12.1f}")
    print("\nThe arm points STRAIGHT AHEAD at each pose. You measure two numbers:\n"
          "  FORWARD = horizontal distance from the base center out to the point\n"
          "            between the jaw teeth (lay a tape on the table, sight down).\n"
          "  HEIGHT  = teeth midpoint height above the table (ruler straight up).\n"
          "Pick ONE consistent base-origin mark and use it for all poses -- the\n"
          "TREND across poses is what matters, not a perfect absolute zero.\n"
          "KEEP A HAND ON POWER. Ctrl-C to freeze and quit.\n")
    input("Enter to begin (arm will move to pose 0)...")

    bus = build_bus(a.port)
    try:
        for i, (name, q, pr) in enumerate(poses):
            print(f"\n--- moving to pose [{i}] {name} ---")
            ramp_to(bus, q, limits, a.max_delta, a.control_hz)
            q_now = read_rad(bus)
            p_now = fk_grasp(q_now)
            dq_deg = np.degrees(q_now - q)
            print(f"  goal-present d_deg    = {np.round(dq_deg,2).tolist()}")
            print(f"  >>> PREDICTED  FORWARD = {(-p_now[1])*100:5.1f} cm    "
                  f"HEIGHT = {p_now[2]*100:5.1f} cm")
            print(f"  >>> MEASURE the real jaw-teeth midpoint: forward + height.")
            input("      Enter when measured, to go to the next pose...")
        print("\nDone. Give me each pose's measured FORWARD and HEIGHT next to the "
              "predicted values and I'll fit the offset (calibration vs geometry).")
    except KeyboardInterrupt:
        write_rad(bus, read_rad(bus), limits)
        print("\n*** Ctrl-C -- arm frozen where it is. ***")
    finally:
        bus.disconnect()


if __name__ == "__main__":
    main()
