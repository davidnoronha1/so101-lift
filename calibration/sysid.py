#!/usr/bin/env python3
"""Fit sim actuator parameters to real STS3215 step responses, then narrow DR.

DRConfig currently guesses: kp +/-30%, damping/friction 0.5-2.5x,
action_delay_steps (0,3), backlash 0.010 rad. Wide guessed ranges cost sample
efficiency and can make the task unlearnable; wide ranges centred on a MEASURED
value cost much less. This script replaces the guess with a fit.

Two phases:

  record  -- drive each joint through step commands (out AND back) on
             hardware and log (t, commanded_ticks, present_ticks,
             elevation_frac, base_ticks[6]) at the control rate. Gravity-
             sensitive joints (shoulder, bicep) are probed at several
             shoulder elevations, not just home.
  fit     -- replay the same steps in MuJoCo, from each segment's own logged
             base pose (so elevation/gravity loading carries through),
             searching kp / damping / frictionloss / latency to minimise
             trajectory error, and print a DRConfig centred on the result.

    python sysid.py record --port /dev/ttyACM1 --out sysid_log.npz
    MUJOCO_GL=egl python sysid.py fit --log sysid_log.npz

Fitting is deliberately a coarse grid + local refine rather than a gradient
method: the objective is cheap, the parameter count is small, and a coarse
search will not silently converge into a local minimum that happens to look
plausible.

SAFETY (record): the arm moves. One joint at a time, bounded steps.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import so101_calib as C

# A segment is rejected if its base pose already has this many contacts deeper
# than PENETRATION_M when replayed in the MJCF -- see the guard in fit().
PENETRATION_M = 1e-3
MAX_PENETRATING_CONTACTS = 2   # the cube resting on the table is legitimate

CONTROL_HZ = 100.0
STEP_TICKS = (80, 160, 240)          # step sizes to probe dynamics, both directions
BACKLASH_STEP_TICKS = (20, 40)       # small steps: too small to see dynamics, just
                                      # big enough to cross the gear-lash deadband
HOLD_S = 1.2

# arm_bicep (the elbow) and arm_shoulder both carry the weight of everything
# downstream of them, so their apparent stiffness/friction depends on how much
# gravity torque they're fighting -- a single pose can't separate "gravity load
# at this elevation" from "intrinsic joint friction". Repeat their step battery
# at several arm_shoulder elevations so the fit sees the same joint under
# different gravity loading and can tell the two apart.
GRAVITY_SENSITIVE = ("arm_shoulder", "arm_bicep")
ELEVATION_FRACS = (0.2, 0.5, 0.8)    # fraction of arm_shoulder's tick range


# --------------------------------------------------------------------- record
def record(args):
    try:
        from lerobot.motors import Motor, MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus
    except ImportError as e:
        sys.exit(f"Could not import lerobot motor classes: {e}")

    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=args.port, motors=motors)
    bus.connect()

    zero = (C.TICK_LO + C.TICK_HI) / 2.0
    home = {n: int(round(zero[i])) for i, n in enumerate(C.NAMES)}
    names = [args.joint] if args.joint else list(C.NAMES)

    if not args.yes:
        input("WORKSPACE CLEAR? The arm will move. Press Enter...")
    bus.sync_write("Goal_Position", home, normalize=False)
    time.sleep(3.0)

    dt = 1.0 / CONTROL_HZ
    shoulder_i = C.NAMES.index("arm_shoulder")

    def _log_hold(rows, target, base, n):
        # `base` is the exact commanded pose we're holding all OTHER joints at
        # (not a noisy readback), so the fit can reconstruct sim q0 exactly.
        t0 = time.time()
        base_row = tuple(float(base[m]) for m in C.NAMES)
        while time.time() - t0 < HOLD_S:
            present = bus.sync_read("Present_Position", normalize=False)
            rows.append((time.time() - t0, float(target), float(present[n]),
                        float(elev_frac)) + base_row)
            time.sleep(max(0.0, dt - (time.time() - t0) % dt))

    logs = {}
    for n in names:
        i = C.NAMES.index(n)
        elevations = ELEVATION_FRACS if n in GRAVITY_SENSITIVE else (0.5,)
        rows = []
        for elev_frac in elevations:
            base = dict(home)
            if n in GRAVITY_SENSITIVE:
                base["arm_shoulder"] = int(round(
                    C.TICK_LO[shoulder_i]
                    + elev_frac * (C.TICK_HI[shoulder_i] - C.TICK_LO[shoulder_i])))
            bus.sync_write("Goal_Position", base, normalize=False)
            time.sleep(HOLD_S * 1.5)  # settle into this elevation before probing

            for step in STEP_TICKS + BACKLASH_STEP_TICKS:
                for direction in (+1, -1):
                    target = int(round(np.clip(base[n] + direction * step,
                                               C.TICK_LO[i] + 5, C.TICK_HI[i] - 5)))
                    cmd = dict(base)
                    cmd[n] = target
                    bus.sync_write("Goal_Position", cmd, normalize=False)
                    _log_hold(rows, target, base, n)
                    # Log the return stroke too instead of throwing it away --
                    # it's a second, oppositely-directed step response for free.
                    bus.sync_write("Goal_Position", base, normalize=False)
                    _log_hold(rows, base[n], base, n)
        logs[n] = np.array(rows, float)
        print(f"  {n}: {len(rows)} samples over {len(elevations)} elevation(s)")

    bus.sync_write("Goal_Position", home, normalize=False)
    time.sleep(1.0)
    bus.disconnect()
    np.savez(args.out, control_hz=CONTROL_HZ, **logs)
    print(f"wrote {args.out}")


# ------------------------------------------------------------------------ fit
def _simulate(model, data, aid, qadr, jidx, targets, delay_steps, n_substeps, q0):
    """Replay a commanded-tick trajectory in sim, return joint angles in ticks."""
    import mujoco
    mujoco.mj_resetData(model, data)
    data.qpos[qadr] = q0
    data.ctrl[aid] = q0
    queue = [q0.copy() for _ in range(delay_steps + 1)]
    out = []
    for tgt in targets:
        q = q0.copy()
        q[jidx] = tgt
        queue.append(q)
        data.ctrl[aid] = queue.pop(0)
        for _ in range(n_substeps):
            mujoco.mj_step(model, data)
        out.append(data.qpos[qadr][jidx])
    return np.array(out)


def fit(args):
    import mujoco
    from lift_env import _SCENE

    log = np.load(args.log)
    hz = float(log["control_hz"]) if "control_hz" in log else CONTROL_HZ
    model = mujoco.MjModel.from_xml_path(_SCENE)
    data = mujoco.MjData(model)
    jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
    aid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in C.MJCF]
    qadr = np.array([model.jnt_qposadr[j] for j in jid])
    dadr = np.array([model.jnt_dofadr[j] for j in jid])
    n_substeps = int(round(1.0 / (hz * model.opt.timestep)))

    kp0 = model.actuator_gainprm[aid, 0].copy()
    # The viscous term lives in the ACTUATOR (biasprm[:,2] = -kv, set by the
    # MJCF's dampratio=1), not in dof_damping -- which is 0 for every joint in
    # this model. An earlier version of this script swept dof_damping and got a
    # no-op: scaling 0 leaves 0, so every value scored identically and argmin
    # returned whichever came first in the grid, which reads exactly like a
    # parameter pinned at its floor. Check for a zero nominal before believing
    # any "wants to be smaller" result.
    kv0 = model.actuator_biasprm[aid, 2].copy()
    fr0 = model.dof_frictionloss[dadr].copy()
    if np.allclose(model.dof_damping[dadr], 0):
        print("  (dof_damping is 0 in this model; fitting actuator kv instead)")
    zero = (C.TICK_LO + C.TICK_HI) / 2.0

    fitted = {}
    for n in C.NAMES:
        if n not in log or (args.joint and n != args.joint):
            continue
        i = C.NAMES.index(n)
        rows = log[n]
        # Columns: t, target_tick, present_tick, elevation_frac, base_ticks[6].
        # base_ticks is the exact commanded pose of ALL joints during that hold
        # (e.g. an elevated arm_shoulder for gravity-sensitive joints), not
        # just this joint's own home -- it's what lets a segment recorded at a
        # non-home elevation replay with the right gravity load in sim instead
        # of silently being simulated from a flat pose that never happened.
        base_ticks = rows[:, 4:10]

        # Convert the logged tick columns to MJCF radians for this joint only.
        def t2r(ticks):
            full = np.tile(zero, (len(ticks), 1))
            full[:, i] = ticks
            return C.ticks_to_rad(full)[:, i]

        cmd_rad = t2r(rows[:, 1])
        meas_rad = t2r(rows[:, 2])

        # `record` drives the joint back to base BETWEEN steps and now logs
        # that return stroke too, so the log is a series of independent step
        # responses (out-and-back), not one trajectory. Split where the
        # per-step clock resets and simulate each segment from ITS OWN base
        # pose; replaying them end-to-end would charge the model for a
        # discontinuity the hardware never saw.
        t = rows[:, 0]
        starts = [0] + [k for k in range(1, len(t)) if t[k] < t[k - 1]]
        segs = [(a, b) for a, b in zip(starts, starts[1:] + [len(t)]) if b - a > 2]

        # Reject segments whose base pose starts the ARM INSIDE THE TABLE in sim.
        # arm_shoulder's elevation-0.80 battery does exactly this: replaying it
        # gives 52 contacts with both jaw pad sets penetrating, the arm explodes
        # off the penetration, slams the joint limit and settles resting on the
        # table. Fitting to it drove RMSE to 49 deg and pinned kv and friction at
        # the grid FLOOR -- a degenerate optimum, not a soft joint. The two
        # valid elevations track at 2.4-2.7 deg on the same nominal model.
        #
        # This is a RECORDING-side problem: the real arm was not in its table at
        # those angles. Either the MJCF table height / base mount disagrees with
        # the bench, or `record` picked an elevation the real arm could not hold.
        # Worth resolving, but until then the data must not be fitted to.
        kept, dropped = [], []
        for a0, b0 in segs:
            data_probe = data
            mujoco.mj_resetData(model, data_probe)
            data_probe.qpos[qadr] = C.ticks_to_rad(base_ticks[a0])
            mujoco.mj_forward(model, data_probe)
            pen = sum(1 for c in range(data_probe.ncon)
                      if data_probe.contact[c].dist < -PENETRATION_M)
            (dropped if pen > MAX_PENETRATING_CONTACTS else kept).append((a0, b0))
        if dropped:
            print(f"  {n}: dropped {len(dropped)}/{len(segs)} segments whose base "
                  f"pose starts penetrating the scene")
        segs = kept
        if not segs:
            print(f"  {n}: SKIPPED -- every segment starts in penetration")
            continue

        # Grids are deliberately wide. A first pass with damping in (0.5..4) and
        # friction in (0.5..4) pinned every joint at the damping floor and the
        # friction ceiling, which is not a fit -- it is the search running out of
        # room. Edge hits are reported below so this stays visible.
        # Widened after a pass where four of six joints pinned friction at 16.0
        # and three pinned kp at 2.2 -- ceilings, not optima.
        KP_G = (0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0, 4.0)
        DMP_G = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)      # actuator kv scale
        FR_G = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
        best = None
        for kp_s in KP_G:
            for dmp_s in DMP_G:
                for fr_s in FR_G:
                    for delay in (0, 1, 2, 3):
                        model.actuator_gainprm[aid[i], 0] = kp0[i] * kp_s
                        model.actuator_biasprm[aid[i], 1] = -kp0[i] * kp_s
                        model.actuator_biasprm[aid[i], 2] = kv0[i] * dmp_s
                        model.dof_frictionloss[dadr[i]] = fr0[i] * fr_s
                        res = []
                        for a0, b0 in segs:
                            q0 = C.ticks_to_rad(base_ticks[a0])
                            sim = _simulate(model, data, aid, qadr, i,
                                            cmd_rad[a0:b0], delay, n_substeps,
                                            q0)
                            res.append(sim - meas_rad[a0:b0])
                        err = float(np.sqrt(np.mean(np.concatenate(res) ** 2)))
                        if best is None or err < best[0]:
                            best = (err, kp_s, dmp_s, fr_s, delay)
        # restore
        model.actuator_gainprm[aid[i], 0] = kp0[i]
        model.actuator_biasprm[aid[i], 1] = -kp0[i]
        model.actuator_biasprm[aid[i], 2] = kv0[i]
        model.dof_frictionloss[dadr[i]] = fr0[i]

        err, kp_s, dmp_s, fr_s, delay = best
        edges = [lbl for lbl, v, g in (("kp", kp_s, KP_G), ("kv", dmp_s, DMP_G),
                                       ("friction", fr_s, FR_G))
                 if v in (g[0], g[-1])]
        fitted[n] = dict(kp_scale=kp_s, kv_scale=dmp_s,
                         friction_scale=fr_s, delay_steps=delay,
                         rmse_rad=err, at_grid_edge=edges)
        print(f"  {n:13s} kp x{kp_s:.2f}  kv x{dmp_s:.2f}  friction x{fr_s:.2f}  "
              f"delay {delay}  RMSE {np.degrees(err):.2f} deg"
              + (f"   EDGE: {','.join(edges)}" if edges else ""))

    if not fitted:
        sys.exit("no joints found in the log")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(fitted, fh, indent=2)
        print(f"  wrote {args.out}")
    if args.joint:
        return fitted   # a shard: the summary below needs all six

    _summarise(fitted)


def _summarise(fitted: dict):
    kps = np.array([f["kp_scale"] for f in fitted.values()])
    dms = np.array([f["kv_scale"] for f in fitted.values()])
    frs = np.array([f["friction_scale"] for f in fitted.values()])
    dls = np.array([f["delay_steps"] for f in fitted.values()])

    def band(x, rel=0.25):
        return (float(x.mean() * (1 - rel)), float(x.mean() * (1 + rel)))

    print("\nSuggested DRConfig, centred on the fit (+/-25%) instead of guessed:")
    print(f"    actuator_kp_scale   = {tuple(round(v,3) for v in band(kps))}")
    print(f"    actuator_kv_scale   = {tuple(round(v,3) for v in band(dms))}")
    print(f"    joint_friction_scale= {tuple(round(v,3) for v in band(frs))}")
    print(f"    action_delay_steps  = ({int(dls.min())}, {int(dls.max())})")
    print("\nNOTE these are scales relative to the CURRENT MJCF values. Apply them to "
          "the model as new nominals, then keep a band around the new nominal -- do "
          "not stack the scale and the DR range twice.")


def merge(args):
    fitted = {}
    for s in args.shards:
        with open(s) as fh:
            fitted.update(json.load(fh))
    order = [n for n in C.NAMES if n in fitted]
    fitted = {n: fitted[n] for n in order}
    print(f"merged {len(fitted)} joints from {len(args.shards)} shards")
    for n, f in fitted.items():
        print(f"  {n:13s} kp x{f['kp_scale']:.2f}  kv x{f['kv_scale']:.2f}  "
              f"friction x{f['friction_scale']:.2f}  delay {f['delay_steps']}  "
              f"RMSE {np.degrees(f['rmse_rad']):.2f} deg"
              + (f"   EDGE: {','.join(f['at_grid_edge'])}" if f['at_grid_edge'] else ""))
    with open(args.out, "w") as fh:
        json.dump(fitted, fh, indent=2)
    print(f"wrote {args.out}")
    _summarise(fitted)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--port", required=True)
    r.add_argument("--joint", default=None)
    r.add_argument("--out", default="sysid_log.npz")
    r.add_argument("--yes", action="store_true")
    r.set_defaults(func=record)
    f = sub.add_parser("fit")
    f.add_argument("--log", default="sysid_log.npz")
    # The grid is 840 combos x every logged step, so a rich log costs ~25 min on
    # the two gravity-loaded joints. --joint lets the six run as parallel
    # processes and `merge` stitches the shards back together.
    f.add_argument("--joint", default=None, help="fit one joint only")
    f.add_argument("--out", default=None, help="write the fit to this json")
    f.set_defaults(func=fit)
    g = sub.add_parser("merge", help="combine per-joint fit shards")
    g.add_argument("shards", nargs="+")
    g.add_argument("--out", default="sysid_fit.json")
    g.set_defaults(func=merge)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
