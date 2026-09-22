#!/usr/bin/env python3
"""Characterise the STS3215 Present_Load register for use as a policy observation.

The observation carries six normalised actuator loads (lift_env._loads, standing
in for Present_Load). Ablating them on a trained checkpoint took grasping from
9/60 to 0/60, so they matter -- but deploy.py currently sends zeros because the
register's scaling is unknown.

The goal here is NOT calibrated torque in N.m. The policy trains on
`actuator_force / forcerange`, a normalised, signed, consistent number. All that
has to hold on hardware is that Present_Load is normalised the same way and
carries the same information. So this script answers two questions:

  PHASE 1 (gripper, the one that matters)
      Does Present_Load separate "gripper closed on the cube" from "gripper
      closed on air"? If it does, the grasp signal survives transfer and nothing
      else is needed. This is the whole ballgame -- grasping is what the load
      channel is used for.

  PHASE 2 (gravity-loaded joints)
      Regress Present_Load against MuJoCo's qfrc_bias at matched static poses.
      qfrc_bias at zero velocity IS the torque the servo must hold, so the sim
      supplies the reference and no hung masses are needed. This only works
      where gravity actually loads the joint: measured spans are shoulder
      1.174 N.m and bicep 0.685 N.m (usable), but base 0.000, wrist 0.003 and
      gripper 0.011 (useless -- those axes are vertical or unloaded).

Expect a DEADBAND near zero torque. Stiction in the gearbox dominates small
loads, and sysid fitted frictionloss at 8-16x the model nominal, so the low end
of the curve is not linear. Do not extrapolate through it.

    python measure_load.py --port /dev/ttyACM1                    # both phases
    python measure_load.py --port /dev/ttyACM1 --phase gripper    # just the grasp test

SAFETY: the arm moves and the gripper closes. Keep fingers clear of the jaw.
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

SETTLE_S = 1.5
SAMPLES = 12          # readings averaged per static pose
SAMPLE_DT = 0.05
LOAD_LSB = 1.0 / 1023.0   # one register count; the true resolution floor
MIN_R2 = 0.5              # below this a "fit" is stiction, not a torque curve

# Sim-side endpoints of the gripper load channel, from 12 scripted grasps under
# lift_env with DR off (see phase_gripper for why these matter).
SIM_AIR = -0.007
SIM_CUBE = -1.000
# Where the mapped channel saturates, as a fraction of the air->cube span. The
# sim channel is binary, and the cube endpoint varies ~11% run to run with cube
# seating while the air endpoint is exact, so a midpoint knee is more faithful
# than a slope fitted to an endpoint that moves.
KNEE_FRACTION = 0.5

try:
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
except ImportError as e:  # pragma: no cover - hardware-only path
    sys.exit(f"Could not import lerobot motor classes: {e}")


def build_bus(port):
    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def decode_load(raw: float) -> float:
    """STS3215 Present_Load -> signed value in [-1, 1].

    The register is 10 bits of magnitude (0..1023) with bit 10 (0x400) as the
    direction sign, i.e. a PWM-duty proxy rather than a torque. Some lerobot
    versions pre-decode it; a magnitude above 1023 means the sign bit is still
    packed in, so handle both.
    """
    v = int(round(raw))
    if abs(v) > 1023:
        sign = -1.0 if (v & 0x400) else 1.0
        return sign * (v & 0x3FF) / 1023.0
    return float(v) / 1023.0


def read_load(bus) -> np.ndarray:
    raw = bus.sync_read("Present_Load", normalize=False)
    return np.array([decode_load(raw[n]) for n in C.NAMES], float)


def read_ticks(bus) -> np.ndarray:
    raw = bus.sync_read("Present_Position", normalize=False)
    return np.array([raw[n] for n in C.NAMES], float)


def goto(bus, ticks: np.ndarray, settle=SETTLE_S):
    bus.sync_write("Goal_Position",
                   {n: int(round(t)) for n, t in zip(C.NAMES, ticks)},
                   normalize=False)
    time.sleep(settle)


def sample(bus, n=SAMPLES):
    """Mean/std of Present_Load and the settled position."""
    rows = [read_load(bus) for _ in range(n) if not time.sleep(SAMPLE_DT)]
    rows = np.array(rows)
    return rows.mean(axis=0), rows.std(axis=0), read_ticks(bus)


# ------------------------------------------------------------------- phase 1
def phase_gripper(bus, zero, args):
    """Close the gripper on air and on the cube; compare the load readings."""
    gi = C.NAMES.index("arm_gripper")
    lim = C.safe_joint_limits()
    open_ticks = zero.copy()
    open_ticks[gi] = C.rad_to_ticks(np.clip(
        np.array([0] * 5 + [1.4]), lim[:, 0], lim[:, 1]))[gi]
    shut_ticks = zero.copy()
    shut_ticks[gi] = C.rad_to_ticks(np.clip(
        np.array([0] * 5 + [0.02]), lim[:, 0], lim[:, 1]))[gi]

    out = {}
    for label, prompt in (("air", "Gripper will close on NOTHING. Clear the jaw."),
                          ("cube", "Place the CUBE between the jaws, then continue.")):
        print(f"\n--- gripper load, closing on {label} ---")
        goto(bus, open_ticks)
        if not args.yes:
            input(f"  {prompt} Press Enter...")
        goto(bus, shut_ticks, settle=2.0)
        mean, std, ticks = sample(bus)
        out[label] = dict(load=float(mean[gi]), std=float(std[gi]),
                          settled_ticks=float(ticks[gi]),
                          commanded_ticks=float(shut_ticks[gi]))
        print(f"  Present_Load = {mean[gi]:+.4f} +/- {std[gi]:.4f}   "
              f"settled {ticks[gi]:.0f} ticks (commanded {shut_ticks[gi]:.0f}, "
              f"stall gap {shut_ticks[gi]-ticks[gi]:+.0f})")
        goto(bus, open_ticks)

    a, c = out["air"]["load"], out["cube"]["load"]
    # The register is 10-bit, so a static pose often returns the SAME count on
    # every read and the sample std collapses to ~1e-17. That is quantisation,
    # not a noiseless sensor -- dividing by it reports absurd sigmas. The real
    # resolution floor is one count.
    noise = max(out["air"]["std"], out["cube"]["std"], LOAD_LSB)
    sep = abs(c - a) / noise
    print(f"\n  air {a:+.4f} ({a*1023:.0f} counts)   cube {c:+.4f} ({c*1023:.0f} counts)"
          f"\n  separation {abs(c-a):.4f} = {abs(c-a)*1023:.0f} counts = {sep:.1f}x "
          f"the {'sample noise' if noise > LOAD_LSB else 'one-count resolution floor'}")
    out["separation_sigma"] = sep
    out["separation_counts"] = abs(c - a) * 1023.0

    if sep < 3.0:
        print("  VERDICT: NOT usable as a grasp signal -- the two cases overlap.")
        print("  Leave deploy.py sending zeros; DRConfig.obs_load_dropout_p already")
        print("  trains the policy to tolerate that.")
        out["usable"] = False
        return out

    print("  VERDICT: usable. Present_Load distinguishes a real grasp.")
    out["usable"] = True
    # The policy does NOT train on Present_Load units, it trains on
    # actuator_force/forcerange. Measured in sim over 12 scripted grasps:
    # closed on air -0.007, holding the cube -1.000 with sd 0.0000 over all 324
    # grasping samples. The sim gripper drives well past its 3.5 N.m forcerange,
    # so the channel SATURATES: it is a binary grasp flag, not a proportional
    # force. Hardware reaches only ~11-14% of full scale, so feeding the register
    # through raw would read as "no grasp" in every state -- the same input as
    # the ablation that took grasping from 9/60 to 0/60.
    #
    # So do NOT fit a slope to the span. Repeated runs give air = 0.0469 to the
    # count, but cube = 0.1408 then 0.1564 (144 vs 160 counts) purely from how
    # the cube seats between the pads. The span is ~11% uncertain; the presence
    # of contact is not. Put the knee at the midpoint and saturate above it, so
    # any genuine grasp maps to -1 regardless of seating.
    knee = a + KNEE_FRACTION * (c - a)
    out["deploy_map"] = dict(air=a, cube=c, knee=knee,
                             sim_air=SIM_AIR, sim_cube=SIM_CUBE)
    print(f"\n  deploy mapping (written to the json, applied by deploy.map_gripper_load):")
    print(f"    sim: air {SIM_AIR:+.3f} -> grasp {SIM_CUBE:+.3f}   (saturated: a binary flag)")
    print(f"    hw : air {a:+.3f} -> grasp {c:+.3f}   ({abs(c-a)*100:.0f}% of full scale)")
    print(f"    knee at {knee:+.4f} ({knee*1023:.0f} counts); ramp air->knee, "
          f"saturate above")
    if abs(c - a) * 1023 < 30:
        print("  WARNING: under 30 counts of separation. Re-seat the cube and")
        print("  re-run -- a weak grasp here puts the knee too low and the policy")
        print("  will read contact that is not there.")
    return out


# ------------------------------------------------------------------- phase 2
def phase_gravity(bus, zero, args):
    """Regress Present_Load against MuJoCo qfrc_bias over static poses."""
    import mujoco
    from lift_env import _SCENE

    m = mujoco.MjModel.from_xml_path(_SCENE)
    d = mujoco.MjData(m)
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
    qadr = np.array([m.jnt_qposadr[j] for j in jid])
    dadr = np.array([m.jnt_dofadr[j] for j in jid])
    lim = C.safe_joint_limits()

    # Poses chosen to swing the shoulder and bicep through their gravity range;
    # the other four axes gain nothing from this and are reported for reference.
    poses = []
    for sh in (-2.2, -1.6, -1.0, -0.5):
        for bi in (0.6, 1.6, 2.6):
            q = np.array([0.0, sh, bi, 0.0, 0.0, 1.4])
            poses.append(np.clip(q, lim[:, 0], lim[:, 1]))

    print(f"\n--- gravity sweep, {len(poses)} static poses ---")
    if not args.yes:
        input("  WORKSPACE CLEAR? The arm will move through large poses. Enter...")

    loads, torques = [], []
    for k, q in enumerate(poses):
        goto(bus, C.rad_to_ticks(q), settle=2.0)
        mean, std, ticks = sample(bus)
        q_real = C.ticks_to_rad(ticks)
        d.qpos[qadr] = q_real
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        tau = d.qfrc_bias[dadr].copy()
        loads.append(mean)
        torques.append(tau)
        print(f"  pose {k:2d}: shoulder tau {tau[1]:+.3f} N.m load {mean[1]:+.4f} | "
              f"bicep tau {tau[2]:+.3f} load {mean[2]:+.4f}")

    loads = np.array(loads)
    torques = np.array(torques)
    fits = {}
    print(f"\n{'joint':13}{'tau span':>10}{'slope':>12}{'offset':>10}{'R^2':>8}")
    for i, n in enumerate(C.NAMES):
        span = float(torques[:, i].max() - torques[:, i].min())
        if span < 0.15:
            print(f"{n:13}{span:10.3f}    -- gravity cannot load this axis --")
            fits[n] = dict(tau_span=span, usable=False)
            continue
        A = np.vstack([torques[:, i], np.ones(len(torques))]).T
        (slope, off), *_ = np.linalg.lstsq(A, loads[:, i], rcond=None)
        pred = A @ np.array([slope, off])
        ss_res = float(((loads[:, i] - pred) ** 2).sum())
        ss_tot = float(((loads[:, i] - loads[:, i].mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        ok = r2 >= MIN_R2
        fits[n] = dict(tau_span=span, slope=float(slope), offset=float(off),
                       r2=float(r2), usable=bool(ok))
        print(f"{n:13}{span:10.3f}{slope:12.4f}{off:10.4f}{r2:8.3f}"
              f"{'' if ok else '   <- NO FIT'}")
    print("\n  slope is Present_Load units per N.m. Low R^2 on a joint with a wide")
    print("  tau span means stiction is dominating -- expected near zero torque.")

    fitted = [n for n, f in fits.items() if f.get("usable")]
    if not fitted:
        print("\n  VERDICT: no joint yielded a torque calibration. Present_Load on the")
        print("  non-gripper joints does not track gravity load on this arm -- the")
        print("  gearbox holds the pose, so the motor draws little duty regardless of")
        print("  the torque it is holding. Those five channels carry no information")
        print("  the policy can use. deploy.py should send ZERO for them (which is")
        print("  what DRConfig.obs_load_dropout_p already trains against) and map only")
        print("  the gripper channel, from phase 1.")
    return fits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--phase", default="both", choices=["both", "gripper", "gravity"])
    p.add_argument("--out", default="load_characterisation.json")
    p.add_argument("--yes", action="store_true", help="skip safety prompts")
    a = p.parse_args()

    zero = (C.TICK_LO + C.TICK_HI) / 2.0
    bus = build_bus(a.port)
    print("Connected. Moving to the zero pose...")
    goto(bus, zero, settle=3.0)

    result = {}
    if a.phase in ("both", "gripper"):
        result["gripper"] = phase_gripper(bus, zero, a)
    if a.phase in ("both", "gravity"):
        result["gravity"] = phase_gravity(bus, zero, a)

    goto(bus, zero, settle=2.0)
    bus.disconnect()
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
