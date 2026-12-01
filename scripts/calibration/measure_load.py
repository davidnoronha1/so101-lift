#!/usr/bin/env python3
"""Measure Present_Load on the real arm.

The gripper phase compares a grasp on the cube with a close in air and produces
the deployment load map. The static gravity phase compares arm readings with
MuJoCo gravity torque. For moving-joint telemetry use hwcheck_full.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift import so101_calib as C
from so101_lift.deployment.servos import build_bus, read_load, read_ticks, write_ticks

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


def goto(bus, ticks: np.ndarray, settle=SETTLE_S):
    write_ticks(bus, ticks)
    time.sleep(settle)


def sample(bus, n=SAMPLES):
    """Mean/std of Present_Load and the settled position."""
    rows = []
    for _ in range(n):
        time.sleep(SAMPLE_DT)
        rows.append(read_load(bus))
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
    from so101_lift.sim.model import SCENE_PATH

    m = mujoco.MjModel.from_xml_path(SCENE_PATH)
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
