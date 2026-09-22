#!/usr/bin/env python3
"""Verify so101_calib's tick<->radian mapping against the real arm. RUN THIS FIRST.

What it checks, in order of how badly it hurts to get wrong:

  1. SIGN -- does increasing tick count move each joint in the direction the MJCF
     calls positive? All six are currently ASSUMED +1 and none has been measured.
     A wrong sign makes that one joint mirror-image: the policy commands
     "elbow +0.08 rad" and the real joint goes -0.08. It looks perfect in sim.

     Note scripts/zeropos.py CANNOT catch this. It confirms the arm lands in the
     right zero pose, and sign only shows up once you move away from zero. The
     two checks are complementary, not redundant.

  2. TICK_ZERO -- already confirmed via scripts/zeropos.py (factory-range
     midpoints are the set that lands the arm in the sim's zero pose). Re-checked
     here as a regression, since a re-horned servo silently invalidates it.

  3. Tracking -- how closely the servo actually reaches a commanded position, and
     how long it takes. Feeds action_delay_steps and the kp range in DRConfig.

Method for sign: command a joint to TICK_ZERO, then to TICK_ZERO + delta, and
read Present_Position back. The servo's own encoder tells us the tick direction;
what we cannot read electrically is which physical direction that is, so the
script asks you to confirm against the MJCF axis. Answer by watching the arm.

SAFETY: the arm moves. One joint at a time, small deltas, clamped to the factory
range. Clear the workspace and keep a hand on the power.

    python verify_on_hardware.py --port /dev/ttyACM1 --role follower
    python verify_on_hardware.py --port /dev/ttyACM1 --joint arm_elbow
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

try:
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
except ImportError as e:  # pragma: no cover - hardware-only path
    print(f"Could not import lerobot motor classes: {e}")
    sys.exit(1)

# Physical direction each MJCF joint's positive rotation moves the arm, phrased
# so it can be judged by eye. Keep in sync with so_arm100.xml joint axes.
POSITIVE_MEANS = {
    "arm_base":     "base rotates so the gripper swings toward the arm's LEFT",
    "arm_shoulder": "shoulder pitches the upper arm FORWARD/DOWN",
    "arm_bicep":    "elbow OPENS (forearm extends away from the upper arm)",
    "arm_elbow":    "wrist pitches the gripper UP",
    "arm_wrist":    "wrist rolls CLOCKWISE seen from behind the gripper",
    "arm_gripper":  "jaw OPENS",
}

# ~30 deg. A single small step is genuinely hard to judge by eye, so this is
# both large and repeated: the joint oscillates between zero and zero+delta a
# few times while you watch. Direction is much easier to read off a repeating
# motion than off one settle. Clamped per joint to a fraction of the headroom
# remaining to the safe limit, so a big default cannot drive anything into a
# hard stop or the table.
DELTA_TICKS = 350
HEADROOM_FRACTION = 0.45
SETTLE_S = 1.5
SWEEP_S = 1.0


def build_bus(port: str):
    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def read_ticks(bus) -> dict:
    return bus.sync_read("Present_Position", normalize=False)


def goto(bus, targets: dict, settle=SETTLE_S):
    bus.sync_write("Goal_Position", targets, normalize=False)
    time.sleep(settle)
    return read_ticks(bus)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--role", choices=["follower", "leader"], default="follower")
    p.add_argument("--joint", default=None, help="verify only this joint")
    p.add_argument("--delta", type=int, default=DELTA_TICKS,
                   help=f"sweep amplitude in ticks (default {DELTA_TICKS}, "
                        f"~{np.degrees(DELTA_TICKS * C.TICK2RAD):.0f} deg). Clamped "
                        f"per joint to {HEADROOM_FRACTION:.0%} of available headroom.")
    p.add_argument("--repeat", type=int, default=3,
                   help="back-and-forth sweeps per joint; raise it if the motion "
                        "is still hard to read")
    p.add_argument("--out", default="hardware_verification.json")
    p.add_argument("--yes", action="store_true", help="skip the safety prompt")
    a = p.parse_args()

    lo = C.LEADER_TICK_LO if a.role == "leader" else C.TICK_LO
    hi = C.LEADER_TICK_HI if a.role == "leader" else C.TICK_HI
    zero = (lo + hi) / 2.0
    safe = C.safe_joint_limits()

    names = [a.joint] if a.joint else list(C.NAMES)
    for n in names:
        if n not in C.NAMES:
            sys.exit(f"unknown joint {n!r}; expected one of {C.NAMES}")

    print(f"Connecting to {a.role} on {a.port} ...")
    bus = build_bus(a.port)
    print("Connected.")
    if not a.yes:
        input("\nWORKSPACE CLEAR? The arm will move. Press Enter...")

    home = {n: int(round(zero[i])) for i, n in enumerate(C.NAMES)}
    print("\nMoving all joints to TICK_ZERO (factory-range midpoints)...")
    raw = goto(bus, home, settle=3.0)
    z_err = {n: raw[n] - home[n] for n in C.NAMES}
    print("  settle error (ticks): " + ", ".join(f"{n}={z_err[n]:+d}" for n in C.NAMES))
    worst = max(abs(v) for v in z_err.values())
    print(f"  TICK_ZERO regression: {'OK' if worst <= 25 else 'CHECK'} (worst {worst} ticks)")
    input("\nIs the arm in the neutral/straight pose the sim calls zero? Enter to continue...")

    results = {}
    safe_ticks = np.sort(np.stack([C.rad_to_ticks(safe[:, 0]),
                                   C.rad_to_ticks(safe[:, 1])], axis=1), axis=1)

    for n in names:
        i = C.NAMES.index(n)
        z = int(round(zero[i]))
        # Stay inside BOTH the factory range and the MJCF-intersected safe range,
        # then use only a fraction of what is left.
        up = min(hi[i], safe_ticks[i, 1]) - z
        down = z - max(lo[i], safe_ticks[i, 0])
        if up >= down:
            delta = int(min(a.delta, up * HEADROOM_FRACTION))
        else:
            delta = -int(min(a.delta, down * HEADROOM_FRACTION))
        target = z + delta

        print(f"\n--- {n} (motor {C.MOTOR_IDS[i]}, MJCF {C.MJCF[i]}) ---")
        print(f"  sweeping {z} <-> {target} ticks ({delta:+d}, "
              f"{np.degrees(delta * C.TICK2RAD):+.1f} deg), {a.repeat}x")
        print(f"  MJCF positive for this joint means: {POSITIVE_MEANS[n]}")
        input("  WATCH THE ARM. Press Enter to start the sweep...")

        cmd = dict(home)
        t0 = time.time()
        raw = None
        for rep in range(a.repeat):
            cmd[n] = target
            raw = goto(bus, cmd, settle=SWEEP_S)
            cmd[n] = z
            goto(bus, cmd, settle=SWEEP_S)
        # Final positive-going move, left in place so the settle reading below
        # reflects the commanded direction rather than the return stroke.
        cmd[n] = target
        raw = goto(bus, cmd, settle=SETTLE_S)

        moved = raw[n] - z
        print(f"  encoder moved {moved:+d} ticks in {time.time()-t0:.1f}s total "
              f"(tracking error {target - raw[n]:+d})")
        if abs(moved) < abs(delta) * 0.5:
            print(f"  WARNING: joint moved less than half the commanded {delta:+d} "
                  "ticks -- check for a mechanical stop, a stall, or low torque.")
        if delta < 0:
            print("  NOTE this joint had more headroom DOWNWARD, so it was swept "
                  "toward NEGATIVE ticks. Answer for the direction the arm moved "
                  "on the OUTBOUND stroke, then the sign is inverted for you.")
        ans = ""
        while ans not in ("y", "n"):
            ans = input("  On the OUTBOUND stroke, did the arm move in THAT "
                        "direction? [y/n] ").strip().lower()
        # If we had to sweep toward negative ticks, an arm that moved the
        # MJCF-positive way means ticks and MJCF angle run opposite: SIGN = -1.
        sign = (+1 if ans == "y" else -1) * (+1 if delta > 0 else -1)
        expected = int(C.SIGN[i])
        agree = sign == expected
        print(f"  measured SIGN = {sign:+d}, so101_calib has {expected:+d} -> "
              f"{'OK' if agree else 'MISMATCH -- update so101_calib.JOINTS'}")
        results[n] = {
            "motor_id": C.MOTOR_IDS[i], "mjcf": C.MJCF[i],
            "commanded_delta_ticks": delta, "encoder_delta_ticks": int(moved),
            "tracking_error_ticks": int(target - raw[n]),
            "measured_sign": sign, "calib_sign": expected, "agrees": agree,
        }
        goto(bus, home)

    bus.disconnect()
    with open(a.out, "w") as f:
        json.dump({"role": a.role, "tick_zero_settle_error": z_err,
                   "joints": results}, f, indent=2)

    bad = [n for n, r in results.items() if not r["agrees"]]
    print(f"\n{'='*60}\nwrote {a.out}")
    if bad:
        print(f"SIGN MISMATCH on: {', '.join(bad)}")
        print("Fix the `sign` column in so101_calib.JOINTS before training or deploying.")
    else:
        print(f"All {len(results)} verified joints agree with so101_calib.SIGN.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
