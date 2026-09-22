#!/usr/bin/env python3
"""Measure the commanded-delta deadband each joint has, i.e. DRConfig.backlash_rad.

`backlash_rad` is currently a 0.010 guess, which is 12.5% of a full-scale action
(max_delta_rad = 0.08). If the real number is double that, a meaningful slice of
the policy's fine positioning does nothing at all on hardware -- and fine
positioning is exactly what the grasp needs. This measures it.

WHAT IS MEASURED, AND WHY IT MATCHES THE MODEL
    lift_env applies backlash as a deadband on the COMMANDED DELTA:

        delta = where(|delta| < backlash_rad, 0, delta)      # lift_env.py:463

    so the measurement mirrors that exactly: from a settled pose, command a step
    of size d and see whether the output shaft moves. The smallest d that moves
    it is the number the model wants.

    That deliberately lumps true gear backlash together with the stiction
    deadband -- they are physically different (backlash is direction-dependent
    lost motion, stiction is a symmetric breakaway threshold) but the model has
    one parameter for both, so one measurement is the honest match. Splitting
    them would produce a number nothing consumes.

    Both directions are probed separately and per pose, because backlash is
    largest when reversing direction and gravity-loaded joints behave
    differently going up versus down. The reported value is the median.

    python measure_backlash.py --port /dev/ttyACM0
    python measure_backlash.py --port /dev/ttyACM0 --joint arm_wrist

SAFETY: motions are tiny (under 3 degrees). The arm holds a pose between probes.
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

# Probe sizes in ticks. 1 tick = 2*pi/4096 rad = 0.088 deg. The guessed 0.010 rad
# is ~6.5 ticks, so the grid brackets it well on both sides.
PROBE_TICKS = (1, 2, 3, 4, 6, 8, 11, 15, 20, 28, 40)
MOVE_THRESH_TICKS = 2.0    # encoder jitter floor; below this "it did not move"
SETTLE_S = 0.9
SAMPLES = 8
REPEATS = 2                # per direction, per pose (3 poses x 2 dirs x 2 = 12)

try:
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
except ImportError as e:  # pragma: no cover - hardware only
    sys.exit(f"Could not import lerobot motor classes: {e}")


def build_bus(port):
    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def read_ticks(bus, n=SAMPLES) -> np.ndarray:
    rows = []
    for _ in range(n):
        raw = bus.sync_read("Present_Position", normalize=False)
        rows.append([raw[m] for m in C.NAMES])
        time.sleep(0.02)
    return np.median(np.array(rows, float), axis=0)


def goto(bus, ticks, settle=SETTLE_S):
    bus.sync_write("Goal_Position",
                   {n: int(round(t)) for n, t in zip(C.NAMES, ticks)},
                   normalize=False)
    time.sleep(settle)


def probe(bus, base_ticks, j, direction) -> float | None:
    """Smallest commanded step, in ticks, that moves joint j. None if none did.

    The joint is re-settled at the base pose before every probe and always
    approached from the SAME side, so each probe measures lost motion from a
    fresh reversal rather than riding the previous probe's slack.
    """
    lo, hi = C.TICK_LO[j], C.TICK_HI[j]

    def moves(d) -> bool | None:
        # Settle from the opposite side first, so the gear teeth are loaded
        # against the far flank and the probe has to cross the full backlash.
        pre = base_ticks.copy()
        pre[j] = np.clip(base_ticks[j] - direction * 60, lo, hi)
        goto(bus, pre, settle=SETTLE_S)
        goto(bus, base_ticks, settle=SETTLE_S)
        start = read_ticks(bus)[j]
        step = base_ticks.copy()
        step[j] = np.clip(base_ticks[j] + direction * d, lo, hi)
        if abs(step[j] - base_ticks[j]) < d - 0.5:
            return None                       # ran into the travel limit
        goto(bus, step, settle=SETTLE_S)
        return abs(read_ticks(bus)[j] - start) > MOVE_THRESH_TICKS

    # Bisection, not a linear scan: "moves" is monotone in d, and a linear scan
    # over 11 sizes costs ~13 min per joint (77 min for the arm) where bisection
    # costs ~4. Check the largest probe first so a joint that never moves fails
    # in one step instead of eleven.
    top = moves(PROBE_TICKS[-1])
    if top is None:
        return None
    if not top:
        return None
    guess, lo_i, hi_i = None, 0, len(PROBE_TICKS) - 1
    while lo_i <= hi_i:
        mid = (lo_i + hi_i) // 2
        m = moves(PROBE_TICKS[mid])
        if m is None:
            return None
        if m:
            guess, hi_i = PROBE_TICKS[mid], mid - 1
        else:
            lo_i = mid + 1
    return float(guess) if guess is not None else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--joint", default=None, help="one joint (default: all six)")
    p.add_argument("--out", default="backlash.json")
    p.add_argument("--yes", action="store_true")
    a = p.parse_args()

    names = [a.joint] if a.joint else list(C.NAMES)
    for n in names:
        if n not in C.NAMES:
            sys.exit(f"unknown joint {n}; expected one of {list(C.NAMES)}")

    zero = (C.TICK_LO + C.TICK_HI) / 2.0
    bus = build_bus(a.port)
    print("Connected. Moving to the zero pose...")
    goto(bus, zero, settle=2.5)
    if not a.yes:
        input("Workspace clear? Motions are under 3 degrees. Press Enter...")

    results = {}
    for n in names:
        j = C.NAMES.index(n)
        span = C.TICK_HI[j] - C.TICK_LO[j]
        # Three poses across the travel: backlash varies with gear engagement,
        # and a gravity-loaded joint differs between a supported and a hanging
        # configuration.
        poses = [zero.copy() for _ in range(3)]
        poses[0][j] = C.TICK_LO[j] + 0.30 * span
        poses[1][j] = C.TICK_LO[j] + 0.50 * span
        poses[2][j] = C.TICK_LO[j] + 0.70 * span

        found, failed = [], 0
        print(f"\n--- {n} ---")
        for pi, base in enumerate(poses):
            for direction in (+1, -1):
                for _ in range(REPEATS):
                    d = probe(bus, base, j, direction)
                    if d is None:
                        failed += 1
                    else:
                        found.append(d)
                if found:
                    print(f"  pose {pi} dir {direction:+d}: "
                          f"{[int(x) for x in found[-REPEATS:]]} ticks")
        if not found:
            print(f"  {n}: NEVER MOVED up to {PROBE_TICKS[-1]} ticks -- "
                  f"check the joint is powered and not jammed")
            results[n] = dict(usable=False)
            continue

        arr = np.array(found)
        med_ticks = float(np.median(arr))
        rad = med_ticks * C.TICK2RAD
        results[n] = dict(usable=True, median_ticks=med_ticks,
                          backlash_rad=rad, ticks=arr.tolist(),
                          no_move_probes=failed)
        print(f"  median {med_ticks:.1f} ticks = {rad:.4f} rad "
              f"({np.degrees(rad):.2f} deg)   spread {arr.min():.0f}-{arr.max():.0f}")
        goto(bus, zero, settle=1.5)

    goto(bus, zero, settle=2.0)
    bus.disconnect()

    usable = {n: r for n, r in results.items() if r.get("usable")}
    if usable:
        vals = np.array([r["backlash_rad"] for r in usable.values()])
        # lift_env applies ONE scalar to all six joints, so the aggregate is
        # what actually gets consumed. The per-joint numbers are kept in the
        # json because a joint far above the median is worth knowing about --
        # the gripper and wrist drive the grasp.
        print(f"\n{'joint':14}{'ticks':>8}{'rad':>9}{'deg':>8}")
        for n, r in usable.items():
            print(f"{n:14}{r['median_ticks']:8.1f}{r['backlash_rad']:9.4f}"
                  f"{np.degrees(r['backlash_rad']):8.2f}")
        agg = float(np.median(vals))
        results["suggested_backlash_rad"] = agg
        print(f"\n  DRConfig.backlash_rad = {agg:.4f}   (currently 0.010)")
        print(f"  that is {agg / 0.08 * 100:.0f}% of a full-scale action "
              f"(max_delta_rad = 0.08)")
        if agg > 0.015:
            print("  Larger than the guess: more of the policy's fine positioning")
            print("  is dead on hardware than training assumed. Worth re-running")
            print("  `mid`/`full` with the measured value rather than patching it")
            print("  in at deploy time.")

    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
