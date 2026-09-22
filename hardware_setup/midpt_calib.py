#!/usr/bin/env python3
"""
verify_midpoint_calibration.py

Step 1.3 helper: checks whether the custom SO-101 arm's factory tick ranges are
centered the way the sim assumes.

What it does:
  1. Connects directly to the Feetech bus (bypasses the custom robot class,
     so it works even if the custom_arm_follower_v1/leader_v1 class names or
     internals differ from what's guessed here).
  2. Repeatedly reads RAW present-position ticks (normalize=False) for all
     6 joints, live, so you can watch values update as you move the arm
     by hand toward the sim's "zero pose" (arm roughly straight/centered,
     gripper mid-open).
  3. For each joint, compares the raw tick reading to the factory
     midpoint (lo+hi)/2 and reports the offset in ticks and as a
     percentage of that joint's total range.
  4. Flags any joint whose offset exceeds a threshold (default 5% of
     range) — those need a per-joint offset correction in the sim<->real
     mapping before you trust anything trained downstream.

Usage:
    python verify_midpoint_calibration.py --port /dev/tty.usbmodemXXXX --role follower
    python verify_midpoint_calibration.py --port /dev/tty.usbmodemXXXX --role leader --live

Requires: lerobot installed (for Motor/MotorNormMode/FeetechMotorsBus).
NOTE: FeetechMotorsBus's exact constructor signature has moved around
across lerobot versions. If instantiation fails, check
`lerobot/motors/feetech/feetech.py` in your installed version and adjust
the `build_bus()` function below accordingly — the read/compare logic
after that point does not need to change.
"""

import argparse
import sys
import time

try:
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
except ImportError as e:
    print(f"Could not import lerobot motor classes: {e}")
    print("Make sure lerobot is installed and importable in this environment.")
    sys.exit(1)


# --- Factory tick ranges from hardware notes ---------------------------

FOLLOWER_RANGES = {
    "arm_base":     (1200, 2890),
    "arm_shoulder": (286, 2648),
    "arm_bicep":    (1786, 3994),
    "arm_elbow":    (129, 2420),
    "arm_wrist":    (103, 3940),
    "arm_gripper":  (1900, 3510),
}

LEADER_RANGES = {**FOLLOWER_RANGES, "arm_gripper": (2050, 3510)}

# Motor IDs (same for both arms per hardware notes)
MOTOR_IDS = {
    "arm_base": 11,
    "arm_shoulder": 12,
    "arm_bicep": 13,
    "arm_elbow": 14,
    "arm_wrist": 15,
    "arm_gripper": 16,
}

OFFSET_WARN_THRESHOLD_PCT = 5.0  # flag joints off by more than this


def build_bus(port: str):
    """Build a raw Feetech bus for the 6 arm joints, normalization off."""
    motors = {
        name: Motor(motor_id, "sts3215", MotorNormMode.RANGE_0_100)
        for name, motor_id in MOTOR_IDS.items()
    }
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def read_raw_ticks(bus) -> dict:
    """Read raw (non-normalized) present-position ticks for all joints."""
    return bus.sync_read("Present_Position", normalize=False)


def report(raw_ticks: dict, ranges: dict):
    """Print a table comparing raw ticks to factory midpoints."""
    print(f"\n{'joint':<14}{'raw':>8}{'mid':>8}{'offset':>10}{'offset%':>10}  flag")
    print("-" * 62)
    flagged = []
    for name, raw in raw_ticks.items():
        if name not in ranges:
            continue
        lo, hi = ranges[name]
        mid = (lo + hi) / 2.0
        span = hi - lo
        offset = raw - mid
        offset_pct = (offset / span) * 100.0 if span else 0.0
        flag = ""
        if abs(offset_pct) > OFFSET_WARN_THRESHOLD_PCT:
            flag = "<-- CHECK THIS JOINT"
            flagged.append(name)
        print(f"{name:<14}{raw:>8.0f}{mid:>8.0f}{offset:>+10.0f}{offset_pct:>+9.1f}%  {flag}")
    print("-" * 62)
    if flagged:
        print(f"Joints exceeding {OFFSET_WARN_THRESHOLD_PCT}% offset: {', '.join(flagged)}")
        print("-> Add a per-joint offset correction in your sim<->real mapping")
        print("   (see radians_to_ticks/ticks_to_radians in so101_mapping.py)")
        print("   rather than assuming the factory range is centered.")
    else:
        print("All joints within threshold. Midpoint assumption looks OK.")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Serial port for the arm, e.g. /dev/tty.usbmodemXXXX")
    parser.add_argument("--role", choices=["follower", "leader"], default="follower")
    parser.add_argument("--live", action="store_true",
                         help="Continuously poll and print (Ctrl+C to stop) instead of a single snapshot.")
    parser.add_argument("--rate", type=float, default=2.0, help="Polls per second in --live mode")
    args = parser.parse_args()

    ranges = FOLLOWER_RANGES if args.role == "follower" else LEADER_RANGES

    print(f"Connecting to {args.role} arm on {args.port} ...")
    bus = build_bus(args.port)
    print("Connected.\n")

    if not args.live:
        input("Move the arm BY HAND to the sim's zero pose "
              "(arm visually straight/centered, gripper mid-open), then press Enter...")
        raw = read_raw_ticks(bus)
        report(raw, ranges)
    else:
        print("Live mode: move the arm slowly toward the zero pose and watch the "
              "offset columns converge toward 0. Ctrl+C to stop.\n")
        try:
            while True:
                raw = read_raw_ticks(bus)
                report(raw, ranges)
                time.sleep(1.0 / args.rate)
        except KeyboardInterrupt:
            print("\nStopped.")

    bus.disconnect()


if __name__ == "__main__":
    main()
