#!/usr/bin/env python3
"""
go_to_zero_candidates.py

Moves the custom SO-101 arm to its "sim zero pose" (arm visually straight/centered,
gripper mid-open) twice in a row — once using the midpoint of the
ORIGINAL factory ranges from the hardware notes, once using the midpoint
of the MEASURED constrained ranges from the ROM sweep — so you can watch
both and judge which one actually lands the arm in the pose your SO-101
sim considers zero.

Commands raw ticks directly (normalize=False, Goal_Position) using each
range set's (lo+hi)/2 per joint — this bypasses normalization entirely so
there's no ambiguity about which range is "active."

Usage:
    python go_to_zero_candidates.py --port /dev/tty.usbmodemXXXX --role follower
    python go_to_zero_candidates.py --port /dev/tty.usbmodemXXXX --role follower --set factory
    python go_to_zero_candidates.py --port /dev/tty.usbmodemXXXX --role follower --set measured

SAFETY: the arm will move on its own when this runs. Clear the workspace,
keep a hand near a stop/disconnect, and consider testing one joint's
range at a time on the real hardware before running the full 6-joint
move if you haven't sent Goal_Position commands to this arm before.

NOTE: FeetechMotorsBus's constructor signature can differ across lerobot
versions — if build_bus() fails, check `lerobot/motors/feetech/feetech.py`
in your installed version and adjust that function only.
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


# --- Candidate range sets ------------------------------------------------

# Original factory ranges from the hardware notes (follower)
FACTORY_FOLLOWER_RANGES = {
    "arm_base":     (1200, 2890),
    "arm_shoulder": (286, 2648),
    "arm_bicep":    (1786, 3994),
    "arm_elbow":    (129, 2420),
    "arm_wrist":    (103, 3940),
    "arm_gripper":  (1900, 3510),
}
FACTORY_LEADER_RANGES = {**FACTORY_FOLLOWER_RANGES, "arm_gripper": (2050, 3510)}

# Measured constrained (leader/follower intersection) ranges, WITH the 3%
# safety margin already applied (matches so101_mapping.py JOINT_RANGES)
MEASURED_RANGES = {
    "arm_base":     (863, 3305),
    "arm_shoulder": (304, 2060),
    "arm_bicep":    (2214, 3672),
    "arm_elbow":    (519, 2264),
    "arm_wrist":    (1218, 3337),
    "arm_gripper":  (2039, 2936),
}

MOTOR_IDS = {
    "arm_base": 11,
    "arm_shoulder": 12,
    "arm_bicep": 13,
    "arm_elbow": 14,
    "arm_wrist": 15,
    "arm_gripper": 16,
}
JOINT_ORDER = list(MOTOR_IDS.keys())

# Conservative move speed/behavior: we just send a Goal_Position and let
# the servo run at its default speed. If your FeetechMotorsBus exposes a
# way to set profile velocity/acceleration first, do that here to slow
# the first test move down.


def build_bus(port: str):
    motors = {
        name: Motor(motor_id, "sts3215", MotorNormMode.RANGE_0_100)
        for name, motor_id in MOTOR_IDS.items()
    }
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def midpoints(ranges: dict) -> dict:
    return {name: round((lo + hi) / 2.0) for name, (lo, hi) in ranges.items()}


def move_to(bus, targets: dict, label: str):
    print(f"\nMoving to '{label}' zero pose:")
    for name in JOINT_ORDER:
        print(f"  {name:<14}-> {targets[name]}")
    bus.sync_write("Goal_Position", targets, normalize=False)


def read_raw(bus) -> dict:
    return bus.sync_read("Present_Position", normalize=False)


def wait_for_settle(bus, targets: dict, timeout=5.0, tol=15):
    """Poll until present position is close to target or timeout elapses."""
    start = time.time()
    while time.time() - start < timeout:
        raw = read_raw(bus)
        if all(abs(raw.get(name, 1e9) - t) <= tol for name, t in targets.items()):
            return True
        time.sleep(0.1)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--role", choices=["follower", "leader"], default="follower")
    parser.add_argument("--set", choices=["both", "factory", "measured"], default="both")
    args = parser.parse_args()

    factory_ranges = FACTORY_FOLLOWER_RANGES if args.role == "follower" else FACTORY_LEADER_RANGES
    factory_targets = midpoints(factory_ranges)
    measured_targets = midpoints(MEASURED_RANGES)

    print(f"Connecting to {args.role} arm on {args.port} ...")
    bus = build_bus(args.port)
    print("Connected.")

    input("\nWORKSPACE CLEAR? Arm will move automatically. Press Enter to continue...")

    if args.set in ("both", "factory"):
        move_to(bus, factory_targets, "FACTORY range")
        settled = wait_for_settle(bus, factory_targets)
        print("Settled." if settled else "Did not confirm settle within timeout (check manually).")
        input("Inspect the pose. Press Enter to continue...")

    if args.set == "both":
        input("Next: moving to the MEASURED-range zero pose. Press Enter...")

    if args.set in ("both", "measured"):
        move_to(bus, measured_targets, "MEASURED range")
        settled = wait_for_settle(bus, measured_targets)
        print("Settled." if settled else "Did not confirm settle within timeout (check manually).")
        input("Inspect the pose. Press Enter to finish...")

    print("\nDone. Whichever pose looked more centered/neutral to you is the more accurate range set —")
    print("use that one as JOINT_RANGES in so101_mapping.py going forward.")

    bus.disconnect()


if __name__ == "__main__":
    main()
