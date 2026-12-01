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

The shared bus connection is in so101_lift/deployment/servos.py.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.hardware_setup.common import FOLLOWER_RANGES, JOINT_ORDER, LEADER_RANGES, midpoints, wait_for_settle
from so101_lift.deployment.servos import build_bus


# --- Candidate range sets ------------------------------------------------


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


# Conservative move speed/behavior: we just send a Goal_Position and let
# the servo run at its default speed. If your FeetechMotorsBus exposes a
# way to set profile velocity/acceleration first, do that here to slow
# the first test move down.


def move_to(bus, targets: dict, label: str):
    print(f"\nMoving to '{label}' zero pose:")
    for name in JOINT_ORDER:
        print(f"  {name:<14}-> {targets[name]}")
    bus.sync_write("Goal_Position", targets, normalize=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--role", choices=["follower", "leader"], default="follower")
    parser.add_argument("--set", choices=["both", "factory", "measured"], default="both")
    args = parser.parse_args()

    factory_ranges = FOLLOWER_RANGES if args.role == "follower" else LEADER_RANGES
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
