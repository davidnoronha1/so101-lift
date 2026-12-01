#!/usr/bin/env python3
"""
rangetest.py

Sweeps each custom SO-101 arm actuator through its full factory tick range, one
joint at a time, using the ranges from the hardware notes (docs/HARDWARE.md).
All other joints are parked at their factory midpoint while the joint
under test sweeps min -> max -> min, so you can visually confirm each
joint's real range of motion matches the documented factory range.

Usage:
    python scripts/hardware_setup/rangetest.py --port /dev/tty.usbmodemXXXX --role follower
    python scripts/hardware_setup/rangetest.py --port /dev/tty.usbmodemXXXX --role leader --joint arm_wrist
    python scripts/hardware_setup/rangetest.py --port /dev/tty.usbmodemXXXX --role follower --steps 20 --cycles 2

SAFETY: the arm will move on its own when this runs. Clear the workspace
before starting; you'll be prompted to confirm before each joint sweep.

Requires: lerobot installed (for Motor/MotorNormMode/FeetechMotorsBus).
The shared bus connection is in so101_lift/deployment/servos.py.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.hardware_setup.common import FOLLOWER_RANGES, JOINT_ORDER, LEADER_RANGES, MOTOR_IDS, midpoints, wait_for_settle
from so101_lift.deployment.servos import build_bus


def move_to(bus, targets: dict):
    bus.sync_write("Goal_Position", targets, normalize=False)


def sweep_waypoints(lo: int, hi: int, steps: int) -> list:
    """min -> max -> min, evenly spaced."""
    up = [round(lo + (hi - lo) * i / steps) for i in range(steps + 1)]
    down = [round(hi - (hi - lo) * i / steps) for i in range(steps + 1)]
    return up + down[1:]


def sweep_joint(bus, name: str, ranges: dict, park: dict, steps: int, delay: float, cycles: int):
    lo, hi = ranges[name]
    print(f"\n=== Sweeping {name} (motor {MOTOR_IDS[name]}): {lo} -> {hi} -> {lo} ===")

    park_targets = dict(park)
    park_targets[name] = round((lo + hi) / 2.0)
    move_to(bus, park_targets)
    wait_for_settle(bus, park_targets)

    waypoints = sweep_waypoints(lo, hi, steps)
    for cycle in range(cycles):
        if cycles > 1:
            print(f"  cycle {cycle + 1}/{cycles}")
        for pos in waypoints:
            move_to(bus, {name: pos})
            print(f"\r  {name} -> {pos}", end="", flush=True)
            time.sleep(delay)
    print()

    # return joint to its own midpoint before moving on
    move_to(bus, {name: round((lo + hi) / 2.0)})
    wait_for_settle(bus, {name: round((lo + hi) / 2.0)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Serial port for the arm, e.g. /dev/tty.usbmodemXXXX")
    parser.add_argument("--role", choices=["follower", "leader"], default="follower")
    parser.add_argument("--joint", choices=JOINT_ORDER, default=None,
                         help="Sweep only this joint instead of all six")
    parser.add_argument("--steps", type=int, default=15, help="Waypoints per half-sweep (min->max)")
    parser.add_argument("--delay", type=float, default=0.15, help="Seconds between waypoints")
    parser.add_argument("--cycles", type=int, default=1, help="Number of min->max->min cycles per joint")
    parser.add_argument("--yes", action="store_true", help="Skip the confirmation prompt before each joint")
    args = parser.parse_args()

    ranges = FOLLOWER_RANGES if args.role == "follower" else LEADER_RANGES
    joints = [args.joint] if args.joint else JOINT_ORDER

    print(f"Connecting to {args.role} arm on {args.port} ...")
    bus = build_bus(args.port)
    print("Connected.")

    park = midpoints(ranges)
    print("\nParking all joints at factory midpoint...")
    move_to(bus, park)
    wait_for_settle(bus, park)

    input("\nWORKSPACE CLEAR? Arm will move automatically. Press Enter to begin sweep...")

    try:
        for name in joints:
            if not args.yes:
                input(f"Press Enter to sweep {name} (Ctrl+C to abort)...")
            sweep_joint(bus, name, ranges, park, args.steps, args.delay, args.cycles)
    except KeyboardInterrupt:
        print("\n\nAborted by user.")

    print("\nReturning all joints to factory midpoint...")
    move_to(bus, park)
    wait_for_settle(bus, park)

    print("Done.")
    bus.disconnect()


if __name__ == "__main__":
    main()
