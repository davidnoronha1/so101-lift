#!/usr/bin/env python3
"""
rangetest.py

Sweeps each custom SO-101 arm actuator through its full factory tick range, one
joint at a time, using the ranges from the hardware notes (hardware_setup/NOTES.md).
All other joints are parked at their factory midpoint while the joint
under test sweeps min -> max -> min, so you can visually confirm each
joint's real range of motion matches the documented factory range.

Usage:
    python rangetest.py --port /dev/tty.usbmodemXXXX --role follower
    python rangetest.py --port /dev/tty.usbmodemXXXX --role leader --joint arm_wrist
    python rangetest.py --port /dev/tty.usbmodemXXXX --role follower --steps 20 --cycles 2

SAFETY: the arm will move on its own when this runs. Clear the workspace
before starting; you'll be prompted to confirm before each joint sweep.

Requires: lerobot installed (for Motor/MotorNormMode/FeetechMotorsBus).
NOTE: FeetechMotorsBus's constructor signature can differ across lerobot
versions -- if build_bus() fails to connect, check
`lerobot/motors/feetech/feetech.py` in your installed version and adjust
that function; the sweep logic doesn't depend on it.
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


# --- Factory tick ranges from hardware_setup/NOTES.md ----------------------------------

FOLLOWER_RANGES = {
    "arm_base":     (1200, 2890),
    "arm_shoulder": (286, 2648),
    "arm_bicep":    (1786, 3994),
    "arm_elbow":    (129, 2420),
    "arm_wrist":    (103, 3940),
    "arm_gripper":  (1900, 3510),
}

LEADER_RANGES = {**FOLLOWER_RANGES, "arm_gripper": (2050, 3510)}

MOTOR_IDS = {
    "arm_base": 11,
    "arm_shoulder": 12,
    "arm_bicep": 13,
    "arm_elbow": 14,
    "arm_wrist": 15,
    "arm_gripper": 16,
}

JOINT_ORDER = list(MOTOR_IDS.keys())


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


def read_raw(bus) -> dict:
    return bus.sync_read("Present_Position", normalize=False)


def move_to(bus, targets: dict):
    bus.sync_write("Goal_Position", targets, normalize=False)


def wait_for_settle(bus, targets: dict, timeout=5.0, tol=15):
    start = time.time()
    while time.time() - start < timeout:
        raw = read_raw(bus)
        if all(abs(raw.get(name, 1e9) - t) <= tol for name, t in targets.items()):
            return True
        time.sleep(0.1)
    return False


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
