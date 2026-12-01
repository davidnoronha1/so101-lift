#!/usr/bin/env python3
"""
log_range_of_motion.py

Records raw (non-normalized) present-position ticks for all 6 arm joints
to a CSV while you manually move the arm through its full range of
motion. Also tracks running min/max per joint live, and writes a summary
comparing your measured min/max against the factory ranges from the
hardware notes when you stop.

Usage:
    python scripts/hardware_setup/log_range_of_motion.py --port /dev/tty.usbmodemXXXX --role follower --out rom_follower.csv

Move each joint through its full physical range (one at a time is easiest
to interpret, but moving them together is fine too) while this runs, then
Ctrl+C to stop. It will:
  - write every sample to <out>.csv (timestamp + raw ticks per joint)
  - write a summary to <out>_summary.csv (per-joint measured min/max vs
    factory min/max, and factory range coverage)

Requires: lerobot installed (for Motor/MotorNormMode/FeetechMotorsBus).
The shared bus connection is in so101_lift/deployment/servos.py.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.hardware_setup.common import FOLLOWER_RANGES, JOINT_ORDER, LEADER_RANGES, read_raw
from so101_lift.deployment.servos import build_bus


def write_summary(path: Path, measured_min: dict, measured_max: dict, factory_ranges: dict):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "joint", "measured_min", "measured_max", "measured_span",
            "factory_min", "factory_max", "factory_span",
            "min_delta", "max_delta", "coverage_pct",
        ])
        for name in JOINT_ORDER:
            if name not in measured_min:
                continue
            mmin, mmax = measured_min[name], measured_max[name]
            fmin, fmax = factory_ranges[name]
            mspan = mmax - mmin
            fspan = fmax - fmin
            coverage = (mspan / fspan * 100.0) if fspan else 0.0
            writer.writerow([
                name, mmin, mmax, mspan,
                fmin, fmax, fspan,
                mmin - fmin, mmax - fmax,
                round(coverage, 1),
            ])
    print(f"\nSummary written to {path}")


def print_summary(measured_min: dict, measured_max: dict, factory_ranges: dict):
    print(f"\n{'joint':<14}{'meas_min':>10}{'meas_max':>10}{'fact_min':>10}{'fact_max':>10}{'coverage':>10}")
    print("-" * 66)
    for name in JOINT_ORDER:
        if name not in measured_min:
            continue
        mmin, mmax = measured_min[name], measured_max[name]
        fmin, fmax = factory_ranges[name]
        fspan = fmax - fmin
        coverage = ((mmax - mmin) / fspan * 100.0) if fspan else 0.0
        note = ""
        if mmin < fmin or mmax > fmax:
            note = "  <-- measured range EXCEEDS factory range (check for overtravel)"
        elif coverage < 90:
            note = "  <-- didn't reach full factory range yet, keep moving this joint"
        print(f"{name:<14}{mmin:>10.0f}{mmax:>10.0f}{fmin:>10.0f}{fmax:>10.0f}{coverage:>9.1f}%{note}")
    print("-" * 66)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Serial port for the arm, e.g. /dev/tty.usbmodemXXXX")
    parser.add_argument("--role", choices=["follower", "leader"], default="follower")
    parser.add_argument("--out", default="rom_log.csv", help="Output CSV path for raw samples")
    parser.add_argument("--rate", type=float, default=10.0, help="Samples per second")
    args = parser.parse_args()

    factory_ranges = FOLLOWER_RANGES if args.role == "follower" else LEADER_RANGES

    out_path = Path(args.out)
    summary_path = out_path.with_name(out_path.stem + "_summary.csv")

    print(f"Connecting to {args.role} arm on {args.port} ...")
    bus = build_bus(args.port)
    print("Connected.")
    print(f"Logging raw ticks to {out_path} at {args.rate} Hz.")
    print("Slowly move each joint through its FULL range of motion "
          "(one joint at a time is easiest to interpret). Ctrl+C to stop.\n")

    measured_min, measured_max = {}, {}

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp"] + JOINT_ORDER)

        start = time.time()
        n_samples = 0
        try:
            while True:
                raw = read_raw(bus)
                ts = time.time() - start
                row = [f"{ts:.3f}"]
                for name in JOINT_ORDER:
                    val = raw.get(name)
                    row.append(val)
                    if val is not None:
                        measured_min[name] = min(measured_min.get(name, val), val)
                        measured_max[name] = max(measured_max.get(name, val), val)
                writer.writerow(row)
                n_samples += 1

                if n_samples % max(int(args.rate), 1) == 0:  # print roughly once/sec
                    print(f"\r{n_samples} samples logged ({ts:.0f}s)...", end="", flush=True)

                time.sleep(1.0 / args.rate)
        except KeyboardInterrupt:
            print(f"\n\nStopped after {n_samples} samples.")

    print_summary(measured_min, measured_max, factory_ranges)
    write_summary(summary_path, measured_min, measured_max, factory_ranges)

    bus.disconnect()


if __name__ == "__main__":
    main()
