#!/usr/bin/env python3
"""Raise the STS3215 position P-gain on selected joints so they actually track to
the commanded Goal_Position.

WHY: every deploy showed a dead-consistent home residual -- arm_wrist -6.2deg,
arm_bicep -3.4deg -- while the other four joints landed within ~1deg. That is the
servo stopping SHORT of its commanded tick (rad_to_ticks/ticks_to_rad are exact
inverses, so a calibration-zero error would read back as 0, not -6.2). The follower
never sets P_Coefficient, so those servos run at the factory default, too low to
close the last few degrees against backlash/gravity. Raising P makes them track,
which stops the tilted gripper from driving the fixed jaw into the table (the
`plunge: world<->fixed_jaw` the collision guard kept freezing on).

P_Coefficient (reg 21) is EEPROM, so this persists across power cycles. Writing it
needs the EEPROM Lock cleared; we unlock -> write -> re-lock per motor and never
touch Torque_Enable, so THE ARM DOES NOT MOVE when this runs.

    # read current P on every joint, change nothing:
    python scripts/diagnostics/set_pgain.py --port /dev/ttyACM0
    # raise arm_bicep(13) + arm_wrist(15) to P=48 (default target):
    python scripts/diagnostics/set_pgain.py --port /dev/ttyACM0 --apply
    # custom joints / value:
    python scripts/diagnostics/set_pgain.py --port /dev/ttyACM0 --apply --joints arm_wrist --p 64

After applying, re-run deploy.py and check the `residual(deg)` line: arm_wrist /
arm_bicep should drop toward 0. If they still lag, step --p up (48 -> 64 -> 96);
if a joint buzzes/oscillates, step back down.
"""
import argparse
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift import so101_calib as C
from so101_lift.deployment.servos import build_bus

# The two joints that track short (see module docstring). Others are already fine.
DEFAULT_JOINTS = ["arm_bicep", "arm_wrist"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--apply", action="store_true",
                   help="actually write the new P (default: read-only report)")
    p.add_argument("--joints", nargs="+", default=DEFAULT_JOINTS,
                   help=f"joint names to change (default: {DEFAULT_JOINTS})")
    p.add_argument("--p", type=int, default=48,
                   help="target P_Coefficient (0-254; default 48; factory ~32)")
    a = p.parse_args()

    bus = build_bus(a.port)
    try:
        print("current P_Coefficient (reg 21) per joint:")
        cur = {n: int(bus.read("P_Coefficient", n)) for n in C.NAMES}
        for n in C.NAMES:
            tag = "  <- will change" if (a.apply and n in a.joints) else ""
            print(f"  {n:14s} id{dict(zip(C.NAMES, C.MOTOR_IDS))[n]:>3}  P={cur[n]:3d}{tag}")

        if not a.apply:
            print("\nread-only (no --apply). Re-run with --apply to write.")
            return

        if not (0 <= a.p <= 254):
            raise SystemExit(f"--p {a.p} out of range 0..254")
        print(f"\nwriting P={a.p} to: {', '.join(a.joints)} (EEPROM unlock -> write -> lock)")
        for n in a.joints:
            if n not in C.NAMES:
                raise SystemExit(f"unknown joint {n!r}; valid: {list(C.NAMES)}")
            bus.write("Lock", n, 0)            # unlock EEPROM (torque untouched)
            bus.write("P_Coefficient", n, a.p)
            bus.write("Lock", n, 1)            # re-lock
            back = int(bus.read("P_Coefficient", n))
            ok = "OK" if back == a.p else f"MISMATCH (read {back})"
            print(f"  {n:14s} P {cur[n]} -> {back}  {ok}")
        print("\ndone (arm did not move). Re-run deploy.py and check residual(deg).")
    finally:
        bus.disconnect()


if __name__ == "__main__":
    main()
