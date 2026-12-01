#!/usr/bin/env python3
"""Read the arm's current joint angles and compare to the sim home pose.

Manually pose the arm to look like home_overview.png, then run this to see
whether commanding the sim home would actually reproduce that pose -- i.e.
whether ticks_to_rad's zero offsets match sim. A big per-joint gap (~pi, or a
sign flip) means a calibration offset that would also break the policy's actions.

    python scripts/diagnostics/read_pose.py --port /dev/ttyACM0
"""
import argparse
import sys
import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift import so101_calib as C
from so101_lift.deployment.servos import build_bus, read_rad

HOME = np.array([-0.175, -1.57, 1.57, 1.57, -1.57, 1.4])   # lift_env.py:407

p = argparse.ArgumentParser()
p.add_argument("--port", default="/dev/ttyACM0")
a = p.parse_args()

bus = build_bus(a.port)
q = read_rad(bus)
bus.disconnect()

print(f"{'joint':14s} {'present':>9s} {'home':>9s} {'diff(rad)':>10s} {'diff(deg)':>10s}")
for n, cur, hm in zip(C.NAMES, q, HOME):
    d = cur - hm
    flag = "  <-- OFF" if abs(d) > 0.35 else ""
    print(f"{n:14s} {cur:9.3f} {hm:9.3f} {d:10.3f} {np.degrees(d):10.1f}{flag}")
print(f"\nmax |diff| = {np.max(np.abs(q - HOME)):.3f} rad "
      f"({np.degrees(np.max(np.abs(q - HOME))):.1f} deg)")
print("Within ~0.2 rad (11 deg) per joint = your hand placement is close; "
      "commanding home will snap it exactly. A joint off by ~pi or with the "
      "wrong sign = a zero-offset/sign mismatch to fix before deploying.")
