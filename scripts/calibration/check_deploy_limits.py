#!/usr/bin/env python3
"""Verify deploy's collision guard and joint envelope against the MJCF (MuJoCo).

The deploy-20260821 jam was a SELF-COLLISION: the gripper (Moving_Jaw) folding
into the Upper_Arm as bicep climbed past ~2.04 -- never a table contact. A
per-joint range cannot express that, so deploy.py guards it at runtime with
deploy.would_collide() (self + table contacts via mj_forward). This script
exercises that guard:

    python scripts/calibration/check_deploy_limits.py --log logs/deploy/deploy-XXXX.log   # replay a run
    python scripts/calibration/check_deploy_limits.py                          # sweep the capped box

--log replays the logged q and reports the first colliding tick (what the guard
would have caught). The sweep walks the deploy_joint_limits() box and reports how
much of it self/table-collides -- i.e. how much the runtime guard is relied on.
No hardware, no servos.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys

import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift import so101_calib as C
from so101_lift.deployment.collision import would_collide  # the exact guard deploy.py runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=None, help="replay q from a deploy-*.log")
    p.add_argument("--grid", type=int, default=9,
                   help="samples per swept joint (shoulder x bicep x elbow x wrist)")
    a = p.parse_args()

    try:
        would_collide(np.array([-0.175, -1.57, 1.57, 1.57, -1.57, 1.4]))
    except ImportError:
        raise SystemExit("mujoco not importable here -- run on the bench venv, "
                         "e.g. /mnt/shared/DAVID/SO101/.venv/bin/python")

    if a.log:
        qs = [np.array(json.loads(l.split(" tick ", 1)[1])["q"])
              for l in open(a.log) if " tick " in l]
        hits = [t for t, q in enumerate(qs) if would_collide(q)]
        print(f"replayed {len(qs)} logged poses")
        if hits:
            q = qs[hits[0]]
            print(f"FIRST collision at tick {hits[0]}: "
                  f"shoulder={q[1]:+.2f} bicep={q[2]:+.2f} elbow={q[3]:+.2f} "
                  f"wrist={q[4]:+.2f}")
            print(f"{len(hits)} of {len(qs)} poses collide -- the runtime guard "
                  f"would have trimmed these steps to the boundary.")
        else:
            print("no colliding poses -- this run stayed collision-free.")
        return

    # Sweep the joints that drive self/table collision across the deploy box.
    dep = C.deploy_joint_limits()
    home = np.array([-0.175, -1.57, 1.57, 1.57, -1.57, 1.4])
    ax = {i: np.linspace(dep[i, 0], dep[i, 1], a.grid) for i in (1, 2, 3, 4)}
    n = bad = 0
    for sh, bi, el, wr in itertools.product(ax[1], ax[2], ax[3], ax[4]):
        q = home.copy(); q[1], q[2], q[3], q[4] = sh, bi, el, wr
        n += 1
        bad += would_collide(q)
    print(f"deploy_joint_limits box (shoulder x bicep x elbow x wrist), "
          f"{a.grid}^4 = {n} poses")
    print(f"  {bad} ({100*bad/n:.0f}%) self/table-collide -> handled by the "
          f"runtime guard, NOT by the joint caps")
    print(f"  home collides? {would_collide(home)} (must be False)")
    print("The envelope keeps the arm in the working region; would_collide() is "
          "what makes any residual colliding pose unreachable on hardware.")


if __name__ == "__main__":
    main()
