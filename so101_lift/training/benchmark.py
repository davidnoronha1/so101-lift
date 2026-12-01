"""Reproduce the shipped PPO policy's held-lift benchmark in MuJoCo."""
from __future__ import annotations

import argparse
import logging

import mujoco
import numpy as np

from so101_lift.sim.config import DRConfig
from so101_lift.sim.lift_env import SO101LiftEnv

from .policy import load_policy
from .stages import make_cfg

DEFAULT_CHECKPOINT = "runs/CB_pixlift_from_scratch/best_model.zip"
YAW_SAMPLES = 6


def benchmark(checkpoint, lift_height):
    """Score six yaw angles at each position on the 5×5 spawn grid."""
    cfg = make_cfg("easy")
    cfg.grasp_only = False
    cfg.floor_clamp = True
    cfg.use_deploy_limits = True
    cfg.dr = DRConfig(enabled=False)
    cfg.base_riser_m = 0.015
    cfg.zero_load = True
    cfg.max_delta_rad = 0.03
    cfg.spawn_radius = (0.18, 0.27)
    cfg.lift_height = lift_height

    model, normalize = load_policy(checkpoint, "auto", logging.getLogger(__name__))
    env = SO101LiftEnv(cfg)
    min_radius, max_radius = cfg.spawn_radius
    radii = np.linspace(min_radius + 0.005, max_radius - 0.005, 5)
    angles = np.linspace(*cfg.spawn_angle, 5)
    cube_z = cfg.cube_half + 1e-4 - cfg.base_riser_m
    successes, heights, yaw_errors = [], [], []
    print("Radius (m) by angle (deg)")
    print("        " + "".join(f"{np.degrees(angle):+6.0f}" for angle in angles))
    try:
        for radius in radii:
            row = []
            for angle in angles:
                cell = []
                for sample in range(YAW_SAMPLES):
                    env.reset(seed=1000 + sample)
                    yaw = sample * 2 * np.pi / YAW_SAMPLES - np.pi
                    start = env.cube_qadr
                    env.data.qpos[start:start + 7] = [
                        radius * np.cos(angle), radius * np.sin(angle), cube_z,
                        np.cos(yaw / 2), 0, 0, np.sin(yaw / 2),
                    ]
                    mujoco.mj_forward(env.model, env.data)
                    # Pin the privileged estimate to the benchmark pose after reset.
                    env._cube_est = env._cube_pos()
                    env._cube_yaw_est = env._cube_yaw_true()
                    obs = env._obs()
                    while True:
                        action, _ = model.predict(normalize(obs), deterministic=True)
                        obs, _, terminated, truncated, info = env.step(action)
                        if terminated or truncated:
                            break
                    cell.append(info["is_success"] > 0.5)
                    heights.append(env._cube_pos()[2] - env._obj_z0)
                    if info["grasped"] > 0.5:
                        yaw_errors.append(info["yaw_err_deg"])
                successes.extend(cell)
                row.append(np.mean(cell))
            print(f"  {radius:.3f} " + "".join(f"{rate:6.2f}" for rate in row))
    finally:
        env.close()

    print(f"Held-lift success: {np.mean(successes):.1%} ({sum(successes)}/{len(successes)})")
    print(f"Mean terminal lift: {np.mean(heights) * 1000:.1f} mm (target {lift_height * 1000:.0f} mm)")
    if yaw_errors:
        print(f"Mean yaw error in terminal grasps: {np.mean(yaw_errors):.1f} deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default=DEFAULT_CHECKPOINT, help="checkpoint scored with CB settings")
    parser.add_argument("--lift-height", type=float, default=0.08, help="success threshold in metres")
    args = parser.parse_args()
    if args.lift_height <= 0:
        parser.error("--lift-height must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    benchmark(args.ckpt, args.lift_height)


if __name__ == "__main__":
    main()
