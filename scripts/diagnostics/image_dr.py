"""Compare detection, pose error, and reset time with image randomization on and off."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift.sim.config import TaskConfig
from so101_lift.sim.lift_env import SO101LiftEnv


def measure(image_dr, episodes, seed):
    cfg = TaskConfig(obs_source="aruco")
    cfg.dr.image_dr = image_dr
    cfg.dr.obs_cube_noise_m = 0.0
    env = SO101LiftEnv(cfg)
    errors = []
    failed_augmentations = []
    start = time.perf_counter()
    try:
        for offset in range(episodes):
            _, info = env.reset(seed=seed + offset)
            if info["detect_ok"]:
                errors.append(env._cube_est - env._cube_pos())
            elif env._img_aug:
                failed_augmentations.append(dict(env._img_aug))
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000 / episodes
        env.close()
    return np.asarray(errors).reshape(-1, 3) * 1000, elapsed_ms, failed_augmentations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=5000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    measurements = []
    for enabled in (False, True):
        errors, elapsed, failures = measure(enabled, args.episodes, args.seed)
        measurements.append((len(errors) / args.episodes, elapsed))
        print(f"Image DR {'on' if enabled else 'off'} · "
              f"{len(errors)}/{args.episodes} detected · {elapsed:.2f} ms/reset")
        if errors.size:
            print(f"  XYZ bias (mm): {errors.mean(axis=0).round(2)}")
            print(f"  XYZ std (mm):  {errors.std(axis=0).round(2)}")
            distances = np.linalg.norm(errors, axis=1)
            print(f"  Position error (mm): mean {distances.mean():.2f}, "
                  f"p95 {np.percentile(distances, 95):.2f}")

        if failures:
            means = {key: np.mean([sample[key] for sample in failures])
                     for key in failures[0]}
            print("  Mean augmentation on misses:", means)
    (rate_off, ms_off), (rate_on, ms_on) = measurements
    print(f"Image DR change: {(rate_on - rate_off) * 100:+.1f} pp detection, "
          f"{ms_on - ms_off:+.2f} ms/reset")


if __name__ == "__main__":
    main()
