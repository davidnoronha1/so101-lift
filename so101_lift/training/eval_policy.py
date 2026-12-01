#!/usr/bin/env python3
"""Evaluate a trained checkpoint and optionally record video.

The number worth looking at is the gap between --obs privileged and --obs aruco
on the same checkpoint: that is the cost of the perception layer, measured
without touching hardware. A large gap means the policy is leaning on cube
position precision the real estimator cannot deliver.

    MUJOCO_GL=egl python -m so101_lift.training.eval_policy --ckpt runs/full/best_model.zip --episodes 100
    MUJOCO_GL=egl python -m so101_lift.training.eval_policy --ckpt runs/vision/final.zip --obs aruco --video out.mp4
"""
from __future__ import annotations

import argparse

import numpy as np
from stable_baselines3 import SAC

from so101_lift.sim.config import DRConfig, TaskConfig
from so101_lift.sim.lift_env import SO101LiftEnv


def evaluate(ckpt, obs_source, episodes, dr, seed0=10_000, video=None, fps=20):
    cfg = TaskConfig()
    cfg.obs_source = obs_source
    if not dr:
        cfg.dr = DRConfig(enabled=False)
    env = SO101LiftEnv(cfg, render_mode="rgb_array" if video else None)
    model = SAC.load(ckpt, device="auto")

    lift = grasp = detect = 0
    returns, steps, heights, latch_err = [], [], [], []
    frames = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed0 + ep)
        detect += info["detect_ok"]
        if obs_source == "aruco" and info["detect_ok"]:
            latch_err.append(np.linalg.norm(env._cube_est - env._cube_pos()))
        total, g, h, t = 0.0, 0.0, 0.0, 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            total += r
            t += 1
            g = max(g, info["grasped"])
            h = max(h, info["height"])
            if video is not None and len(frames) < episodes * env.max_steps:
                frames.append(env.render())
            if term or trunc:
                break
        lift += info["is_success"] > 0.5
        grasp += g > 0.5
        returns.append(total)
        steps.append(t)
        heights.append(h)

    if video is not None and frames:
        try:
            import imageio
            imageio.mimsave(video, frames, fps=fps)
            print(f"wrote {video} ({len(frames)} frames)")
        except ImportError:
            print("imageio not available; skipping video")
    env.close()

    return {
        "lift_rate": lift / episodes,
        "grasp_rate": grasp / episodes,
        "detect_rate": detect / episodes,
        "return_mean": float(np.mean(returns)),
        "ep_len_mean": float(np.mean(steps)),
        "max_height_mean": float(np.mean(heights)),
        "latch_err_median_mm": float(np.median(latch_err) * 1000) if latch_err else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--obs", default="both", choices=["privileged", "aruco", "both"])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--dr", action="store_true")
    p.add_argument("--video", default=None, help="write an mp4 (single obs mode only)")
    a = p.parse_args()

    sources = ["privileged", "aruco"] if a.obs == "both" else [a.obs]
    out = {}
    for s in sources:
        out[s] = evaluate(a.ckpt, s, a.episodes, a.dr,
                          video=a.video if len(sources) == 1 else None)
        print(f"\n== {s} ==  ({a.episodes} episodes, DR={'on' if a.dr else 'off'})")
        for k, v in out[s].items():
            if v is None:
                continue
            print(f"  {k:22s} {v:.3f}" if isinstance(v, float) else f"  {k:22s} {v}")

    if len(out) == 2:
        gap = out["privileged"]["lift_rate"] - out["aruco"]["lift_rate"]
        print(f"\nperception cost: {gap*100:+.1f} pp lift rate "
              f"({out['privileged']['lift_rate']:.0%} -> {out['aruco']['lift_rate']:.0%})")


if __name__ == "__main__":
    main()
