"""Score a fixed checkpoint under a training stage and optional DR ablations."""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift.sim.config import DRConfig
from so101_lift.sim.lift_env import SO101LiftEnv
from so101_lift.training.policy import load_policy
from so101_lift.training.stages import DR_ABLATIONS, STAGES, make_cfg

MID_SWEEP = ("none", "all_off", "delay", "obs_joint", "obs_cube",
             "friction", "backlash", "kpkv", "damping")


def score(model, normalize, stage, ablation, episodes, disable_dr):
    cfg = make_cfg(stage)
    cfg.reward.align_floor = 0.85
    if disable_dr:
        cfg.dr = DRConfig(enabled=False)
    DR_ABLATIONS[ablation](cfg.dr)

    env = SO101LiftEnv(cfg)
    grasps = lifts = 0
    returns = []
    try:
        for seed in range(5000, 5000 + episodes):
            obs, _ = env.reset(seed=seed)
            grasped = lifted = False
            episode_return = 0.0
            for _ in range(env.max_steps):
                action, _ = model.predict(normalize(obs), deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_return += reward
                grasped |= info["grasped"] > 0.5
                lifted |= info["is_success"] > 0.5
                if terminated or truncated:
                    break
            grasps += grasped
            lifts += lifted
            returns.append(episode_return)
    finally:
        env.close()
    print(f"{stage:6s} {ablation:10s} grasp {grasps}/{episodes} "
          f"lift {lifts}/{episodes} return {np.mean(returns):+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--stage", choices=STAGES, default="mid")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--vecnormalize", default="auto")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-dr", action="store_true")
    group.add_argument("--ablate", choices=sorted(DR_ABLATIONS), action="append")
    group.add_argument("--sweep", action="store_true", help="run the original mid-stage ablations")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    model, normalize = load_policy(args.checkpoint, args.vecnormalize, logging.getLogger(__name__))
    ablations = MID_SWEEP if args.sweep else (args.ablate or ["none"])
    for ablation in ablations:
        score(model, normalize, args.stage, ablation, args.episodes, args.no_dr)


if __name__ == "__main__":
    main()
