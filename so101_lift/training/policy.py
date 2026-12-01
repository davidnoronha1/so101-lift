"""Load trained policies with their paired normalization statistics."""
from __future__ import annotations

import os
import sys

import numpy as np


def load_policy(ckpt, vecnormalize, log):
    """Return (model, obs_fn). SAC loads directly. PPO trains under VecNormalize,
    so its policy expects NORMALIZED observations -- feeding raw obs is not an
    error, it silently scales the input wrong and the arm behaves like a
    different, broken policy. Load the saved observation statistics
    and return a normalizer. SAC gets the identity."""
    import pickle

    from stable_baselines3 import PPO, SAC

    try:
        model = SAC.load(ckpt, device="cpu")
        log.info("policy: SAC (raw obs)")
        return model, (lambda o: o)
    except Exception:
        model = PPO.load(ckpt, device="cpu")

    if vecnormalize == "none":
        log.warning("policy: PPO with --vecnormalize none -- obs NOT normalized; "
                    "this is almost certainly wrong unless the policy trained "
                    "without VecNormalize")
        return model, (lambda o: o)
    if vecnormalize == "auto":
        # Prefer the stats PAIRED with best_model. The plain vecnormalize.pkl is
        # end-of-run; for a run that peaked early and decayed, deploying best_model
        # with those stats mis-scales the obs and the policy underperforms. The
        # training callback now writes best_vecnormalize.pkl alongside best_model.
        d = os.path.dirname(ckpt)
        paired = os.path.join(d, "best_vecnormalize.pkl")
        stats = (paired if os.path.basename(ckpt).startswith("best_model")
                 and os.path.exists(paired) else os.path.join(d, "vecnormalize.pkl"))
    else:
        stats = vecnormalize
    if not os.path.exists(stats):
        sys.exit(f"PPO checkpoint needs VecNormalize stats but {stats} is missing. "
                 "Pass --vecnormalize <path>, or --vecnormalize none to run "
                 "un-normalized (usually wrong).")
    with open(stats, "rb") as f:
        vn = pickle.load(f)
    eps, clip = vn.epsilon, vn.clip_obs
    mean, var = vn.obs_rms.mean, vn.obs_rms.var
    log.info("policy: PPO, obs normalized from %s", stats)
    return model, (lambda o: np.clip((o - mean) / np.sqrt(var + eps),
                                     -clip, clip).astype(np.float32))
