"""Why do grasps not convert to lifts? Roll out a checkpoint and record, per
episode, what actually happened after the first grasp."""
import os, pickle, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import PPO, SAC
from lift_env import SO101LiftEnv, DRConfig
from train_sac import make_cfg


def load_any(path):
    """Return (model, obs_fn). PPO runs normalize observations, and feeding a
    PPO policy RAW obs silently produces garbage rather than an error -- it is
    just a differently-scaled input, so the rollout LOOKS valid and every number
    below would be wrong. Load the saved VecNormalize stats and apply them."""
    try:
        model, kind = SAC.load(path, device="cpu"), "sac"
    except Exception:
        model, kind = PPO.load(path, device="cpu"), "ppo"
    stats = os.path.join(os.path.dirname(path), "vecnormalize.pkl")
    if kind == "ppo" and os.path.exists(stats):
        with open(stats, "rb") as f:
            vn = pickle.load(f)
        eps, clip = vn.epsilon, vn.clip_obs
        mean, var = vn.obs_rms.mean, vn.obs_rms.var
        print(f"model: {kind}, obs normalized from {stats}")
        return model, lambda o: np.clip((o - mean) / np.sqrt(var + eps),
                                        -clip, clip).astype(np.float32)
    if kind == "ppo":
        print(f"model: {kind}, WARNING no vecnormalize.pkl -- obs NOT normalized")
    else:
        print(f"model: {kind}, raw obs")
    return model, (lambda o: o)

ckpt = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
cfg = make_cfg("easy"); cfg.reward.align_floor = 0.85
cfg.dr = DRConfig(enabled=False)
# DRConfig(enabled=False) does NOT mean zero latency -- action delay is plant,
# not randomization, so it survives the gate at its (1,2) default. A policy
# trained under the delay curriculum at (0,0) or (1,1) is therefore scored
# OFF-PLANT unless you say so here. argv[3:5] = LO HI.
if len(sys.argv) > 4:
    cfg.dr.action_delay_steps = (int(sys.argv[3]), int(sys.argv[4]))
print(f"plant: action_delay_steps={cfg.dr.action_delay_steps}")
env = SO101LiftEnv(cfg)
model, obs_fn = load_any(ckpt)
LIFT_H = cfg.lift_height

rows = []
for ep in range(N):
    obs, _ = env.reset(seed=1000 + ep)
    g_steps = 0; first_g = None; maxh = 0.0; maxh_g = 0.0
    yaw_at_grasp = None; run = 0; longest = 0; succ = 0; oob = 0
    touch_only = 0
    for t in range(cfg.max_steps if hasattr(cfg, "max_steps") else 160):
        a, _ = model.predict(obs_fn(obs), deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        g = info["grasped"] > 0.5
        h = info["height"]
        maxh = max(maxh, h)
        if info["touch_fixed"] or info["touch_moving"]:
            touch_only += 1
        if g:
            g_steps += 1; run += 1; longest = max(longest, run)
            maxh_g = max(maxh_g, h)
            if first_g is None:
                first_g = t; yaw_at_grasp = info["yaw_err_deg"]
        else:
            run = 0
        succ = max(succ, info["is_success"])
        if term or trunc:
            oob = int(term and not info["is_success"] and h < 0)
            break
    rows.append(dict(grasped=first_g is not None, g_steps=g_steps,
                     longest=longest, maxh=maxh, maxh_g=maxh_g,
                     yaw=yaw_at_grasp, succ=succ, touch=touch_only))

G = [r for r in rows if r["grasped"]]
print(f"\n{ckpt}   {N} episodes, DR off, deterministic")
print(f"  touched the cube at all : {sum(r['touch']>0 for r in rows)}/{N}")
print(f"  grasped (both jaws+force): {len(G)}/{N}")
print(f"  succeeded (lift {LIFT_H*100:.0f}cm + hold): {sum(r['succ']>0 for r in rows)}/{N}")
if G:
    lg = np.array([r["longest"] for r in G]); gs = np.array([r["g_steps"] for r in G])
    hg = np.array([r["maxh_g"] for r in G]); yw = np.array([r["yaw"] for r in G])
    print(f"\n  OF THE {len(G)} GRASPS:")
    print(f"    grasp steps held   median {np.median(gs):5.1f}  (of ~160-step episode)")
    print(f"    longest unbroken   median {np.median(lg):5.1f}  max {lg.max()}")
    print(f"    max height WHILE grasped  median {np.median(hg)*1000:6.1f} mm  "
          f"p90 {np.percentile(hg,90)*1000:6.1f} mm  max {hg.max()*1000:.1f} mm")
    print(f"    needed for success        {LIFT_H*1000:.0f} mm")
    print(f"    yaw err at first grasp    median {np.median(yw):5.1f} deg")
    print(f"\n    reached >= 25% of target height: {int((hg>=0.25*LIFT_H).sum())}/{len(G)}")
    print(f"    reached >= 50% of target height: {int((hg>=0.50*LIFT_H).sum())}/{len(G)}")
    print(f"    grasp broken before end        : {int((lg<gs).sum())}/{len(G)} (slipped/regrasped)")
