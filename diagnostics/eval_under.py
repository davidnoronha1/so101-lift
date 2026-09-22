"""Score a checkpoint under an arbitrary stage's DR. Separates 'the plant jump
broke the policy' from 'training broke the policy'."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import SAC
from lift_env import SO101LiftEnv, DRConfig
from train_sac import make_cfg
ckpt, stage, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = make_cfg(stage); cfg.reward.align_floor = 0.85
if len(sys.argv) > 4 and sys.argv[4] == "nodr": cfg.dr = DRConfig(enabled=False)
env = SO101LiftEnv(cfg); model = SAC.load(ckpt, device="cpu")
g=l=0; R=[]
for ep in range(N):
    obs,_ = env.reset(seed=5000+ep); tot=0; gr=0; su=0
    for t in range(200):
        a,_ = model.predict(obs, deterministic=True)
        obs,r,term,trunc,info = env.step(a); tot+=r
        gr=max(gr,info["grasped"]); su=max(su,info["is_success"])
        if term or trunc: break
    g+=gr>0.5; l+=su>0.5; R.append(tot)
print(f"  {ckpt.split('/')[-2]:22s} under {stage:5s}{' (DR off)' if len(sys.argv)>4 else ''}: "
      f"grasp {g}/{N}  lift {l}/{N}  rew {np.mean(R):+.3f}")
