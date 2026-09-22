"""Which part of mid's DR costs the most? Score K zero-shot with one component
reverted to its easy/default value at a time."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import SAC
from lift_env import SO101LiftEnv, DRConfig, TaskConfig
from train_sac import make_cfg
N=40
model = SAC.load("runs/K_liftfix_fresh/best_model.zip", device="cpu")
d0 = TaskConfig()   # defaults, for reverting

def score(mut, label):
    cfg = make_cfg("mid"); cfg.reward.align_floor = 0.85
    mut(cfg.dr)
    env = SO101LiftEnv(cfg); g=l=0; R=[]
    for ep in range(N):
        obs,_ = env.reset(seed=5000+ep); tot=0; gr=0; su=0
        for t in range(200):
            a,_ = model.predict(obs, deterministic=True)
            obs,r,term,trunc,info = env.step(a); tot+=r
            gr=max(gr,info["grasped"]); su=max(su,info["is_success"])
            if term or trunc: break
        g+=gr>0.5; l+=su>0.5; R.append(tot)
    print(f"  {label:38s} grasp {g:2d}/{N}  lift {l:2d}/{N}  rew {np.mean(R):+.3f}")
    return l

score(lambda d: None,                                   "mid as-is (baseline)")
score(lambda d: setattr(d,'enabled',False),             "ALL DR off (ceiling)")
score(lambda d: setattr(d,'action_delay_steps',(0,0)),  "no action delay")
score(lambda d: setattr(d,'obs_joint_noise_rad',0.0012),"obs noise -> measured default")
score(lambda d: setattr(d,'obs_cube_noise_m',0.0),      "no cube obs noise")
score(lambda d: setattr(d,'joint_friction_band',((0.85,1.15),)*6), "shoulder friction band tamed")
score(lambda d: setattr(d,'backlash_scale',(1.0,1.0)),  "backlash fixed at measured")
score(lambda d: (setattr(d,'actuator_kp_band',(1.0,1.0)),setattr(d,'actuator_kv_band',(1.0,1.0))), "kp/kv bands off")
score(lambda d: setattr(d,'joint_damping_scale',(1.0,1.0)), "damping band off")
