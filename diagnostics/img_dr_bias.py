"""Does image DR shift the detected cube pose, or only lose detections?

A bias would be the dangerous outcome: the policy would learn to compensate for
an offset that does not exist on hardware. Random spread is fine and is what
obs_cube_noise_m already models.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lift_env import SO101LiftEnv, TaskConfig

N = 300

def run(image_dr):
    cfg = TaskConfig()
    cfg.obs_source = "aruco"
    cfg.dr.enabled = True
    cfg.dr.image_dr = image_dr
    env = SO101LiftEnv(cfg)
    errs, fails = [], []
    for i in range(N):
        _, info = env.reset(seed=5000 + i)
        truth = env._cube_pos()
        est = env._detect_cube()
        if est is None:
            fails.append(dict(env._img_aug) if env._img_aug else {})
            continue
        errs.append(np.asarray(est.position)[:3] - truth)
    env.close()
    return np.array(errs), fails

for label, dr in (("OFF", False), ("ON", True)):
    e, fails = run(dr)
    print(f"\n=== image_dr {label}   n={len(e)}  failed={len(fails)} ===")
    print(f"  bias  (mm)  x {e[:,0].mean()*1e3:+6.2f}  y {e[:,1].mean()*1e3:+6.2f}"
          f"  z {e[:,2].mean()*1e3:+6.2f}")
    print(f"  sd    (mm)  x {e[:,0].std()*1e3:6.2f}  y {e[:,1].std()*1e3:6.2f}"
          f"  z {e[:,2].std()*1e3:6.2f}")
    print(f"  |err| (mm)  mean {np.linalg.norm(e,axis=1).mean()*1e3:.2f}  "
          f"p95 {np.percentile(np.linalg.norm(e,axis=1),95)*1e3:.2f}")
    if fails:
        k = list(fails[0])
        print("  failures, per-parameter mean vs sampled range:")
        for p in k:
            v = np.array([f[p] for f in fails])
            print(f"    {p:7s} mean {v.mean():+7.3f}")
