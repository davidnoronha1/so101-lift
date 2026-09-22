import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lift_env import SO101LiftEnv, TaskConfig

N = 200

def run(image_dr, label):
    cfg = TaskConfig()
    cfg.obs_source = "aruco"
    cfg.dr.enabled = True
    cfg.dr.image_dr = image_dr
    env = SO101LiftEnv(cfg)
    ok, t0 = 0, time.perf_counter()
    for i in range(N):
        _, info = env.reset(seed=1000 + i)
        ok += info["detect_ok"]
    dt = (time.perf_counter() - t0) / N * 1e3
    print(f"{label:22s} detect_ok {ok/N*100:5.1f}%   {dt:6.2f} ms/reset")
    env.close()
    return ok / N, dt

a, ta = run(False, "image_dr OFF")
b, tb = run(True, "image_dr ON")
print(f"\ndetection cost: {(a-b)*100:+.1f} pp     reset cost: {tb-ta:+.2f} ms")
print(f"per-step over a 160-step episode: {(tb-ta)/160:.4f} ms "
      f"(physics ~0.347 ms/step)")
