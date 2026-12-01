"""Does the alignment term actually separate a face grasp from a diagonal one?

The failure it targets: jaws close on the cube's 42 mm diagonal instead of a
30 mm face. If the reward does not rank those differently there is no gradient
to learn from, and the change is cosmetic.
"""
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift.sim.config import TaskConfig
from so101_lift.sim.lift_env import SO101LiftEnv

cfg = TaskConfig()
cfg.dr.enabled = False
env = SO101LiftEnv(cfg)
env.reset(seed=0)

# 1. the multiplier itself across the wrapped yaw range
print("yaw error -> align multiplier (align_floor = %.2f)" % cfg.reward.align_floor)
floor = cfg.reward.align_floor
for deg in (0, 5, 10, 15, 22.5, 30, 40, 45):
    err = np.radians(deg)
    a = floor + (1 - floor) * np.cos(2 * err)
    print(f"  {deg:5.1f} deg   {a:.3f}")

# 2. telescoped reach potential over an episode: aligned vs diagonal approach.
#    Potential shaping telescopes to Phi(end) - Phi(start), so what a policy can
#    earn from reaching is set by the final potential.
scale = cfg.reward.tanh_shaping_scale
from so101_lift.sim import rewards as R
print("\ntelescoped reach potential at contact distance 0.02 m:")
for label, deg in (("face aligned", 0.0), ("diagonal", 45.0)):
    err = np.radians(deg)
    a = floor + (1 - floor) * np.cos(2 * err)
    phi = R.reach_progress(0.02, scale=scale) * a
    print(f"  {label:14s} Phi = {phi:.4f}")
p_face = R.reach_progress(0.02, scale=scale) * 1.0
p_diag = R.reach_progress(0.02, scale=scale) * floor
print(f"  ratio {p_face / p_diag:.2f}x, absolute gap {p_face - p_diag:.4f}")
print(f"  reaching weight {cfg.reward.reaching} -> reward gap "
      f"{cfg.reward.reaching * (p_face - p_diag):.4f}")
print(f"  compare: action_delta_penalty over a scripted episode ~= 0.029")

# 3. sanity: does yaw_err actually reach ~0 when the scripted grasp aligns?
print("\ninfo keys present:", end=" ")
_, _, _, _, info = env.step(np.zeros(6))
print([k for k in info if "yaw" in k or "align" in k])
print(f"  at home: align={info['align']:.3f} yaw_err={info['yaw_err_deg']:.1f} deg")
env.close()
