#!/bin/bash
# Clean learned pick-and-lift demo (CC10). CB = the consolidated from-scratch policy:
# one model that performs the ENTIRE reach -> grasp -> lift itself. Everything we
# learned is baked into TRAINING, so deploy has NO scripted phases:
#   - base_riser 0.015 (mj_setConst-fixed table)   - zero-load (no load OOD)
#   - max_delta 0.03 (all joints)                   - wider annulus (0.18-0.27)
#   - floor_clamp + deploy_limits                   - success-gated lift curriculum
# Sim annulus lift profile 0.85 (grasp AND 8cm lift, LEARNED end-to-end). The arm's
# reach/grasp/lift is entirely the policy. Two thin deploy filters remain, each a
# standard robotics primitive (NOT a scripted task):
#  --action-smooth 0.5 : command low-pass. The policy's actions dither (~0.28 |da|/
#    step) -- inherent to backlash+guard dynamics; a smoothness-penalty retrain
#    (CD/CE) could NOT reduce it, so the low-pass is the right lever. Damps the
#    jitter that otherwise knocks the cube.
#  --hold-grasp : once the jaw closes on the cube, keep it clamped shut through the
#    lift. Needed because load is zeroed (real grip is marginal vs sim) and the
#    policy's gripper channel drifts open mid-lift. Arm stays policy-driven.
# Settle is OFF (it made CB stop-start, 9x too slow). Place the cube ~22cm dead
# ahead. Load auto-zeroed. Residual: grasp ~11-12deg off a face (align_floor can't
# tighten it). The old fully-scripted hybrid is preserved as deploy_hybrid.py.
../.venv/bin/python deploy.py \
  --ckpt runs/CB_pixlift_from_scratch/best_model.zip --vecnormalize auto \
  --port /dev/ttyACM0 --camera 0 --hand-eye hand_eye.npy --marker-size 0.020 \
  --control-hz 20 --max-delta 0.03 --spawn-radius 0.18 0.27 \
  --action-smooth 0.5 --hold-grasp --home --live
