#!/bin/bash
# Run the shipped CB policy on the calibrated bench arm.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
"${SO101_PYTHON:-../.venv/bin/python}" -m so101_lift.deployment.deploy \
  --ckpt runs/CB_pixlift_from_scratch/best_model.zip --vecnormalize auto \
  --port /dev/ttyACM0 --camera 0 --hand-eye calibration/hand_eye.npy --marker-size 0.020 \
  --control-hz 20 --max-delta 0.03 --spawn-radius 0.18 0.27 \
  --action-smooth 0.5 --hold-grasp --home --live
