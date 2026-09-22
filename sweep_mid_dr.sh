#!/bin/bash
# Training-time DR ablation for `mid`.
#
# QUESTION: three `mid` runs (M, N, T) started healthy and decayed monotonically
# to zero. ablate_mid.py already showed that `mid`'s DR does NOT destroy a FROZEN
# policy -- S1 scores 0.22 grasp under it zero-shot. So the damage happens during
# LEARNING, and no one has measured which component causes it.
#
# METHOD: same warm start (S1), same knobs, 250k steps, one DR component
# reverted per arm. The metric is the SHAPE of the curve, not its height:
#   peak >> final  =>  that component is NOT the culprit (still decayed)
#   peak ~= final  =>  reverting it STOPPED the decay -> culprit
#
# learning_starts is 20k here, not T_mid's 60k, deliberately: we WANT the decay
# to start early so 250k is enough to see it. All arms are identical in this, so
# they stay comparable to each other -- but their absolute rates are NOT
# comparable to T_mid's.
set -u
V=/mnt/shared/DAVID/SO101/.venv/bin/python
STEPS=250000
INIT=runs/S1_delay11/best_model.zip
mkdir -p logs/sweep runs/sweep

run() {
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $V train_sac.py \
    --stage mid --steps $STEPS --envs 12 --align-floor 0.85 \
    --init $INIT --learning-starts 20000 --gradient-steps 4 \
    --dr-ablate "$1" --out "runs/sweep/$1" > "logs/sweep/$1.log" 2>&1
}

for pair in "none all_off" "delay obs_joint" "obs_cube friction" \
            "backlash kpkv" "damping link_mass" "cube table"; do
  set -- $pair
  echo "=== $(date +%H:%M:%S) launching $1 + $2 ==="
  run "$1" & P1=$!
  run "$2" & P2=$!
  wait $P1 $P2
done
echo "=== $(date +%H:%M:%S) SWEEP COMPLETE ==="
