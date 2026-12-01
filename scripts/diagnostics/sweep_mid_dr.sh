#!/bin/bash
# Compare mid-stage training with one DR component disabled per run.
set -u
V=/mnt/shared/DAVID/SO101/.venv/bin/python
STEPS=250000
INIT=runs/S1_delay11/best_model.zip
mkdir -p logs/sweep runs/sweep

run() {
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $V -m so101_lift.training.train_sac \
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
