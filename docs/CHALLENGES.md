# Engineering challenges

Getting a policy that grasps reliably in simulation to do the same on the physical arm took a series of fixes. Most failures looked alike from the outside ("it isn't grasping"), but each had a different cause, and several fixes that looked obviously right made things worse. This page records the problems in the order they were hit, what was measured, and what fixed them.

Training runs are named with two-letter IDs (BA, BH, ... CB, CE) in the order they were started. [TRAINING.md](TRAINING.md) has the full run table; the shipped checkpoint is `runs/CB_pixlift_from_scratch/`.

## 1. The gripper folded into its own arm

**Symptom.** An early PPO policy worked in simulation but jammed on hardware: the moving jaw folded back into the upper arm and stayed there.

**Diagnosis.** This is a self-collision between two links, not a joint exceeding its range. No per-joint limit can express "these two links must not touch", so tightening joint ranges would not have closed the gap.

**Fix.** The simulator now runs the same collision predicate as the hardware safety guard ([collision.py](../so101_lift/deployment/collision.py), `lift_env._in_collision`). A self-collision is penalized and ends the episode (`self_collision_penalty`), so the policy learns to avoid the pose instead of relying on the guard. Table contact is deliberately excluded from the training predicate: the fixed jaw has to graze the table to grasp a cube sitting on it, and penalizing that made grasping unlearnable.

## 2. The lift reward never rewarded holding still

**Symptom.** With the jam fixed, the policy still drove itself back into the guard after grasping.

**Diagnosis.** Under the lift reward, once a grasp is made the strongest remaining gradient is "go up". Grasping and holding was never the best available action.

**Fix.** A separate `grasp_only` mode where a firm, held grasp is the whole success condition. Run BH was the first policy with zero collisions across 60 simulated episodes. On hardware it reached toward the cube but descended about 24 mm to one side.

## 3. The arm base sat higher than the model

**Diagnosis.** Three cheap checks, in order:

1. Commanded vs. actual servo angle at the freeze: identical, so servo tracking was not the cause.
2. Replaying the policy in simulation from the exact pose the real arm reached: it grasped, so the policy was fine.
3. Driving the arm to reference poses and measuring the gripper position ([fk_audit.py](../scripts/calibration/fk_audit.py)): reach matched the model within about 1 cm, but height was consistently about 15 mm off. The real arm sits on a ~15 mm base plate; the model had it flush with the table.

**What did not work.** Offsetting the height only in the deploy code broke the policy's learned pose. Retraining with the riser modeled (`base_riser_m`, runs BI and BJ) scored *worse* (0.46 and 0.49 grasp success vs. 0.65 for the flush policy). At the time this looked like a real limit on grasping a lower cube; a shim under the real cube was used as a stopgap. Section 5 shows the actual cause.

## 4. The load sensor disagreed with simulation

Hardware grasps with the shim were still unreliable. Findings, in the order they were found:

- **A false lead.** The guard was freezing on what looked like the gripper going through the table, but the triggering geometry was a coarse, oversized collision box; the real pads were clear.
- **Load readings.** The servos' `Present_Load` behaves very differently on hardware than the simulated actuator forces (saturating and even flipping sign). Feeding the policy zeroed load channels, matching its most robust simulated configuration, was the largest single improvement.
- **Step size.** A deploy setting limited per-step motion to less than half the step size used in training, so the arm fell short of the cube. Matching it to the training value fixed the short reach.
- **What was left:** a consistent 15–20 mm sideways miss that grew with arm speed.

Two intuitive fixes made things worse: re-detecting the cube continuously during the approach (the wrist camera loses sight of it on descent, so the estimate degrades) and smoothing the policy's actions (it damped the small corrections needed to center on the cube).

## 5. A bias is not a variance problem, and the table was not where the code said

Retraining the grasp policy with full domain randomization did not help: on hardware it missed to the same side, by the same amount, every time. A consistent error is a bias, and more training variety cannot average out a bias. Two fixes followed:

1. **Control timing.** The deploy loop advanced the target every tick whether or not the servos had caught up, and the real servos lag by 2–3 control steps, more than the 1–2 steps modeled in training. The policy reacted to a stale joint state and overshot. Waiting for the arm to approach each target before issuing the next ([servos.py](../so101_lift/deployment/servos.py)) cut the lateral error from about 25 mm to 5–6 mm.
2. **A MuJoCo compile-time constant.** The code that lowered the simulated table by 15 mm changed the model's table position, but MuJoCo had already computed derived position constants at compile time, so contacts were still resolved against the old plane. Every riser run in section 3 had trained against a flush table while the cube spawned low and dropped back each episode. Recomputing the constants (`mj_setConst`) fixed it. Retrained with the fix, run BL grasped the un-shimmed cube better than any earlier policy.

With a reliable grasp, a scripted lift after a detected grasp produced the first end-to-end physical pick-and-lift ([deploy_hybrid.py](../so101_lift/deployment/deploy_hybrid.py)).

## 6. Learning the lift: from scratch, with a success-gated curriculum

Five attempts to extend the grasp policy into a learned lift failed: the action noise (`log_std`) either exploded or collapsed, a time-based height curriculum outran the policy (run BN), and SAC's automatic entropy tuning collapsed. All of them warm-started a converged grasp policy and then changed its reward, a pattern that tends to kill exploration.

**Fix.** Train reach, grasp and lift together from scratch, and raise the target lift height only when the policy is already succeeding. The bar starts at 5 mm and rises by 7.5 mm, up to 80 mm, whenever success reaches 50% over at least 150 recent episodes (`LiftHeightGated` in [callbacks.py](../so101_lift/training/callbacks.py)). The entropy schedule also had to be compressed to match how quickly the task is learned: run CA used a slower schedule and its `log_std` ran away after peaking around 64% success. Run CB reached the full 80 mm bar after about 500k steps and scores 85.3% held-lift success in simulation.

**What did not help afterwards.** Pushing the face-alignment reward harder to remove the ~11–12° grasp-angle residual (run CC) dropped success to 41%. Adding smoothness penalties to reduce jitter (runs CD, CE) also scored below CB; a low-pass filter at deploy time (`--action-smooth`) is used instead.

## Lessons

- **Measure before retraining.** Comparing commanded and actual servo angles, replaying a failure in simulation, measuring a known pose, or checking whether a miss is consistent or random each took minutes and ruled out a theory a full retrain would have chased.
- **General robustness tools only fix the problem they target.** Domain randomization, action smoothing, wider joint limits and closed-loop vision all made at least one specific failure worse here.
- **A ceiling may be a bug.** The apparent limit on grasping a lower cube was a simulator constant that never updated.
