# Training report: the pick-and-lift policy

*State as of August 2026, through run CE. Runs are named with two-letter IDs in the order they were started; section 5 lists them. For the hardware-side debugging that preceded these runs, see [CHALLENGES.md](CHALLENGES.md).*

## TL;DR

- **The shipped policy is `runs/CB_pixlift_from_scratch/best_model.zip`.** It picks up a cube and lifts it 8cm, entirely learned — no scripted phases.
- Trained in simulation (MuJoCo) with a PPO reinforcement-learning algorithm, then deployed on the physical SO-101-style arm.
- Sim score: **85.3% lift success** across a grid of cube positions, average lift height 93mm (target was 80mm).
- **The last two training runs (CD, CE) tried to fix a jitter problem by penalizing it during training — both made things *worse*, not better.** The jitter fix that actually worked was applied at deploy time instead (a simple smoothing filter on the commands sent to the servos), not by retraining.

---

## 1. What is "the policy"?

The policy is a neural network that looks at the robot's current state and decides what to do next, 20 times a second. Concretely, every 50ms it:

- **Looks at:** its own 6 joint angles and velocities, an estimate of the cube's position (from a wrist camera + ArUco marker), how open its gripper is, and (in some configs) motor load.
- **Outputs:** a small nudge for each of its 6 joints — "move joint 1 a little this way, joint 2 a little that way, close the gripper a bit," etc. Each nudge is capped at a small step size per tick, so the arm moves smoothly rather than jumping.

That's it — one network, one job: get the gripper to the cube, close on it, and lift it 8cm off the table, without anyone telling it *how* to do each of those sub-steps. It figures that out through trial and error.

## 2. How it's trained: reinforcement learning in simulation

We can't train directly on the real robot — that would take forever and risk breaking the hardware. Instead we train in a physics simulator (MuJoCo) that models the arm, a cube, and a table, and run **PPO** (Proximal Policy Optimization), a standard reinforcement-learning algorithm.

The loop is simple to describe, even though the engineering behind it isn't:

1. Spawn a cube somewhere on the table (randomized position each episode).
2. Let the policy control the arm for up to 8 seconds (160 steps at 20Hz).
3. Give it a reward signal telling it how well it's doing (see §3).
4. After many thousands of these episodes, nudge the network's weights to make the actions that led to higher rewards more likely.
5. Repeat for millions of steps until performance plateaus.

CB trained for about 4 million simulated steps (a few hours of wall-clock time, but a lot more experience than one arm could gather physically in months).

### Why simulation-to-reality ("sim2real") is the hard part

A policy that's *only* good in the clean, idealized simulator usually fails on the real arm, because the real arm has quirks the simulator doesn't naturally have: motor backlash, servo delay, camera noise, mis-measured friction, etc. Most of the engineering work in this project has been making the simulator *unpleasant in the same ways the real robot is unpleasant*, so the policy learns to handle those quirks before it ever touches hardware. This is called **domain randomization (DR)**.

Things deliberately made messy/randomized during training, each based on real measurements taken from the physical arm:

- **Motor stiffness/damping (kp/kv):** fitted from real step-response tests, then randomized within a measured-uncertainty band per joint.
- **Backlash (gear slop):** measured per-joint on real hardware (ranges from ~0.005 to ~0.017 radians depending on the joint) and injected as a random deadband on every commanded move.
- **Action delay:** the real serial bus + servo has ~60-80ms of lag between "send command" and "arm starts moving." Modeled as a 1-2 step delay buffer. This turned out to be critical — training with 2x too much delay produced a policy that never learned the task at all (0.005 grasp rate); fixing the delay estimate to match reality was one of the bigger unlocks.
- **Camera/vision noise:** the simulated image gets blurred, has its brightness/contrast jittered, and gets sensor noise added before the cube-detection code runs on it — because a real camera image is never as clean as a raw render.
- **Joint encoder noise, cube position estimate error, load-sensor noise:** all sized from real measurements rather than guessed.
- **Cube mass and friction, table friction:** randomized around measured/plausible ranges since these vary per physical cube/table.

The rule of thumb the project follows: *if it's measured, model it as the measured value (not random); if it's uncertain, randomize a wide band around it so the policy can't overfit to a guess.*

## 3. The reward: what the policy is being told to do

The reward each step is built from four pieces that always sum to a fixed budget (so "succeeding" is mathematically always the best possible outcome — never rewarded to stall instead of finish):

- **Reaching** — get the gripper closer to the cube.
- **Grasping** — actually get a firm, correct grip (checked physically: both jaws must be pushing on the cube with real opposing force, not just touching it).
- **Task objective** — lift the cube toward the target height (8cm).
- **Completion bonus** — a lump-sum reward for actually finishing (grasp + lift held for a few steps).

Plus a couple of penalties layered on:
- **Action-delta penalty** — discourages jerky, high-frequency movement (penalizes *changing* the action a lot step-to-step, not moving in general — you want it to move confidently, just not twitchily).
- **Out-of-bounds / self-collision penalties** — stop the arm from driving itself into an unreachable or physically dangerous pose.

A subtlety worth knowing: early on, the reward gave the arm no reason to *align its gripper with a face of the cube* before closing (a cube is a 90°-symmetric shape, so "aligned" is really "aligned mod 90°"). An alignment bonus that multiplies the reaching reward was tried, and separately annealed up during training — neither one actually tightened the grasp angle (still resting around 11-12° off-square). It turned out to be a fundamentally weak lever: the effect washes out because reward paid during *approach* doesn't translate to an incentive to be square at the exact instant of closing the jaws. That's a known, accepted limitation right now, not a bug.

## 4. The curriculum: don't ask for the hard thing on day one

A policy trained to "lift 8cm" from step zero, with a fixed height bar, tends to get stuck — it can't discover the full behavior by random flailing. Two curriculum ideas were used:

- **Success-gated height curriculum** (the one that worked): start the required lift height very low (0.5cm — basically "any lift counts"), and only raise the bar once the policy is *already* succeeding at the current bar at least half the time over its last 150 episodes. This means the difficulty always tracks the policy's actual skill, rather than a fixed schedule that might outrun it. CB reached the full 8cm bar after about 500k steps.
- **Entropy annealing** — early in training the policy needs to explore a lot (make some effectively-random actions to discover what works); later it needs to commit to what it's learned. This is controlled by decaying an "entropy coefficient" over time. Getting the *speed* of this decay right mattered a lot: an earlier run (CA) used a decay schedule calibrated for slow learning, but the task actually got mastered by ~600k steps — much faster than expected — so the exploration term stayed high for too long relative to how confident the policy already was, and its output noise ("log_std") ran away instead of settling down. The fix was simply compressing the schedule (decay over 500k steps, not millions) to match how fast the task is actually learned.

## 5. The run history — what was tried, in order

Success percentages are simulated held-lift success: both jaws grip the cube and it stays more than 80 mm above its start for 5 control steps. Higher is better. CB's 85.3% and 93 mm (mean cube height above its start at episode end) come from the 150-trial benchmark in the [README](../README.md#run-it-in-simulation).

| Run | Idea | Result |
|---|---|---|
| BA–BH | Early grasp-only policies (grasp is the whole task, no lift) | Got a real, working grasp — but every attempt to bolt a *scripted* lift on top after the grasp was fragile |
| BI/BJ | Modeled the arm's ~15mm base riser (arm sits slightly above the table in reality) | Looked like a hard ceiling on performance — turned out to be a bug (below) |
| **bug found** | The "riser" fix edited the table's height in code, but MuJoCo bakes some geometry positions at compile time — the edit never reached the actual physics. Runs thought they were training against a raised base; they weren't. | Fixed with an explicit `mj_setConst` recompute call |
| BL, BQ | Grasp-only, riser bug fixed | First genuinely reliable real-hardware grasp |
| BM–BP | Tried to take a working grasp-only policy and *warm-start* it into learning the lift on top | All failed — this is a known bad pattern: changing the reward mid-training on an already-converged policy tends to make it collapse rather than adapt |
| CA | Learned lift from scratch (not warm-started) | Learned it, but "log_std exploded" (see §4) after peaking around 64% success |
| **CB** | Same as CA but with the entropy schedule compressed to match real learning speed, plus the success-gated height curriculum | **85.3% success, 93mm average height. Shipped.** |
| CC | Took CB and tried pushing the alignment-reward floor much more aggressively to fix the ~12° grasp-angle residual | Made things much worse (41% success) — confirmed alignment reward is the wrong lever, not just an ineffective one |
| CD, CE | Retrained with an added/adjusted smoothness penalty, trying to reduce the arm's jittery motion | **Both underperformed CB** (71% and 77% success respectively), and CE's actual jitter measurement came out *higher* than CB's, not lower |

## 6. So what fixed the jitter, if not training?

The policy's raw output does jitter somewhat (mean per-step action change ~0.28, out of a 0-1 scale where 1.0 would mean "flip to the opposite extreme every single step") — this seems to be an inherent side effect of how the policy compensates for backlash and the collision-avoidance guard rather than something a reward penalty can train away without hurting task performance. Since training against it made things worse, the fix was moved to **deploy time** instead: a simple low-pass filter (`--action-smooth 0.5`) is applied to the commands actually sent to the servos, damping the twitchiness without touching the policy itself. This is standard practice in robotics — filter the *output*, don't try to force the *policy* to never want to twitch.

## 7. Current state / open item

CB is trained, profiled well in simulation, and is the deployment target in `scripts/deployment/demo.sh`. The one honest unresolved question is whether the ~11-12° grasp-angle residual causes it to clip a cube corner on real hardware (a lower-severity version of this happened once before, at 13°, in an older run). That's a hardware test, not a training question — retraining more on this specific issue (CC) already proved counterproductive.
