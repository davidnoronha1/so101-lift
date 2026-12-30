# PPO, the reward function, and the training setup

*Companion to [TRAINING.md](TRAINING.md). That file is the "what happened" report; this one is the "how does this actually work" explanation — the algorithm, the math behind the reward, and every hyperparameter, spelled out.*

---

## Part 1 — What reinforcement learning is even doing here

Forget robots for a second. Reinforcement learning (RL) is a way to train a decision-maker (the **policy**) by letting it *act*, *see what happens*, and *get better from the outcome* — no one hand-writes the strategy.

The pieces, in this project's terms:

- **State** — everything the policy can currently observe: joint angles, joint velocities, gripper load, the estimated cube position, etc. (30 numbers, see TRAINING.md §1.)
- **Action** — the policy's output: a small move for each of the 6 joints (6 numbers, each in [-1, 1], scaled down to a real angle change).
- **Policy** — the neural network. Formally a function `π(action | state)` — given a state, it doesn't just output *one* action, it outputs a **probability distribution** over actions (see "why a distribution, not a single answer" below).
- **Episode** — one attempt: cube spawns, arm has 8 seconds (160 steps at 20Hz) to grasp and lift it, then reset.
- **Reward** — a number handed out after every single action, saying how good that action was (see Part 3).
- **Return** — the total (discounted) reward summed over an episode. This is what we actually want to maximize; per-step reward is just how we get gradient information about it.

The training loop, at the highest level, is:
1. Run the current policy in the simulator for a while, recording every (state, action, reward) it experiences.
2. Use that batch of experience to compute a gradient that says "shift the policy's weights to make the actions that led to good outcomes more likely, and the ones that led to bad outcomes less likely."
3. Update the weights a bit. Throw away the old experience (it's stale — the policy that generated it no longer exists), collect fresh experience under the new policy, repeat.

That last point — throw away old data every update — is the defining trait of **on-policy** algorithms like PPO, as opposed to **off-policy** algorithms like SAC (which this project also tried — more on that trade-off in Part 5).

### Why does the policy output a *distribution*, not a single move?

Two reasons, both essential to how training works:

1. **Exploration.** If the policy always output one exact action for a given state, it could never discover anything it hasn't already tried — there'd be no randomness to stumble onto a better strategy. By sampling from a distribution, the policy naturally explores: sometimes it takes the "obvious" action, sometimes it deviates a bit, and if a deviation turns out to score higher reward, training nudges the policy toward doing that deviation on purpose next time.
2. **PPO's math needs a probability to work with.** As you'll see in Part 2, the whole PPO update is built around the *ratio* of two probabilities — how likely the new policy is to take an action the old policy took. Without a distribution, "probability of an action" doesn't exist.

Concretely, this project's policy outputs, per action dimension, a **mean** and (during training) a **standard deviation** (`std`, sometimes logged as `log_std`) of a Gaussian. To act, you sample from that Gaussian and clip to [-1, 1]. Early in training `std` is large — big, exploratory swings. As the policy gets confident, `std` should shrink — it commits to what works. (You saw in TRAINING.md that this shrinking-on-its-own-schedule is exactly what went wrong in run CA: `std` grew *instead* of shrinking, called "log_std exploded" in the logs.)

---

## Part 2 — PPO (Proximal Policy Optimization), fully explained

PPO is the specific RL algorithm used for every run that matters in this project (CB and everything after it; SAC was tried earlier — see Part 5). Here is the full mechanism, building up from the simplest possible idea.

### 2.1 The starting idea: policy gradients

The most basic RL algorithm ("REINFORCE") says: for every action the policy took, multiply the gradient of "how likely was I to take that action" by "how good was the outcome" (the return), and adjust weights in that direction. Actions that led to high returns get reinforced; actions that led to low returns get suppressed.

This works but is extremely noisy and sample-inefficient, for two big reasons:
- The "how good was the outcome" signal is the *raw return*, which has huge variance episode to episode, even for equally-good actions, just from randomness elsewhere in the environment.
- Nothing stops you from making the policy change so much in one update that it destroys everything it just learned.

PPO's job is to fix both problems.

### 2.2 Fix #1 for noise: the advantage function, via GAE

Instead of asking "how good was the total return after this action," ask the sharper question: **"how much better was this action than what the policy would typically do in this state?"** That quantity is called the **advantage**, `A(state, action)`.

To compute it, PPO also trains a second network alongside the policy: the **value function** `V(state)`, which predicts the *expected* future return from a state, if you just kept acting normally. Advantage is then, roughly:

```
A = (actual return from this point on) − V(state)
```

If the actual outcome beat the value function's expectation, the advantage is positive — reinforce that action. If it fell short, the advantage is negative — discourage it. This centers the learning signal and cuts a lot of the noise out.

In practice PPO uses a smoothed version of this called **GAE** (Generalized Advantage Estimation), controlled by two numbers:
- **`gamma` (γ = 0.98 here)** — the discount factor. How much a reward *n* steps in the future counts today: reward `t` steps ahead is worth `gamma^t` of a reward right now. 0.98 means the agent cares meaningfully about payoffs tens of steps out (a lift that completes 2-3 seconds later still matters a lot), but not about something 200 steps away.
- **`gae_lambda` (λ = 0.95 here)** — trades off bias vs. variance in how the advantage is estimated. λ=0 would use only the very next step's reward (low variance, high bias — it barely looks ahead). λ=1 uses the full future trajectory (unbiased, but noisy). 0.95 is a standard middle ground that works well in practice.

Both the policy network and the value network are separate branches of the same overall training loop, feeding off the same collected rollouts — you'll see them as `pi` (policy/"actor") and `vf` (value/"critic") in the network architecture below.

### 2.3 Fix #2 for instability: the clipped objective (the "P" in PPO)

Here's the actual core trick. After collecting a batch of experience under the *old* policy (call its action-probability `π_old`), PPO computes the ratio between what the *new, currently-being-updated* policy would have done and what the old one did:

```
ratio = π_new(action | state) / π_old(action | state)
```

If `ratio > 1`, the new policy has become *more* likely to take that action than the old one was; if `< 1`, less likely.

The naive objective would be `ratio × advantage` — push the ratio up when advantage is positive, down when negative. But an unconstrained version of this can blow up: a single very-positive advantage estimate could cause the update to make that action enormously more likely, overshooting into a policy that's now bad in ways the (stale) advantage estimate didn't account for.

PPO's fix: **clip** the ratio to a narrow band around 1, `[1 − clip_range, 1 + clip_range]` (`clip_range = 0.2` here, i.e. `[0.8, 1.2]`), and take the *minimum* of the clipped and unclipped objective:

```
objective = min(ratio × advantage, clip(ratio, 0.8, 1.2) × advantage)
```

The effect: for a good action (positive advantage), the update is happy to increase its probability, but the reward for doing so caps out once the ratio passes 1.2 — no benefit to overcommitting. For a bad action (negative advantage), similarly, the policy is discouraged from moving too far in one step. This is why the algorithm is called "proximal" — every update keeps the new policy *close* to the old one, which is what makes PPO stable enough to update the same batch of data multiple times in a row (see 2.4) without needing exact per-step trust-region math like PPO's predecessor, TRPO.

`clip_fraction` in the training logs (you'll see it in the raw logs referenced in TRAINING.md, often ~0.81 here) reports what fraction of the batch actually hit the clip boundary — a high number means the policy wants to move further than the clip allows, which is normal during active learning.

### 2.4 Reusing a batch: epochs and minibatches

PPO's stability trick has a valuable side effect: because updates are constrained to stay close to the old policy, you can safely reuse the *same* batch of collected experience for several gradient steps before it goes stale, instead of collecting fresh data for every single update (which is what pure REINFORCE needs). This is a big efficiency win, because *collecting* experience (running MuJoCo physics) is much slower than *computing gradients* from data already in memory.

Concretely, one PPO "iteration" here:
1. Collect a **rollout**: run all environments forward for `n_steps` steps each, all under the current policy. `n_steps = 512` per environment × `envs = 12` (default) or more parallel environments = a rollout batch of up to **6144 transitions** (the number quoted in TRAINING.md for CB).
2. Split that rollout into **minibatches** (`n_minibatches = 32` → each minibatch is `6144 / 32 = 192` transitions — matches "mb 192" in the run notes).
3. Run **`n_epochs = 10`** full passes over all the minibatches, each pass doing one gradient update per minibatch. That's the "larger update budget" mentioned in the code comments — it's what lets an early, tentative grasp discovery actually get consolidated into a reliable behavior instead of being one noisy blip in a single gradient step.
4. Throw the rollout away. Collect a fresh one under the now-updated policy. Repeat.

### 2.5 Encouraging exploration: the entropy bonus

PPO adds one more term to what it's optimizing: the **entropy** of the action distribution — literally, "how spread-out/random is it right now." Adding an entropy bonus to the objective (weighted by `ent_coef`) rewards the policy for *staying* uncertain/exploratory, which counteracts a natural tendency to collapse to one confident answer too early and get stuck.

In this project, `ent_coef` is **annealed**: it starts high (`ent_start = 0.03`) so early training explores a lot, and decays linearly to a **nonzero floor** (`ent_final = 0.005`) rather than all the way to zero. The floor matters — a coefficient that reaches exactly 0 lets the policy fully commit to whatever local strategy it's found (e.g. "reach for the cube and just sit there"), with no ongoing pressure to keep trying alternatives that might unlock the *next* sub-goal (actually gripping, then actually lifting).

The speed of this decay (`ent_anneal_steps`) is exactly the knob that caused the CA-vs-CB difference described in TRAINING.md: too slow a decay relative to how fast the task is actually being mastered lets the policy's own output noise (`std`) grow instead of shrink, because the entropy bonus is still strongly rewarding "be uncertain" long after the policy has real information to be confident about.

### 2.6 Full PPO hyperparameter list used here

```
policy            = MlpPolicy (a plain feedforward network, not a CNN — see obs_source below)
network sizes     = pi (actor): [512, 512, 256]   vf (critic): [512, 512, 256]
learning_rate     = 3e-4        (Adam optimizer, standard PPO default)
n_steps           = 512         (rollout length per environment)
envs              = 12          (parallel simulated environments, one per CPU core-ish)
rollout batch     = n_steps * envs = 6144
n_minibatches     = 32          -> minibatch size = 192
n_epochs          = 10          (gradient passes per rollout)
gamma             = 0.98        (discount factor)
gae_lambda        = 0.95        (advantage smoothing)
clip_range        = 0.2         (PPO's core stability clamp)
max_grad_norm     = 0.5         (gradient clipping, a separate/generic stability guard)
ent_coef          = 0.03 -> 0.005, linearly annealed (see 2.5)
target_kl         = None        (no early-stop on a per-update KL budget; let big updates through)
seed              = usually unset (see the "no seed" caveat below)
```

**A known gap, honestly documented in the code:** there has essentially never been a `--seed` set across these runs, meaning most verdicts here (e.g. "CB beat CD") rest on a *single* random run each, not several seeds averaged. A sibling project's reference implementation of this same task reports a spread of 0.965–0.985 success across 4 different random seeds of an otherwise-identical setup — meaning some of the differences seen between runs in this project's history could partly be seed noise rather than the specific change being tested. This isn't corrected yet; it's a live caveat on how much to trust small deltas between runs.

### 2.7 Observation/reward normalization (VecNormalize)

PPO is notably more sensitive than SAC to the raw *scale* of its inputs (a value function trained on numbers that swing from -1 to +1000 behaves very differently than one trained on numbers around ±1). So training wraps the environment in **VecNormalize**, which:
- Tracks a running mean/variance of every observation dimension and normalizes each one to roughly unit scale before it reaches the network.
- Similarly normalizes the reward scale (using the same `gamma=0.98` for the running return estimate), clipped to `[-10, 10]` observation scale (`clip_obs=10.0`).

This is exactly the thing described in TRAINING.md's engineering notes as a repeated source of real bugs: the normalization statistics are a *stateful* part of the trained model — if the observation stats used to deploy a checkpoint don't match the stats it trained under, the network effectively sees garbage-scaled inputs and scores near zero despite being a perfectly good policy. That's why the checkpoint files always ship *paired* with a `vecnormalize.pkl` snapshot, and separate logic exists to make sure the "best" checkpoint (by evaluation score) is paired with the normalization stats *from that exact point in training*, not whatever stats happen to exist when the run finally ends.

---

## Part 3 — The reward function, in full

### 3.1 Why the reward is built the way it is, not just "give points for progress"

The most naive reward design — give the arm a little credit for being closer to the cube, a little more for grasping, a little more for lifting — is a trap. If a sub-goal is worth real points and the episode simply *ends* once the full task succeeds, a policy can find it more profitable to hover in a highly-rewarded intermediate state forever than to go all the way and finish (finishing ends the free income). TRAINING.md's report mentions a concrete historical case of exactly this: an older reward paid ~314 total for "grasp and hover just below the finish line" against only ~20 for actually completing the lift — so *never finishing* was mathematically the best strategy under that reward, and the policy learned exactly that.

The fix used here is **potential-based reward shaping** (a technique from a 1999 paper, Ng/Harada/Russell — cited directly in the code). The rule: model each sub-goal as a "potential" `Φ(state)` — a score for how close you are to it — and reward the policy each step only for the *change* in potential, `Φ(next state) − Φ(state)`, not the potential itself.

The trick works because if you sum `Φ(next) − Φ(now)` over every step of an episode, everything in the middle **telescopes away** — you're left with just `Φ(final) − Φ(initial)`. So the *total* reward from any given sub-goal is bounded no matter how long the policy dawdles achieving it; there's no way to "farm" it by staying in a good state indefinitely. This is the mathematical justification for every one of the shaped terms below.

### 3.2 The four budget lines (they must sum to exactly 1.0)

```python
reaching:          0.25
grasping:          0.25
task_objective:    0.25
completion_bonus:  0.25
```

This is enforced in code (`RewardConfig.__post_init__` raises an error if they don't sum to 1.0). Combined with lifting a fully successful terminal step to the *entire* budget (all 1.0, not just the sum of the sub-potentials), this guarantees **success is always the single best possible outcome available anywhere in the episode** — no combination of partial sub-goals can outscore actually finishing. That single property is what makes the rest of the shaping safe to add.

**Reaching** — potential-shaped progress toward the cube:
```
reach_progress(d) = 1 - tanh(scale * d)     # d = distance from gripper to cube, scale = 5.0
```
`tanh` (rather than, say, an exponential decay) was picked specifically so there's still a *usable* gradient at the far edge of the workspace: at the outermost spawn distance (~0.25m), `1 - tanh(5 × 0.25) ≈ 0.15` — a small but real signal pulling the arm inward from the very first step. An exponential decay tried in an earlier design was measured at ~0.05 there — barely distinguishable from zero, i.e. no usable direction to start moving in.

This reach potential is additionally **multiplied by an alignment factor** (see §3.4) so that approaching the cube square-on is worth more than approaching it diagonally.

**Grasping** — a binary potential: 0 or 1, whether `_grasp_state()` currently reports a real grasp (both jaw sides bearing real opposing contact force above a threshold — not merely touching, see §3.5).

**Task objective (the lift)** — potential-shaped progress toward the target height, but *gated on actually holding a grasp*:
```
lift_progress(h) = tanh(scale_lift * h) * grasped     # h = cube height above table, scale_lift = 25.0
```
Multiplying by `grasped` means height only counts if it's a real, held lift — a cube that bounces upward from being knocked, or that's merely resting higher on some other object, earns nothing.

The lift potential uses its **own** scale (25.0), separate from reaching's 5.0, because they measure quantities over very different ranges (a lift of interest spans ~0.08m; a reach spans ~0.22m) — sharing one scale was measured to badly under-reward the lift relative to the grasp (a complete lift telescoped to only 0.095 of the budget against 0.25 paid in full just for closing the jaws, meaning grasping alone was worth 2.6x the entire lift). At 25.0, a full lift is worth 0.241 — on par with grasping's flat 0.25 — so the two sub-goals compete on comparable terms instead of the policy learning "grasp, then stop trying."

**Completion bonus** — the flat 0.25 baseline that (together with the other three lifted to full budget) makes a genuinely finished episode strictly better than any partial state.

### 3.3 The penalties (subtracted on top of the budget, not part of it)

- **`action_delta_penalty` (0.002)** — penalizes how much the action *changes* step to step, not how large the action is. This is deliberate: penalizing raw action magnitude teaches "don't move," which is useless for a task that requires deliberate motion. Penalizing the *change* teaches "move decisively and smoothly," which is what actually transfers to a real servo bus (jerky commands wear gearboxes and induce backlash chatter). The weight (0.002) was picked from direct measurement: a competent scripted grasp trajectory costs ~0.029 total under this penalty across an episode, while flailing randomly costs ~0.61 — a 21x separation, enough to clearly discourage jerkiness without dominating the reward (an earlier, more "obvious"-looking value of 0.01 was rejected because it billed ordinary exploration ~3x more than the *entire* reach potential, meaning the very first thing a fresh policy would learn is to freeze).
- **`out_of_bounds_penalty` (1.0)** — a bailout penalty (and episode termination) if the arm drives itself somewhere clearly outside the intended workspace.
- **`self_collision_penalty` (0.0 by default, sometimes set to 1.0)** — penalizes and terminates the episode on a genuine arm self-collision (e.g. the gripper folding back into the upper arm — a real jam observed on hardware once). Uses the exact same contact-detection logic as the hardware-side safety guard in `deploy.py`, so sim and real robot agree on what counts as "a jam."

### 3.4 The face-alignment multiplier

A cube is a cube — 90°-rotationally symmetric — so "grasping it well" specifically means closing the jaws across a *face* (grip width ~30mm) rather than across a *diagonal* (~42mm), because the jaws (open ~38mm) can only get a secure bite on a face.

The fix folds alignment into the reach potential as a **multiplier**, not a fifth additive reward term:
```
align_factor(err) = align_floor + (1 - align_floor) * cos(2 * err)
```
where `err` is the jaw's closing-axis yaw minus the cube's yaw (wrapped into ±45°, since 90° symmetry means alignment only matters mod 90°). `cos(2·err)` was chosen because it's flat near perfect alignment (a policy one degree off a face isn't punished), steepest through the middle (where the gradient is actually useful), and reaches exactly 0 at the 45° diagonal.

`align_floor` (default 0.5) is what the multiplier is worth *even at the worst possible alignment* — deliberately not 0, because zeroing it would erase the entire reach gradient for any misaligned approach, and *every* approach starts misaligned early in training. At 0.5 an aligned approach is worth exactly 2x a diagonal one. It has to be a multiplier on reach (not its own additive potential) precisely because it's a strict subset of what "success" already covers — same telescoping-potential reasoning as everything else in §3.1, and adding it as a separate term would break the "weights sum to 1.0 = success is always best" guarantee.

**Where this fell short (documented honestly in TRAINING.md and the code):** attempts to *tighten* this floor over training (`AlignFloorAnneal`, or the more aggressive push in run CC) did not meaningfully improve the actual grasp angle (~11-17° residual regardless), and pushing it hard enough to matter instead **starved the reach gradient** and collapsed lift success from 0.85 to 0.41. The mechanism: this potential pays out during the *approach*, and by the time the policy is already near the cube it's already banked that reward — there's no ongoing incentive left to be square at the exact instant the jaws close. Fixing this for real would need a different kind of term — one that specifically pays for squareness *at the moment of grasp*, not one telescoped through the approach — which hasn't been attempted yet because it risks the working 0.85 lift number.

### 3.5 The grasp predicate — what "grasped" actually checks

`_grasp_state()` is deliberately stricter than "both jaws are touching the cube," because that weaker test has a real failure mode: a cube too wide for a clean pinch can rest on the table while *both* jaw sides happen to touch the same face from the same side (a "straddle," not a pinch) — that reads as a grasp under a naive touch-only test but is bearing zero weight and will fall the instant the arm moves.

The actual predicate requires **both** conditions:
1. Both the fixed and the moving jaw sides are individually exerting real contact force above a threshold (`grasp_force_threshold`, 0.5N per side).
2. The two contact-force *directions* are meaningfully opposing each other (`opposing_normals_ok`: the two force-normal vectors' dot product is ≤ a negative threshold, i.e. they point into the cube from close to opposite sides — a pinch — rather than from the same side — a straddle).

This is what tells apart a real bilateral grip from a false-positive "touching but not holding" state, and it's what the lift potential (§3.2) is gated on.

### 3.6 Curriculum wrappers around the reward (not part of the reward math, but shape how it's applied over time)

Two mechanisms change what target the reward is chasing *as training progresses*, layered on top of the fixed reward formula above:

- **Success-gated lift-height curriculum (`LiftHeightGated`)** — rather than fixing the lift target height at the full 8cm from step 1 (which a fresh, clumsy policy essentially never reaches, so the lift term almost never fires and there's no gradient to learn from), the target height starts very low (0.5cm — any real lift clears it) and is only *raised* once the policy is already succeeding at the current bar at least 50% of the time over a rolling window of ≥150 episodes. Each promotion raises the bar by 0.75cm, up to the true 8cm target. This is explicitly a fix for a documented earlier failure (run BN) where a bar that advanced on a fixed step-count schedule outran a policy that hadn't yet mastered the current height, and the policy's grip destabilized trying to chase a bar moving faster than it could learn.
- **`AlignFloorAnneal`** — as discussed in §3.4, holds `align_floor` at a safe, exploration-friendly 0.5 for the first ~40% of training (so the reach gradient stays strong while grasping is still being discovered at all), then tightens it toward a stricter value for the remaining 40% (40%→80% of the run). Kept in the codebase as a documented negative result — it's the *mechanism* that was tried to fix alignment, not something that actually worked (§3.4).

---

## Part 4 — The rest of the training setup (environment + infrastructure)

This section is the non-reward, non-algorithm plumbing that makes the numbers above actually correspond to something transferable to a real robot.

### 4.1 Observation space (30 numbers) and action space (6 numbers)

```
obs = [ q(6), qd(6)*0.1, load(6), ee(3), cube(3), cube-ee(3), grasp_frac(1), sin(yaw)(1), cos(yaw)(1) ]
    = 6 joint angles, 6 joint velocities (scaled down), 6 motor-load readings,
      3D gripper position, 3D cube position estimate, their 3D difference,
      how open the gripper is (0-1), and the cube's yaw encoded as sin/cos
      (avoids the angle-wraparound discontinuity a raw angle would have)
action = 6 numbers in [-1, 1], one per joint, each scaled to a small per-step
         angle change (max_delta_rad, 0.08 rad during most training, 0.03 rad
         to match the deploy-time throttle in later runs)
```

The policy is a plain feedforward network (`MlpPolicy`), not a vision model (`CnnPolicy`) — because for most training the cube's position comes from `obs_source="privileged"` (read directly from the simulator's ground truth), not from actually processing a camera image. A separate `obs_source="aruco"` mode exists that runs the *real* OpenCV/ArUco marker-detection pipeline on a rendered camera frame once per episode and feeds that (noisier, more realistic) estimate in as the same 3 numbers instead — this is what makes the sim-trained policy tolerant of genuine vision error rather than only ever seeing perfect coordinates.

### 4.2 Domain randomization (DR) — briefly recapped from TRAINING.md, mechanically

Every episode, before the arm and cube are placed, a `_randomize()` pass:
- Applies the **measured plant corrections** unconditionally (whether or not DR is even "enabled") — fitted per-joint motor stiffness/damping/friction scales, taken from real system-identification tests on the physical arm. These are not randomization; they're "make the sim be the robot we actually measured," and they apply even during the simplest/cleanest training stage.
- Draws random per-episode values from **measured-uncertainty bands** around those fitted values — motor gain variation, per-joint gearbox backlash, joint friction, cube mass/friction, table friction, link mass, camera image quality (blur/gamma/gain/noise), and observation noise on joints/cube-position/motor-load.
- Draws a random **action delay** (1-2 control steps, i.e. 50-100ms) every episode, standing in for real serial-bus + servo latency. This is treated as measured plant, not optional randomization, for the same reason as the fitted parameters above — training at zero delay produces a policy that cannot function on hardware at all (measured: 0.005 grasp rate at the wrong, too-large delay estimate; recovering the correct value alone jumped a comparable run from 6/40 to 20/40 lifts).

### 4.3 Parallelism and throughput

Training runs 12 (or more) independent copies of the MuJoCo simulation in parallel subprocesses (`SubprocVecEnv`), each running its own episode with its own random domain-randomization draw, all feeding into the same rollout buffer that PPO learns from each iteration. Throughput is bounded by CPU (running the physics), not GPU — the policy network is small enough that even a large GPU sits mostly idle; the parallel-environment count is tuned to available CPU cores, not compute budget.

### 4.4 What "success" actually terminates an episode

An episode ends in success when the grasp predicate (§3.5) holds **and** the cube is above the current lift-height bar, sustained for `success_hold_steps` (5) consecutive control steps — a momentary graze past the height threshold doesn't count; it has to be a held, stable lift.

### 4.5 Checkpoint selection and evaluation

Every `eval_freq` (20,000) steps, the current policy is evaluated deterministically (no exploration noise — the network's raw mean action) on a **separate, held-out set of environments** (`eval_venv`) for 40 episodes, and the policy is only saved as `best_model.zip` if it beats every earlier evaluation score. 40 episodes rather than a smaller number was itself a correction — a smaller earlier count (20) was measured to be noisy enough that a lucky 20-episode spike didn't hold up under a larger, more careful re-check.

Because the observation-normalization statistics (§2.7) drift throughout training, and a policy can peak early then decay (a real, observed failure mode when warm-starting), the normalization stats are snapshotted *at the exact moment* a new best model is saved, not just once at the end of the run — otherwise deploying the "best" checkpoint together with end-of-run statistics would silently feed it wrongly-scaled inputs and tank its real performance despite the weights themselves being fine.

---

## Part 5 — Why PPO and not SAC (the algorithm that was tried first)

The training script is called `train_sac.py` for a plain historical reason (SAC — Soft Actor-Critic — was the first algorithm tried, and the name was never updated once PPO was added as an option), but PPO is what every currently-relevant run (CA through CE) actually uses. Worth understanding *why* the switch happened, since it's a real, measured finding, not a preference:

- **SAC is off-policy**: it keeps a large **replay buffer** of past experience and continuously reuses old transitions, with a learned **critic** (value estimator) that bootstraps its own predictions of future value. This makes it far more sample-efficient in the case that mattered here — MuJoCo physics is the throughput bottleneck (each environment gets well under 1000 steps/sec on CPU), while a gradient update is comparatively free, so replaying each transition many times over is a good trade in principle.
- **But**: every attempt to *warm-start* a SAC policy — take one already good at a simpler stage and continue training it under a changed environment (e.g. adding domain randomization, or moving from grasp-only to full lift) — collapsed, repeatedly, across multiple independent attempts. A domain-randomization ablation study ruled out every individual randomization component as the cause (even turning DR off *entirely* still caused a collapse). What was left standing as the explanation: SAC's replay buffer and critic still encode the *old* environment's dynamics; the critic confidently predicts wrong values under the new dynamics, and the policy update chases those wrong values downward. This is a structural risk of any off-policy method whenever the environment shifts mid-training.
- **PPO has no replay buffer and no bootstrapped critic living across environment changes** — every rollout it learns from was just collected under the *current* policy in the *current* environment, so it can't be poisoned by the same kind of stale-critic mechanism. Trying PPO wasn't just "a second algorithm to compare" — it was a direct test of that specific hypothesis about *why* SAC was failing, and the fact that PPO's from-scratch runs (CA, CB) trained cleanly through the same task complexity that repeatedly broke SAC's warm-starts is the evidence that the hypothesis was right.

The trade-off accepted in exchange: PPO needs meaningfully more total environment steps than SAC (each transition is only used for the current batch's handful of epochs, not replayed indefinitely), which matters less than it might sound given that MuJoCo throughput, not sample count, was already the bottleneck.
