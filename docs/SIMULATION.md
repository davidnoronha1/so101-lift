# Simulation bring-up notes

These notes were written at the end of simulation bring-up, before any of the grasp or lift
policies described in [TRAINING.md](TRAINING.md) existed. They record the bugs found while
making the MuJoCo task solvable and honest, the hardware measurements the simulator is built
on, and the plan at that point. Status lines and "open problems" below are as of that
snapshot; most were resolved later (see [CHALLENGES.md](CHALLENGES.md)).

**Status at the time:** the simulation was solvable and honest, the perception layer worked
and was measured, and hardware calibration was verified, but no policy grasped reliably yet
(grasp 15%, lift 2.5% after 300k steps of the `easy` stage).

---

## 1. Files

| file | role |
|---|---|
| `so101_lift/so101_calib.py` | tick↔radian bridge. **The only place raw ticks may appear.** |
| `scenes/scene_lift.xml` | table, 30 mm cube with 6 ArUco faces, `wrist` camera only |
| `scenes/so_arm100.xml` | Menagerie model + wrist camera (`fovy` corrected) |
| `so101_lift/sim/rewards.py` | reward/grasp primitives adapted from `so101-nexus` |
| `so101_lift/aruco_pose.py` | cube pose from ArUco. **Shared verbatim by sim and hardware** |
| `so101_lift/sim/lift_env.py` | `SO101LiftEnv` / `SO101Lift-v0` |
| `so101_lift/sim/smoke_test.py` | pre-flight gate, run before every training campaign |
| `so101_lift/training/train_sac.py` | SAC (later also PPO), `easy → mid → full → vision` |
| `so101_lift/training/eval_policy.py` | checkpoint eval + privileged-vs-aruco gap + mp4 |
| `scripts/calibration/signcheck.py` | verifies joint directions against the simulated motion |
| `scripts/calibration/sysid.py` | fits actuator params to real step responses |
| `scripts/calibration/measure_load.py` | characterises `Present_Load` for the observation |
| `so101_lift/deployment/deploy.py` | real-arm rollout. Thin shim by design |

---

## 2. Bugs found and fixed

### 2.1 The reward paid more for *not* finishing

Three of four reward terms were raw state values rather than potential deltas.
Since success terminates the episode, hovering just below the success height
strictly dominated completing the lift. Measured on identical scripted
trajectories (episode return, the summed reward; a correct reward scores the finished lift higher):

| | scripted lift | hover at 7.9 cm |
|---|---|---|
| old reward | 76 | **155** (5/5 seeds) |
| new reward | **1.45** | 0.36 |

Rebuilt on `so101-nexus`'s `_lift_reward` structure (`base_env.py:1091`): weights
sum to 1.0, every sub-goal enters as a potential delta, and a successful terminal
step is lifted to the full budget so it is always the global maximum.

### 2.2 ArUco detection was 100% broken and looked fine

The marker textures rendered **mirrored**, and OpenCV cannot detect a mirrored
marker. `detectMarkers` returned `None` on every frame while the scene looked
perfectly correct to a human. Fixed by reversing the `marker_quad` texcoord
winding in `scenes/scene_lift.xml`.

Two further measured corrections:
- `solvePnP` must be given the **black marker** size (23.84 mm), not the quad
  (29.8 mm) — the PNGs carry a 20% white quiet zone, and passing the quad scales
  every depth estimate by 1.25.
- Subpixel corner refinement roughly halves position error.

### 2.3 The wrist camera FOV was wrong by 1.75× in solid angle

`scenes/so_arm100.xml` inherited `fovy="58"`. The real lens is **32.8°** vertical
(calibration) / 34.7° (spec sheet's 55° diagonal) — two independent sources
agreeing. The sim was roughly twice as generous about seeing the cube:
detection at episode start was 56% at `fovy=58` and 29% at 32.9. Corrected.

### 2.4 The observation contained a sensor that does not exist

Indices 21–22 were per-jaw contact booleans. A Feetech servo reports *load*, not
which pad touches what. Replaced with six normalised actuator forces
(`Present_Load`'s analogue) plus cube yaw `sin`/`cos`. Observation is now
**30-dim and every element is readable on hardware**.

### 2.5 The smoothness penalty taught the policy to freeze

`action_delta_penalty = 0.002` was sized on episode totals. SAC's critic sees
per-step (mean reward per step from the reaching term and from the smoothness penalty):

| | reaching/step | penalty/step |
|---|---|---|
| purposeful approach | **+0.00143** | −0.00036 |
| random exploration | ~0 | **−0.00380** |

From a random start the only visible gradient is "reduce jerk", maximised by not
moving; reaching is unreachable until motion is already coordinated. A 300k run
confirmed it — **zero grasps**, `reaching` negative throughout, `ent_coef`
collapsed 0.476 → 0.005 around a frozen policy. Now zeroed for `easy` only;
smoothness is a transfer property and belongs in `mid`/`full`.

### 2.6 The sysid damping sweep was a no-op

`dof_damping` is **0** for every joint in this model (the viscous term lives in
the actuator's `kv`, set by `dampratio=1`). Scaling zero leaves zero, so every
damping value scored identically and `argmin` returned the first grid entry —
which reads exactly like a parameter pinned at its floor. Now fits actuator `kv`,
and warns when a nominal is zero.

---

## 3. Hardware calibration

### Measured and confirmed

- **Factory tick ranges** match `NOTES` exactly for all six joints, including the
  leader's different gripper min (2050 vs 1900). Disregard the ROM sweep CSVs.
- **`TICK_ZERO`** = factory-range midpoints, confirmed via `scripts/zeropos.py`.
  Rules out the one-tooth (14.4°, 164 tick) horn error that was the highest risk
  in the stack.
- **`SIGN` — and four of six were wrong.** `verify_on_hardware.py` swept each
  joint ~31°:

  | joint | sign | | joint | sign |
  |---|---|---|---|---|
  | `arm_base` | **−1** | | `arm_elbow` | **−1** |
  | `arm_shoulder` | +1 | | `arm_wrist` | **−1** |
  | `arm_bicep` | **−1** | | `arm_gripper` | +1 |

  Left at the previous blanket `+1`, each would have been mirror-imaged on
  hardware while sim looked perfect. `safe_joint_limits()` is unaffected —
  `TICK_ZERO` is the tick midpoint, so both endpoints map to `mid ± halfspan`
  regardless of sign.

### `Present_Load` — measured, and only one channel of six survives

`measure_load.py` on hardware, with the sim-side counterpart measured over 12
scripted grasps. Values are normalised load: in sim, actuator force ÷ force range, where −1 means saturated; on hardware, `Present_Load` as a fraction of full scale, with raw counts in brackets.

| state | sim (`actuator_force/forcerange`) | hardware (`Present_Load`) |
|---|---|---|
| gripper closed on air | −0.007 | +0.047 (48 counts, both runs) |
| gripper holding the cube | **−1.000** (saturated, sd 0.0000) | +0.141 / +0.156 (144 / 160 counts) |

Two mismatches, either of which alone breaks the channel:

- **Sign.** The sim squeezes negative; the register came back unsigned — the
  `0x400` direction bit was never set in any reading.
- **Scale.** The sim gripper drives well past its 3.5 N·m `forcerange`, so its
  load observation *saturates* — it is effectively a **binary grasp flag**, not a
  proportional force. Hardware reaches only 14% of full scale. Fed raw, every
  hardware state reads as ≈0.0, i.e. "not grasping", which is exactly the input
  that took grasping from 9/60 to 0/60 in the ablation.

**The map has a knee, not a slope.** Two runs showed the air endpoint is exactly
repeatable — 0.0469, to the count — while the cube endpoint moved 144 → 160
counts purely from how the cube seats between the pads. *Contact* is reliable;
its *magnitude* is ~11% uncertain. Since the sim channel is binary anyway,
fitting a slope to a moving endpoint would be false precision. So:

```
knee    = air + 0.5*(cube − air)  = 0.1017  (104 counts)
load[5] = −clip((raw − 0.0469) / (knee − 0.0469), 0, 1)
```

Both runs' grasps map to exactly −1.000 and air to −0.007 — the sim values, to
three decimals. A 100+ count separation against a one-count resolution floor
leaves ample margin. (The script first reported "93841× the noise": the 10-bit
register returned an identical count on all 12 reads, collapsing the sample std
to 1e-17. Now floored at one count.)

**Gravity calibration failed, and that is a physical result, not a bad protocol.**
Across 12 static poses the shoulder swept 1.14 N·m of `qfrc_bias` while
`Present_Load` barely moved — R² = 0.027, and the fitted slope was *negative*.
Bicep 0.10, elbow 0.19. A second run reproduced this closely (0.016 / 0.093 /
0.183), so it is the arm, not a noisy sample. The gearbox holds the pose, so the
motor draws little
duty regardless of the torque it is holding; `Present_Load` is a PWM-duty proxy,
not a torque sensor. The five non-gripper channels carry nothing the policy can
use, so `deploy.py` sends **zero** for them — which `obs_load_dropout_p` already
trains against. Do not "fix" this by fitting harder.

### The action → tick chain

```
a ∈ [-1,1]⁶
 → delta = a * 0.08 rad                        # ±4.58° per control step
 → backlash deadband: |delta| < 0.010 → 0      # stiction/gear slop
 → target += delta, clipped to safe_joint_limits()
 → delay queue (measured: 1 step = 50 ms)
 → SIM:      data.ctrl
   HARDWARE: rad_to_ticks(target) → Goal_Position, normalize=False
```

1 tick = 0.0879°. Full-scale action = 52.2 ticks = 4.58°; at 20 Hz that caps
joint speed at 91.6°/s. `arm_base` is the only joint where **hardware** binds
(±1.296 rad vs the model's ±1.92 — 71° narrower); the other five are MJCF-limited.

**Deploy must write raw ticks** (`normalize=False`). The lerobot follower is
`RANGE_0_100`, where one unit is 3.3° on `arm_wrist` and 2.0° on `arm_bicep`.

### Camera

Recalibrated from 141 frames with `CALIB_FIX_K3` + one rejection round. `cy` is the principal point's row in pixels (the image centre is 240), `fx/fy` the focal-length ratio (closer to 1 is better), dFoV the diagonal field of view (closer to the 55° spec is better) and RMS the reprojection error (lower, but see below). Arrows in *before* mark successive earlier calibrations.

| | before | after |
|---|---|---|
| `cy` | 108 → 236.4 | **242.0** (true 240) |
| `fx/fy` | 0.955 | 1.003 |
| dFoV | — | 52.2° (spec 55°) |
| radial curve | non-monotonic | **monotonic** |
| RMS | 2.99 → 2.27 px | 1.61 px |

**Do not chase RMS lower.** Iterating rejection reaches 0.49 px at 45 frames, but
`fx` drifts +3.8%, dFoV walks steadily *away* from the spec sheet, and `cy`
wanders 236→251→234→258. RMS is a lying metric here; the spec-sheet FOV is the
only external check. `--reject-rounds` defaults to 1 for this reason.

### Sysid (from the recorded step-response log, not included in the repository)

Pairs and ranges are domain-randomization bands; scales multiply the model's nominal value.

| param | was (guessed) | fitted |
|---|---|---|
| `action_delay_steps` | (0, 3) | **(1, 1)** — 50 ms, all six joints |
| `joint_friction_scale` | (0.5, 2.5) | **8–16×** |
| `actuator_kv_scale` | n/a (swept the wrong field) | 0.5–2.0× |
| `actuator_kp_scale` | ±30% | 0.6–1.7× (`kp=50` about right) |

`arm_bicep` keeps the worst residual (3.05° vs 0.39–1.01° elsewhere) — the
gravity-loaded joint, matching its +41 tick droop at the zero pose. A scalar `kp`
cannot capture load-dependent sag; that is a model limit, not a bad fit.

**Not yet applied to the MJCF.** Should land before `mid`/`full`.

---

## 4. Perception

`aruco_pose.py` imports neither mujoco nor any hardware SDK; `lift_env` and
`deploy.py` use it unchanged. `_FACE_ROT` was derived numerically from 150
rendered poses against known ground truth — all six faces converged to exact
integer matrices. Deriving them by hand means reasoning about the mirrored
texcoord winding and OpenCV's corner ordering simultaneously.

Accuracy, cube upright across the spawn annulus, external rig camera, 300 poses. *detect* is the share of poses where a marker was found (higher is better); position and yaw errors are against ground truth (lower is better), and p90 is the 90th-percentile position error.

| resolution | detect | position median | p90 | yaw median |
|---|---|---|---|---|
| 640×480 | 64% | 8.98 mm | 13.1 mm | 0.51° |
| 1280×960 | 66% | 3.27 mm | 11.0 mm | 0.14° |

**Wrist camera is far more accurate because it is closer: 0.6–1.7 mm median.**

### The spawn annulus is set by visibility, not reach

IK reaches r = 0.14–0.29 at ±50°, but at the real FOV the region where the cube
is detected 100% of the time at the home pose is only **~15° wide and ~6 cm
deep**. Rotating the home pose slides that cone without widening it. So:

- `spawn_radius = (0.195, 0.255)`, `spawn_angle = ±7.5°`, `home_base_rot = −0.175`
- Result: **98.3% detection at reset, 0.61 mm latch error**, 3% throughput cost

Cube pose is **latched once per episode** — the cube is static until touched, so
one detection is physically sufficient and it sidesteps gripper occlusion during
final approach.

---

## 5. Reward design

```
reach_now = reach_progress(dist, scale=5)          # 1 - tanh(5d)
grasp_now = force ≥ 0.5N both sides AND dot(n_fixed, n_moving) ≤ -0.3
lift_now  = lift_progress(height, scale=5, grasped)
r = 0.25*Δreach + 0.25*Δgrasp + 0.25*Δlift         # all potential deltas
r = r + (1 - r) * success                          # success is always the max
r -= action_delta_penalty * ||a_t - a_{t-1}||
```

- **The grasp predicate requires load and opposition, not just contact.**
  Bilateral contact alone cannot distinguish a pinch from a straddle, where both
  jaws rest on the same face of a cube still supported by the table.
- **Checked and found fine:** using the same tanh scale for a 0.16 m approach and
  a 0.08 m lift *sounds* wrong, but 38% of the range puts the lift term in the
  linear region, so its per-step gradient (0.00396) is actually **stronger** than
  reaching's (0.00143). No change needed.

---

## 6. Training results

`grasp_rate` and `lift_rate` are the fractions of the last 200 training episodes that ended with a firm grasp and that achieved a held lift (higher is better).

| run | config | grasp_rate | lift_rate |
|---|---|---|---|
| `easy` 300k | with smoothness penalty | **0** | 0 |
| `easy2` 300k | penalty removed | **0.15** | 0.025 |

`easy2` turned all three shaping components positive (reaching +1.85e−4,
grasping +2.5e−4, task_objective +1.16e−4) where `easy` had reaching negative
throughout. Throughput: 408 fps at 12 envs, 621 fps for the vision stage with 6
rendering workers.

### Why lift_rate is stuck at 2.5%

Diagnosed on the final checkpoint over 120 episodes:

- The policy holds the jaw at **0.219 rad = 37.7 mm pad separation on a 30 mm
  cube**. It is clamping the *diagonal* (42 mm corner-to-corner), not a face.
- Grip force is **not** the problem — 46 N vs the scripted grasp's 48 N.
- 7 of 9 grasps are lost; median max height 2.2 mm against an 80 mm target.

So the grip is firm but rotationally unstable. Cube yaw is already in the
observation; the policy has not learned to use it. The scripted controller *with*
yaw alignment lifts 92%, so the task is solvable — this reads as undertraining
rather than a reward defect.

---

## 7. Domain randomization

### The load channels are now masked, not randomized

`TaskConfig.load_channels = (0,0,0,0,0,1)`. Sim previously handed the policy six
informative load channels; hardware can produce **one**. Training on five inputs
the robot cannot supply is a guaranteed distribution shift, and dropout is not a
fix for it — a policy that can read shoulder torque 90% of the time will learn to
use it, then meet a robot where it is *always* absent. Masking makes sim and
`deploy.build_obs` produce the same vector by construction.

Verified: while grasping, the observation's load slice is
`[0, 0, 0, 0, 0, −1.000]` in sim, and `map_gripper_load` maps both measured
hardware grasps to −1.000. Identical.

**This invalidates the `easy2` checkpoints as a clean warm start.** They learned
against five channels that are now permanently zero. The observation *dimension*
is unchanged (30), so `--init runs/easy2/final.zip` still loads and is probably
still worth doing — but the policy has to unlearn inputs that no longer vary, and
a flat `grasp_rate` early in `mid` is the expected symptom, not a new bug.

With the scale mismatch now handled by the knee map rather than by noise,
`obs_load_noise` 0.15 → **0.05** and `obs_load_dropout_p` 0.25 → **0.10**. The
remaining risk is a missed read, not a wrong scale. The original 9/60 → 0/60
ablation still stands as the reason the channel matters at all.

Still guessed: `backlash_rad = 0.010` (stiction deadband — 12% of a full-scale
action does nothing on the real arm). `cube_mass`, `cube_friction`,
`table_friction` are plausible but unmeasured.

---

## 8. Open problems

1. **Lift rate.** 2.5%. Needs longer training and/or an incentive toward
   face-aligned grasps. Highest-value item.
2. **Apply the sysid values to the MJCF** before `mid`/`full`, as new nominals
   with a tight band — do not stack the fitted scale and the DR range.
3. **No image-level DR.** Renders are pristine; the real camera has noise, motion
   blur and exposure variation. Detection is 98.3% in sim and will not be on
   hardware.
4. **Hand-eye extrinsics.** `deploy.py` needs `hand_eye.npy`; the wrist camera is
   eye-in-hand so `T_cam_in_base` is FK-dependent. Not yet written.
5. ~~**`Present_Load`.**~~ **Done.** Gripper channel measured and mapped; the
   other five are dead and now send zero. See §3.
6. **`backlash_rad`** unmeasured; needs small alternating steps at the bench.
7. **Sysid protocol limits.** Only ~5 samples land on each transient at 20 Hz;
   sampling at 100 Hz and recording at multiple arm configurations would fix the
   `arm_bicep` residual. Re-running the *same* protocol adds nothing.

---

## 9. Running things

```bash
export MUJOCO_GL=egl

python -m so101_lift.sim.smoke_test --obs aruco            # 12 checks, gate: scripted grasp ≥85%
python -m so101_lift.training.train_sac --stage easy   --steps 300000  --envs 12
python -m so101_lift.training.train_sac --stage mid    --steps 800000  --init runs/easy/final.zip
python -m so101_lift.training.train_sac --stage full   --steps 1500000 --init runs/mid/final.zip
python -m so101_lift.training.train_sac --stage vision --steps 500000  --init runs/full/final.zip
python -m so101_lift.training.eval_policy --ckpt runs/vision/best_model.zip --obs both --video out.mp4

# hardware, in this order
python scripts/calibration/signcheck.py --port /dev/ttyACM1
python scripts/calibration/sysid.py record --port /dev/ttyACM1           # step responses — done
python scripts/calibration/measure_load.py --port /dev/ttyACM0           # Present_Load — done
python -m so101_lift.deployment.deploy --ckpt ... --port /dev/ttyACM1 --camera 0
```

Watch `task/grasp_rate` and `task/lift_rate` separately — flat grasp rate is
approach/alignment; grasp climbing while lift does not is grip geometry or the
`on_table` gate. `reward/*` decomposes the return into the same facets the reward
is built from; that decomposition is what makes a farmed shaping term visible.

## 10. Validation ladder

Do not jump from sim to closed-loop hardware:

1. Drive the real arm by hand, mirror in MuJoCo, confirm they agree. If they
   don't, stop — it is a units or sign bug, not an RL problem.
2. Sim2sim: retrain or replay under a different solver/contact config.
3. Open-loop replay of a sim trajectory at low torque limits; compare per-joint
   tracking error (< 0.05 rad) before any closed-loop run.
4. Closed-loop with a kill switch and reduced workspace bounds.

If sim success is >90% and real is <20%, do not tune the policy — that ratio
almost always means a systematic interface bug, not a physics gap.
