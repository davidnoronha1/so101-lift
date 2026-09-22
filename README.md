# so101_lift — sim2real cube-lift env for `custom_arm_follower_v1`

MuJoCo/Gymnasium environment for grasp-and-lift RL on the custom SO-101 arm, built on the
Menagerie `trs_so_arm100` model. Geometry is inherited from the SO-ARM100 CAD;
everything that differs on this arm (motor IDs, tick ranges, normalization mode,
joint naming) lives in `so101_calib.py`.

Licensed Apache-2.0 (see `LICENSE`). `so_arm100.xml`/`assets/*.stl` derive from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)'s
`trs_so_arm100`, and `rewards.py` is vendored from the sibling `so101-nexus`
project — both Apache-2.0. Development session notes (not needed to run
anything) are archived under `docs/dev-log/`.

## Install

```bash
pip install -r requirements.txt   # lerobot[full] is hardware-only; skip it for sim-only work
export MUJOCO_GL=egl              # or osmesa; required for render()
python so101_calib.py              # prints safe limits, runs round-trip self-test
```

## Files

| file | role |
|---|---|
| `so101_calib.py` | tick↔radian bridge. **The only place raw ticks may appear.** |
| `scene_lift.xml` | table, 30 mm cube with 6 ArUco faces. **Only camera is `wrist`** |
| `so_arm100.xml` | Menagerie model + wrist camera |
| `rewards.py` | reward/grasp primitives vendored from `so101-nexus` |
| `aruco_pose.py` | cube pose from ArUco. Shared verbatim by sim and hardware |
| `lift_env.py` | `SO101LiftEnv` / `SO101Lift-v0` |
| `train_sac.py` | SAC/PPO with easy→mid→full DR curriculum (despite the name, `--algo ppo` is what produced the shipped checkpoint) |
| `eval_policy.py` / `smoke_test.py` | evaluate a checkpoint / pre-flight sanity checks, sim-only |
| `deploy.py` / `deploy_hybrid.py` / `demo.sh` | run a trained policy on the real arm |
| `hardware_setup/` | bring a **new physical arm** up from zero — camera intrinsics, zero pose, tick ranges. See below. |
| `calibration/` | ongoing per-arm calibration/characterisation, run on an arm already brought up. See below. |
| `diagnostics/` | one-off investigation/ablation scripts behind specific reward/DR/training design decisions — not required to run anything, kept so those decisions can be independently re-checked on a new setup. |
| `docs/` | narrative write-ups (`STORY.md`, `TRAINING.md`, `RL.md`, `SIM_PT1.md`) and `docs/dev-log/` (raw session notes, not needed to run anything). |

## Bringing up a new arm

Run these once per physical arm, in order, before trusting any of the hardcoded
constants in `so101_calib.py` / `lift_env.py` for that arm. All commands assume
you `cd` to the repo root first.

1. `hardware_setup/calibrate_camera.py` — camera intrinsics → `hardware_setup/calibration.npz`
   (checkerboard; needed by `calibration/hand_eye.py`, `deploy.py`, `calibration/marker_view.py`,
   `calibration/check_localization.py`).
2. `hardware_setup/rangetest.py` / `hardware_setup/log_range_of_motion.py` — sweep each joint,
   confirm/measure factory tick ranges against `hardware_setup/NOTES.md`.
3. `hardware_setup/midpt_calib.py` + `hardware_setup/zeropos.py` — find and confirm the tick
   set that lands the arm in the sim's zero pose (`TICK_ZERO`).
4. `calibration/signcheck.py` — measure per-joint `SIGN`. **Use this, not
   `calibration/verify_on_hardware.py`'s sign result** — `verify_on_hardware.py` asks a human to
   judge direction from a written sentence, which was wrong on 3/6 joints on this arm;
   `signcheck.py` asks a frame-independent physical question instead and is the corrected method.
5. `calibration/sysid.py` — fit `kp`/damping/friction/latency from real step responses;
   `calibration/kp_sweep.py` checks which joints' `kp` is actually identified by that fit vs.
   tie-breaking on a flat optimum.
6. `calibration/measure_backlash.py` — per-joint commanded-delta deadband.
7. `calibration/hand_eye.py` — eye-in-hand extrinsics (wrist camera → gripper frame) →
   `calibration/hand_eye.npy`.
8. `calibration/fk_audit.py` — check the real base-mounting height against `scene_lift.xml`'s
   assumed z=0 plane; feeds `TaskConfig`'s riser-height constant.
9. `calibration/check_deploy_limits.py` / `calibration/check_localization.py` — sanity-check
   the collision guard and the composed FK+hand-eye+intrinsics localization before running
   `deploy.py` live.

For deeper re-derivation of design decisions (not per-arm constants) see `diagnostics/` —
e.g. `diagnostics/align_check.py` (does the alignment reward term separate a face grasp from
a diagonal one), `diagnostics/img_dr_bias.py`/`img_dr_check.py` (does image DR bias the
detected cube pose), `diagnostics/ablate_mid.py`/`diagnostics/sweep_mid_dr.sh` (which DR
component actually costs the most).

Update the constants these scripts report (`JOINTS`/`SIGN`/`TICK_LO`/`TICK_HI` in
`so101_calib.py`; DR ranges and `base_riser_mm` in `lift_env.py`) by hand — none of this is
read from the JSON/NPZ files at runtime, it's baked into the source as measured constants
with a citation comment.

## Quick start

```bash
python train_sac.py --stage easy --steps 300000
python train_sac.py --stage mid  --steps 800000  --init runs/easy/final.zip
python train_sac.py --stage full --steps 1500000 --init runs/mid/final.zip
```

Watch `task/grasp_rate` and `task/lift_rate` separately in TensorBoard. If grasp
rate is flat, the problem is approach/alignment. If grasp rate climbs but lift
rate does not, the problem is grip force or the `on_table` gate.

## Included model

`runs/CB_pixlift_from_scratch/` holds the best checkpoint from the current
best-performing training run (`best_model.zip` + `best_vecnormalize.pkl`,
PPO, from-scratch with a success-gated lift curriculum, 0.85 held-lift rate
in sim; see `docs/STORY.md` and `docs/TRAINING.md` for the full run history). Not yet
validated on hardware. All other run directories, checkpoints, and training
logs are excluded from this repo — see `.gitignore`.

---

## Findings from validating against your hardware notes

**1. `arm_base` is 71° narrower on hardware than in the stock model.**

| joint | MJCF | hw span (rad) | sim span (rad) | |
|---|---|---|---|---|
| arm_base | Rotation | 2.592 | 3.840 | **hw 71° narrower** |
| arm_shoulder | Pitch | 3.623 | 3.494 | ok |
| arm_bicep | Elbow | 3.387 | 3.314 | ok |
| arm_elbow | Wrist_Pitch | 3.514 | 3.320 | hw 11° wider |
| arm_wrist | Wrist_Roll | 5.886 | 5.580 | hw 18° wider |
| arm_gripper | Jaw | 2.470 | 1.924 | hw 31° wider |

`safe_joint_limits()` returns the intersection and the env applies it to both
`jnt_range` and `actuator_ctrlrange` at load. Without this, the policy learns
base rotations the arm cannot reach.

**2. The workspace faces −Y, not +X.** The base body sits at
`pos="0 -0.0452 0.0165"`; at home the grasp point is ≈ `(-0.03, -0.24, 0.12)`.
Cube spawn is therefore an annulus centred on `-π/2`. Verified reachable by
damped-least-squares IK at grasp height: 11/11 across ±50°, r = 0.14–0.29 m.
The `arm_base` limit caps sweep at ±74°, so ±50° leaves margin.

**3. Joint naming is offset by one from SO-100/101.** `arm_elbow` (ID 14) is the
**wrist flex** joint; `arm_bicep` (ID 13) is the elbow. Swapping these produces a
policy that looks correct in sim and folds the arm into the table on hardware.

**4. Leader/follower gripper bias = 0.230 rad (13.2°).** Leader min is 2050
ticks, follower 1900. A leader reading of 0 commands the follower 13.2° further
closed than the leader physically was. `gripper_leader_bias_rad()` returns this;
subtract it from teleop demo gripper targets or the policy learns it as truth.

**5. Do not use `RANGE_0_100` as an action space.** One unit is 3.3° on
`arm_wrist` and 2.0° on `arm_bicep`, so identical exploration noise produces
unequal physical motion per joint, and the mapping silently changes if the
calibration file changes. `ticks_to_norm100()` exists only for lerobot interop.

---

## Unmeasured quantities — fix before trusting any transfer

These are placeholders chosen to be plausible, not measured:

- ~~**`TICK_ZERO`**~~ — **RESOLVED.** `hardware_setup/zeropos.py` drives the arm to the
  factory-range midpoints as raw ticks; that is the set that lands the arm in
  the sim's zero pose. The one-tooth (14.4°, 164 tick) failure mode is ruled
  out. The factory tick ranges themselves are also confirmed good; disregard the
  ROM sweep CSVs. **Per-joint `SIGN` is still unverified.**
- **`DRConfig` actuator ranges** (`kp` ±30%, damping/friction 0.5–2.5×) — fit
  these from real STS3215 step responses with `sysid.py`. There is already
  evidence they are wrong: in `hardware_verification.json` the steady-state
  settle error at the zero pose is **+41 ticks on `arm_bicep` and +33 on
  `arm_shoulder`** (3.6° and 2.9°) against ≤2 ticks on the three joints that
  carry no weight. That is gravity droop against a finite `kp`, i.e. the real
  servo is softer than the MJCF's `kp=50`, and it is a per-joint effect the
  current uniform ±30% band does not represent.
- **`action_delay_steps=(0,3)`** — measure true command→motion latency on your
  serial bus at 6 servos.
- **`backlash_rad=0.010`** — measure gearbox slop directly.
- ~~**Camera intrinsics**~~ — **RESOLVED.** `hardware_setup/calibrate_camera.py` now fixes k3,
  reports FOV against the spec sheet, and rejects outlier frames. 126/141
  frames: `cy=242.0` (true 240), `fx/fy=1.003`, monotonic radial curve, 52.2°
  diagonal against a 55° spec. RMS is 1.61 px and should stay there — see the
  `calibrate_with_rejection` docstring for why chasing it lower makes the
  calibration worse.
- ~~**Wrist camera FOV**~~ — **RESOLVED.** `fovy` corrected 58 → 32.8 in
  `so_arm100.xml`. Calibration (32.8° vertical) and the spec sheet (55°
  diagonal → 34.7° vertical) agree independently; the inherited Menagerie value
  was wrong by ~1.75x in solid angle.
- **Wrist camera extrinsics.** Eye-in-hand, so `T_cam_in_base` is FK-dependent
  and must be solved (`cv2.calibrateHandEye`) against a table anchor marker.
- ~~**Per-joint `SIGN`**~~ — **RESOLVED, and it was wrong.** `verify_on_hardware.py`
  swept each follower joint ~31° and recorded the physical direction
  (`hardware_verification.json`). **Four of six were the opposite of the
  previous blanket `+1`:** `arm_base`, `arm_bicep`, `arm_elbow`, `arm_wrist` are
  all `-1`. Left unmeasured, each would have been mirror-imaged on hardware
  while sim looked perfect. `safe_joint_limits()` is unaffected — `TICK_ZERO` is
  the tick midpoint, so both endpoints map to `mid ± halfspan` regardless of
  sign — so nothing about the trained policy changes; only the deploy-time
  tick↔rad direction does.

## ArUco perception — measured, not assumed

The markers rendered **mirrored** until the `marker_quad` texcoord winding was
fixed in `scene_lift.xml`; OpenCV cannot detect a mirrored marker, so
`detectMarkers` returned `None` on every frame while the scene looked perfectly
correct to a human. Two further things `aruco_pose.py` gets right because they
were measured:

- `solvePnP` must be given the **black marker** size (23.84 mm), not the quad
  size (29.8 mm). The PNGs carry a 20% white quiet zone; passing the quad scales
  every depth estimate by 1.25.
- Subpixel corner refinement is on by default. It roughly halves position error.

Accuracy against MuJoCo ground truth, cube upright on the table across the spawn
annulus, 300 poses, external rig camera:

| resolution | detect rate | position median | p90 | yaw median |
|---|---|---|---|---|
| 640×480 | 64% | 8.98 mm | 13.1 mm | 0.51° |
| 1280×960 | 66% | **3.27 mm** | 11.0 mm | 0.14° |

`DRConfig.obs_cube_noise_m = 0.004` is about right for the median at 1280×960
but understates the tail — the error distribution is heavier than Gaussian.
`_FACE_ROT` in `aruco_pose.py` was derived numerically from 150 rendered poses
rather than by hand; all six faces converged to exact integer matrices.

## Design notes

- **Action = joint delta in radians**, not Cartesian. Cartesian explores better,
  but needs an IK layer whose failure modes differ between sim and hardware.
  Joint deltas map 1:1 onto an STS3215 position command and stay auditable.
- **Every sub-goal enters the reward as a potential delta**, never as a raw
  state value. Reaching, grasping and lifting are each a strict subset of
  success's completion surface, so a raw term pays out every step forever and
  the policy learns to park in a high-potential state. The earlier version of
  this env did exactly that: measured over an episode, grasping the cube and
  hovering just below the success height returned **155** against **76** for
  actually completing the lift, in 5/5 seeds. Structure now follows
  `so101-nexus`'s `MuJoCoPickLift-v1`
  (`so101-nexus/src/so101_nexus/mujoco/base_env.py:1091`), whose weights sum to
  1.0 and whose terminal step is lifted to the full budget, so success is always
  the global maximum. Current ordering: scripted lift **1.45**, hover **0.36**,
  random **−0.66**.
- **Grasp requires load and opposition, not just contact.** Both jaw sets must
  carry ≥0.5 N of normal force *and* their force-weighted contact normals must
  oppose (`dot ≤ −0.3`). Bilateral contact alone cannot distinguish a pinch from
  a straddle, where both jaws rest on the same face of a cube still supported by
  the table — which bears no load but unlocks the whole lift term.
- **The smoothness penalty is sized against measurements.** At 0.002 it bills a
  scripted grasp 0.029 and random flailing 0.61. At the obvious-looking 0.01 the
  ratio is identical but random exploration costs 3.07, an order of magnitude
  more than the entire telescoped reach potential (0.21), so the policy learns
  to stop moving before it learns to reach.
- **`control_hz` defaults to 20** and must equal your deploy rate. LeRobot's
  HIL-SERL real-robot config defaults to 10.

## Original build order (historical — all three now exist)

1. `calibration/verify_on_hardware.py` — measure `TICK_ZERO` and per-joint sign.
2. `calibration/sysid.py` — fit `kp` / `damping` / `frictionloss` / `armature` / latency
   from real step responses, then narrow the DR ranges around the fitted values.
3. `deploy.py` — real-arm rollout. A thin shim: read ticks → `ticks_to_rad` → policy →
   `rad_to_ticks` → write.

## Validation ladder

Do not jump from sim to closed-loop hardware:

1. Drive the real arm by hand, mirror in MuJoCo, confirm they agree. If they
   don't, stop — it's a units or sign bug, not an RL problem.
2. Sim2sim: retrain or replay under a different solver/contact config.
3. Open-loop replay of a sim trajectory on hardware at low torque limits;
   compare per-joint tracking error. Isolates actuator gap from policy gap.
4. Closed-loop with kill switch and reduced workspace bounds.

If sim success is >90% and real is <20%, do not tune the policy — that ratio
almost always means a systematic interface bug, not a physics gap.
