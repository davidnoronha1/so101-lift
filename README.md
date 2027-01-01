# so101-lift

Sim-to-real reinforcement learning for a low-cost six-servo arm: a PPO policy trained in MuJoCo learns to pick up a 30 mm cube and hold it **8 cm above its starting height**, then runs on the physical arm with a wrist camera and ArUco markers locating the cube.

The arm is an SO-101-style follower (Feetech STS3215 servos) with its own servo IDs, joint naming and tick ranges; [docs/HARDWARE.md](docs/HARDWARE.md) lists the differences from a stock SO-101.

**[Live demo](https://so101-lift.neswk.workers.dev):** place the cube and watch CB run in your browser. MuJoCo runs as WebAssembly and the policy runs in JavaScript ([web/](web/), built by [scripts/web/](scripts/web/)). The page also has a video of a physical pick-and-lift.

**Tech stack:** Python, MuJoCo, Gymnasium, Stable-Baselines3 (PPO/SAC), PyTorch, OpenCV (ArUco, camera and hand-eye calibration), LeRobot's Feetech motor bus for hardware.

![Three frames from a MuJoCo rollout showing the open gripper above the cube, the jaws closing around it, and the cube held clear of the table](docs/images/cb-lift.jpg)

*One rollout of the shipped PPO policy, CB, from left to right: approach, grasp, held lift. The cube finished 94 mm above its starting height. The translucent green dot is a fixed visual marker in the scene file; it is not the lift target and the reward never reads it.*

**How well does it work?** CB achieved **85.3% held-lift success** across 150 simulated trials covering 25 cube positions, with a mean terminal lift of 93 mm. A trial counts as a *held lift* when both jaws grip the cube and it stays more than 80 mm above its starting height for 5 consecutive control steps (0.25 s); higher is better. *Terminal lift* is the cube's height above its start when the episode ends, averaged over all 150 trials, failures included. That benchmark supplied the initial cube pose from the simulator. The earlier hybrid controller demonstrated a physical pick-and-lift using a learned grasp and a scripted lift. A hardware success rate for CB is still unreported. [Training results](docs/TRAINING.md) · [Engineering challenges](docs/CHALLENGES.md)

## How the arm decides what to do

The camera answers “where is the cube?” once, before the reach. After that, the controller reads the joints on every step. This lets the gripper pass in front of the marker without losing its target.

```mermaid
flowchart TD
    S["Simulation · cube pose at reset"] --> O["30-value observation"]
    C["Hardware · wrist image at start"] --> V["ArUco + camera calibration + arm kinematics"]
    V --> O
    J["Current joint state and gripper position"] --> O
    O --> N["Normalize using CB's saved statistics"]
    N --> P["PPO policy · six joint deltas at 20 Hz"]
    P --> M["Training · MuJoCo moves the arm and scores the lift"]
    P --> H["Deployment · filter and check targets, then command servos"]
    M --> J
    H --> J
```

**Perception.** Each face of the cube carries an ArUco marker. The detector estimates the cube pose relative to the camera. Hand-eye calibration locates the camera on the gripper, and the measured joint angles locate the gripper relative to the base. Together these give the policy a cube position and yaw in the arm’s coordinate frame. The simulator can use either its known cube pose or the same image detector. [Pose estimator](so101_lift/aruco_pose.py) · [Hand-eye calibration](scripts/calibration/hand_eye.py)

<img src="calibration/home_wristcam.png" alt="Simulated wrist-camera view at home, with markers visible on two cube faces" width="360">

*The simulated wrist camera at home. Each black square is one face's ArUco marker inside its white border, and the grey shape at lower left is part of the gripper. Either visible face can identify the cube before the arm descends.*

**Policy and training.** The observation contains joint angles, velocities, load channels (zeroed for CB), gripper position and opening, cube position and yaw, and the offset from gripper to cube. PPO outputs one small move per joint, capped at 0.03 radians per control step for CB. During training, MuJoCo checks for opposing forces on the two jaws and measures how far the cube rises. A held lift earns task success. [Gymnasium environment](so101_lift/sim/lift_env.py) · [Trainer](so101_lift/training/train_sac.py)

**Hardware control.** The deployment loop pairs the policy with its saved observation statistics, checks proposed targets against joint limits and simulated collisions, then converts radians to servo ticks. The demo smooths the commands and keeps the jaw clamped once it closes on the cube. CB controls the arm throughout the lift. [Calibration and units](so101_lift/so101_calib.py) · [Deployment loop](so101_lift/deployment/deploy.py) · [Demo settings](scripts/deployment/demo.sh)

## What changed between the first grasp and the learned lift?

Training runs are named with two-letter IDs (BA … CE) in the order they were started; [TRAINING.md](docs/TRAINING.md) lists them all.

1. **The gripper folded into the upper arm.** Each joint could be within its limits while two links still collided. We taught the simulator to end an episode on that collision and gave the policy a simpler first objective, a firm, sustained grasp. Run BH recorded zero collisions in 60 simulation trials. On hardware it reached the table about 24 mm beside the cube. [Details](docs/CHALLENGES.md#1-the-gripper-folded-into-its-own-arm)

2. **The real table and the simulated table were at different heights.** We replayed the miss in simulation and measured the physical gripper at known poses. The base sat about 15 mm higher than the model assumed. Early retrains appeared to hit a ceiling even after we lowered the virtual table. MuJoCo was still resolving contact against the old plane. Recomputing its model constants made the physics match the intended geometry. [Physical measurements](docs/CHALLENGES.md#3-the-arm-base-sat-higher-than-the-model) · [Contact-plane diagnosis](docs/CHALLENGES.md#5-a-bias-is-not-a-variance-problem-and-the-table-was-not-where-the-code-said)

3. **The servos lagged behind successive targets.** Extra training variation did little for a miss that kept landing on the same side. In the grasp controller, waiting for the arm to approach each target cut the lateral error from about 25 mm to 5–6 mm. With a reliable grasp, a scripted upward motion produced the first end-to-end hardware lift. That controller is preserved in [deploy_hybrid.py](so101_lift/deployment/deploy_hybrid.py). [Details](docs/CHALLENGES.md#5-a-bias-is-not-a-variance-problem-and-the-table-was-not-where-the-code-said)

4. **A policy that had mastered grasping struggled to discover lifting.** Five attempts to extend the grasp policy fell short. We trained reach, grasp, and lift together from scratch and let recent success determine the difficulty. The first target was 5 mm. Once success reached 50% over at least 150 recent episodes, the target rose by 7.5 mm, up to 80 mm. CB reached the full target after roughly 502,000 training steps. Later attempts to square the grasp or reduce jitter scored below CB, so CB remains the shipped checkpoint. [Curriculum and run comparisons](docs/TRAINING.md) · [All engineering challenges](docs/CHALLENGES.md)

## Where the code lives

| Package | Responsibility |
| --- | --- |
| [sim](so101_lift/sim/) | MuJoCo environment, task configuration, rewards and smoke checks |
| [training](so101_lift/training/) | SAC and PPO training, curriculum callbacks, checkpoint loading and evaluation |
| [deployment](so101_lift/deployment/) | Learned and hybrid controllers, camera preflight, servo commands and collision checks |

Bench commands live under [scripts/](scripts/), grouped into hardware setup, calibration, deployment, and diagnostics. The MuJoCo XML files are in [scenes/](scenes/), and rig measurements are in [calibration/](calibration/).

The two sides share [joint calibration](so101_lift/so101_calib.py), [cube detection](so101_lift/aruco_pose.py), and the [30-value observation layout](so101_lift/observation.py). Run package commands with `python -m` from the repository root.

## Run it in simulation

From the repository root, in a Python environment with the project dependencies:

```bash
# Install the simulation packages. LeRobot is used by the hardware tools.
python -m pip install -r <(sed '/^lerobot\[/d' requirements.txt)
export MUJOCO_GL=egl

python -m so101_lift.so101_calib                     # Check joint limits and tick/radian conversion
python -m so101_lift.sim.smoke_test --obs privileged    # Exercise the simulated task and reward
python -m so101_lift.sim.smoke_test --obs aruco         # Include the wrist camera and marker detector
```

To start a new PPO experiment, install TensorBoard for training logs and run the easy stage. This is a starter run. The shipped CB used the height curriculum and settings described above.

```bash
python -m pip install tensorboard
python -m so101_lift.training.train_sac --algo ppo --stage easy --steps 300000
```

Run the held-lift benchmark with the same 150 simulated trials reported above.

```bash
python -m so101_lift.training.benchmark
```

CB’s [checkpoint and normalization statistics](runs/CB_pixlift_from_scratch/) belong together. The standalone [evaluation script](so101_lift/training/eval_policy.py) loads SAC checkpoints. Both deployment controllers use the [checkpoint loader](so101_lift/training/policy.py) to apply CB’s saved statistics.

### Diagnostics

```bash
python scripts/diagnostics/image_dr.py
python scripts/diagnostics/score_policy.py runs/CB_pixlift_from_scratch/best_model.zip --sweep
```

The first command measures how image randomization affects ArUco detection. The second compares a fixed checkpoint across mid-stage domain randomization settings. Use the benchmark above to reproduce CB’s reported result. To run the mid-stage training ablation with the smoothness penalty disabled, pass `--stage mid --action-delta-penalty 0` to the trainer.

## Run it on a physical arm

Install the full [requirements](requirements.txt), including LeRobot. Calibration values in this repository describe one particular arm and camera mount.

1. **Measure the arm and camera.** Use the [hardware setup tools](scripts/hardware_setup/) for camera intrinsics, joint ranges, and the zero pose. Save the camera intrinsics with `--out calibration/calibration.npz`. Confirm each joint’s direction with [signcheck.py](scripts/calibration/signcheck.py).
2. **Match the simulator to the rig.** Measure [servo response](scripts/calibration/sysid.py), [backlash](scripts/calibration/measure_backlash.py), the [camera-to-gripper transform](scripts/calibration/hand_eye.py), and [base height](scripts/calibration/fk_audit.py). Apply the measured joint constants in [so101_calib.py](so101_lift/so101_calib.py) and model settings in [config.py](so101_lift/sim/config.py).
3. **Check the composed system.** Verify [localization](scripts/calibration/check_localization.py) against a known cube position and run the [collision-limit checks](scripts/calibration/check_deploy_limits.py).
4. **Run the demo.** Review the interpreter path, serial port, camera index, marker size, and calibration paths in [scripts/deployment/demo.sh](scripts/deployment/demo.sh). Place the cube about 22 cm straight ahead. On a calibrated rig, `./scripts/deployment/demo.sh` homes the arm and sends live motor commands.

Deployment writes timestamped logs to `logs/deploy/` (ignored by git). Model checkpoints live in `runs/`; only the shipped CB checkpoint is committed.

## Further reading

- [docs/CHALLENGES.md](docs/CHALLENGES.md): the sim-to-real problems in the order they were hit, and what fixed them
- [docs/TRAINING.md](docs/TRAINING.md): the shipped policy, domain randomization, curriculum and full run history
- [docs/RL.md](docs/RL.md): PPO, the reward function and every training hyperparameter explained
- [docs/SIMULATION.md](docs/SIMULATION.md): simulation bring-up notes (reward, perception and calibration bugs, hardware measurements)
- [docs/HARDWARE.md](docs/HARDWARE.md): servo IDs, joint names, tick ranges and power requirements of this arm
- [scripts/diagnostics/](scripts/diagnostics/): diagnostic and ablation scripts

## License and credits

[Apache 2.0](LICENSE). The arm geometry and meshes derive from the SO-ARM100 model in [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). The [reward primitives](so101_lift/sim/rewards.py) come from the Apache-2.0 `so101-nexus` project.
