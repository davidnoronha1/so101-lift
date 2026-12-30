# Hardware notes

The arm is an SO-101-style follower built on Feetech STS3215 servos, but it is not a stock `so100_follower` / `so101_follower`: servo IDs, joint names, normalization and tick ranges all differ.

## Robot types

For LeRobot CLI use (teleoperation, recording) the arm needs custom robot and teleoperator classes in a LeRobot fork, which are not part of this repository. In these notes they are called:

```text
--robot.type=custom_arm_follower_v1     (follower arm)
--teleop.type=custom_arm_leader_v1      (leader arm)
```

The code in this repository does not need them: it talks to the servos directly through LeRobot's `FeetechMotorsBus` ([servos.py](../so101_lift/deployment/servos.py)).

## Power supply

- Voltage: 12 V
- Maximum current draw: about 2 A

Undersized supplies brown out under load, especially when the shoulder and bicep joints move together. Do not power the arm from a USB port or a 12 V adapter rated below 2 A.

## Motors

Both arms use six Feetech STS3215 servos with IDs 11–16 (not the stock 1–6 used by SO-100/101). Joint names differ from SO-100/101 too:

| ID | Joint name | SO-100/101 equivalent |
| --- | --- | --- |
| 11 | `arm_base` | `shoulder_pan` |
| 12 | `arm_shoulder` | `shoulder_lift` |
| 13 | `arm_bicep` | `elbow_flex` |
| 14 | `arm_elbow` | `wrist_flex` |
| 15 | `arm_wrist` | `wrist_roll` |
| 16 | `arm_gripper` | `gripper` |

All six joints are normalized with `MotorNormMode.RANGE_0_100` (stock SO-101 uses degrees for the arm joints and 0–100 only for the gripper).

## Default position limits (raw ticks)

The custom LeRobot classes use these as the default calibration whenever no per-arm calibration file exists under `~/.cache/huggingface/lerobot/calibration/`; interactive calibration is disabled in those classes.

| Joint | Follower | Leader |
| --- | --- | --- |
| `arm_base` (11) | 1200–2890 | 1200–2890 |
| `arm_shoulder` (12) | 286–2648 | 286–2648 |
| `arm_bicep` (13) | 1786–3994 | 1786–3994 |
| `arm_elbow` (14) | 129–2420 | 129–2420 |
| `arm_wrist` (15) | 103–3940 | 103–3940 |
| `arm_gripper` (16) | 1900–3510 | **2050**–3510 |

`arm_wrist` is the only joint whose range spans almost the full 0–4095 tick resolution; the other five have a bounded range of motion.

The tick↔radian conversion, joint signs and the tighter deployment envelope used by this project live in [so101_calib.py](../so101_lift/so101_calib.py).

## Wrist camera calibration

Output of [calibrate_camera.py](../scripts/hardware_setup/calibrate_camera.py) for the wrist camera used here (42 of 42 checkerboard images used, 640 × 480):

```text
Camera matrix:
[[646.7350138    0.         301.48175654]
 [  0.         677.34898558 108.02799824]
 [  0.           0.           1.        ]]
Distortion: [-0.04795332 -0.03597438 -0.04799008  0.00217365  0.06719873]
Reprojection error: 2.9941 px
```

The calibration file itself (`calibration/calibration.npz`) is machine-specific and not tracked in git; regenerate it with `calibrate_camera.py --out calibration/calibration.npz`.
