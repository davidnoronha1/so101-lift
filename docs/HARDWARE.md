Custom SO-101 Arm — hardware & CLI notes
========================================

Robot types
-----------
This arm is NOT a stock so100_follower/so101_follower. For LeRobot CLI use
(teleoperation, recording) it needs custom robot/teleoperator classes in a
LeRobot fork, which are not part of this repository. In these notes they are
called:

  --robot.type=custom_arm_follower_v1     (follower arm)
  --teleop.type=custom_arm_leader_v1      (leader arm)

The code in this repository does not need them: it talks to the servos
directly through lerobot's FeetechMotorsBus (so101_lift/deployment/servos.py).

Power supply
------------
- Voltage: 12V
- Max current draw: ~2A
Undersized supplies will brown out under load (esp. shoulder/bicep joints
moving together) — don't power these off a USB port or a <2A 12V adapter.

Motors
------
Both arms use 6x Feetech STS3215 servos, IDs 11-16 (not the stock 1-6 used
by SO-100/101). Joint names differ from SO-100/101 too:

  ID   Joint name      SO-100/101 equivalent
  11   arm_base        shoulder_pan
  12   arm_shoulder     shoulder_lift
  13   arm_bicep        elbow_flex
  14   arm_elbow        wrist_flex
  15   arm_wrist        wrist_roll
  16   arm_gripper      gripper

All six joints are normalized on MotorNormMode.RANGE_0_100 (unlike SO-101,
which uses degrees for the arm joints and 0-100 only for the gripper).

Factory default position limits (raw motor ticks)
--------------------------------------------------
These are baked in as the default calibration whenever no per-arm
calibration file exists yet under ~/.cache/huggingface/lerobot/calibration/.
Interactive calibration (self.calibrate()) is currently disabled in
connect() for both arms — see custom_arm_follower.py / custom_arm_leader.py.

Follower (custom_arm_follower_v1):
  arm_base       (ID 11): 1200 - 2890
  arm_shoulder   (ID 12):  286 - 2648
  arm_bicep      (ID 13): 1786 - 3994
  arm_elbow      (ID 14):  129 - 2420
  arm_wrist      (ID 15):  103 - 3940
  arm_gripper    (ID 16): 1900 - 3510

Leader (custom_arm_leader_v1):
  arm_base       (ID 11): 1200 - 2890
  arm_shoulder   (ID 12):  286 - 2648
  arm_bicep      (ID 13): 1786 - 3994
  arm_elbow      (ID 14):  129 - 2420
  arm_wrist      (ID 15):  103 - 3940
  arm_gripper    (ID 16): 2050 - 3510   <- differs from follower (1900-3510)

Note arm_wrist is the only full-turn joint (its range spans almost the
full 0-4095 tick resolution); the other five joints have a bounded range
of motion.


================ Calibration Result ================
Images used     : 42 / 42
Image size      : 640 x 480
Camera matrix   :
[[646.7350138    0.         301.48175654]
 [  0.         677.34898558 108.02799824]
 [  0.           0.           1.        ]]
Distortion      : [-0.04795332 -0.03597438 -0.04799008  0.00217365  0.06719873]
Reprojection err: 2.9941 px
Saved to        : calibration.npz
=====================================================
