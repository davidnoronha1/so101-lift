"""
Tick <-> radian bridge for custom_arm_follower_v1.

This is the ONLY place raw motor ticks are allowed to appear. Everything
downstream -- sim, policy, logging -- speaks radians. See README for why.

The factory tick ranges come from the arm notes (../NOTES) and are confirmed
good. TICK_ZERO is confirmed on hardware via scripts/zeropos.py -- see the
comment there. The per-joint SIGN column is CONFIRMED on hardware by signcheck.py
(2026-08-07, clean on all six); see the long note above JOINTS before touching it.
"""
from __future__ import annotations

import numpy as np

TICKS_PER_REV = 4096
TICK2RAD = 2.0 * np.pi / TICKS_PER_REV

# ---------------------------------------------------------------------------
# Joint table. Order here defines the canonical joint ordering used everywhere.
#
#   joint name     : name in custom_arm_follower_v1
#   motor_id      : Feetech STS3215 bus ID
#   mjcf          : joint/actuator name in the Menagerie so_arm100 MJCF
#   so101         : upstream SO-100/101 equivalent, for cross-referencing
#   tick_lo/hi    : factory default position limits (raw ticks)
#   sign          : +1 if increasing ticks == increasing MJCF joint angle
#
# NOTE the custom naming is offset by one relative to SO-101: `arm_elbow` is the
# WRIST FLEX joint, not the elbow. `arm_bicep` is the elbow. Getting this wrong
# is the single easiest way to produce a policy that looks fine in sim and
# folds the arm into the table on hardware.
# ---------------------------------------------------------------------------
#
# SIGN IS VERIFIED -- signcheck.py came back clean on every joint, 2026-08-07,
# via `rad_to_ticks -> servo -> arm` (the same path deploy.py uses). Record in
# signcheck.json. Read the history below before ever changing the last column.
#
# Three hardware sign checks, and only the third is worth anything:
#
#   verify_on_hardware.py -> hardware_verification.json  -1 -1 +1 -1 -1 +1
#   signcheck.py v1       -> signcheck_v1_render.json    +1 +1 +1 +1 +1 +1
#   signcheck.py v2       -> signcheck.json              -1 +1 +1 +1 +1 +1  <-- this
#
# NEITHER of the first two was a measurement. verify_on_hardware.py logged
# `commanded_delta_ticks` and `encoder_delta_ticks` -- which always agree, since
# the encoder follows the command by construction -- and then took `measured_sign`
# from a human answering y/n to a PROSE description ("the gripper swings toward
# the arm's LEFT"). v1 took it from a human answering y/n to a RENDERED IMAGE
# ("did the arm move the same way as the sim?"), which for arm_wrist meant
# judging a 30 deg ROLL from a grasp point that translates 1.0 cm.
#
# Note how the verified answer falls out: verify_on_hardware got arm_base right
# and bicep/elbow/wrist wrong; v1 got exactly the complement. Neither was
# systematically inverted -- they were each guessing on the joints where the
# reference was ambiguous, and landing ~50/50. That is why the fix had to be a
# better QUESTION (v2 asks one two-way question per joint, anchored to gravity,
# to the world vertical, or to the gripper's own geometry, and never asks the
# human to compare against sim) rather than a choice between two answer sets.
#
# SIGN affects HARDWARE I/O ONLY -- ticks_to_rad/rad_to_ticks. It does not reach
# the sim, and safe_joint_limits() is sign-invariant because TICK_ZERO is the
# midpoint of [TICK_LO, TICK_HI], so the mapped range is symmetric about
# _MJCF_MID either way. Nothing trained is affected by getting this wrong; only
# deployment is. Which is also why it was worth being sure: sim looks perfect
# right up to the moment the arm drives itself into the table.
#
# Re-run signcheck.py after any re-horning or servo swap.
JOINTS = [
    # joint name       id   mjcf           so101          lo    hi   sign
    ("arm_base",      11, "Rotation",    "shoulder_pan", 1200, 2890, -1),
    ("arm_shoulder",  12, "Pitch",       "shoulder_lift", 286, 2648, +1),
    ("arm_bicep",     13, "Elbow",       "elbow_flex",   1786, 3994, +1),
    ("arm_elbow",     14, "Wrist_Pitch", "wrist_flex",    129, 2420, +1),
    ("arm_wrist",     15, "Wrist_Roll",  "wrist_roll",    103, 3940, +1),
    ("arm_gripper",   16, "Jaw",         "gripper",      1900, 3510, +1),
]

NAMES     = [j[0] for j in JOINTS]
MOTOR_IDS = [j[1] for j in JOINTS]
MJCF      = [j[2] for j in JOINTS]
TICK_LO   = np.array([j[4] for j in JOINTS], dtype=np.float64)
TICK_HI   = np.array([j[5] for j in JOINTS], dtype=np.float64)
SIGN      = np.array([j[6] for j in JOINTS], dtype=np.float64)

# Leader arm differs only in gripper min (2050 vs 1900). Kept explicit so that
# teleop demos can be corrected rather than silently inheriting the bias.
LEADER_TICK_LO = TICK_LO.copy()
LEADER_TICK_LO[NAMES.index("arm_gripper")] = 2050.0
LEADER_TICK_HI = TICK_HI.copy()

# Menagerie so_arm100 joint limits (radians). Source of truth for the sim model.
MJCF_RANGE = np.array([
    [-1.92,  1.92],   # Rotation
    [-3.32,  0.174],  # Pitch
    [-0.174, 3.14],   # Elbow
    [-1.66,  1.66],   # Wrist_Pitch
    [-2.79,  2.79],   # Wrist_Roll
    [-0.174, 1.75],   # Jaw
])

# Zero offset, in ticks, corresponding to MJCF joint angle 0.0: the midpoint of
# the factory range maps to the MJCF midpoint.
#
# CONFIRMED ON HARDWARE. scripts/zeropos.py drives the arm to the midpoint of
# the factory ranges and, separately, to the midpoint of the ROM-sweep ranges,
# both as raw ticks with normalize=False. The factory midpoints are the set that
# lands the arm in the pose the sim calls zero. This was previously the
# highest-risk assumption in the stack -- a 25T horn spline tooth is 14.4 deg
# (164 ticks), so a one-tooth assembly difference would have been invisible
# here and catastrophic on transfer. That failure mode is now ruled out.
#
# The per-joint SIGN column in JOINTS above is likewise confirmed.
TICK_ZERO = (TICK_LO + TICK_HI) / 2.0
_MJCF_MID = MJCF_RANGE.mean(axis=1)


def ticks_to_rad(ticks: np.ndarray) -> np.ndarray:
    """Raw motor ticks -> MJCF joint angle in radians."""
    ticks = np.asarray(ticks, dtype=np.float64)
    return SIGN * (ticks - TICK_ZERO) * TICK2RAD + _MJCF_MID


def rad_to_ticks(rad: np.ndarray) -> np.ndarray:
    """MJCF joint angle in radians -> raw motor ticks."""
    rad = np.asarray(rad, dtype=np.float64)
    return TICK_ZERO + SIGN * (rad - _MJCF_MID) / TICK2RAD


def ticks_to_norm100(ticks: np.ndarray, leader: bool = False) -> np.ndarray:
    """Raw ticks -> lerobot MotorNormMode.RANGE_0_100.

    Provided only for interop with the existing lerobot stack. Do NOT use this
    as a policy action space: one unit means 3.3 deg on arm_wrist and 2.0 deg
    on arm_bicep, so identical exploration noise produces wildly unequal
    physical motion per joint.
    """
    lo = LEADER_TICK_LO if leader else TICK_LO
    hi = LEADER_TICK_HI if leader else TICK_HI
    return 100.0 * (np.asarray(ticks, float) - lo) / (hi - lo)


def norm100_to_ticks(n: np.ndarray, leader: bool = False) -> np.ndarray:
    lo = LEADER_TICK_LO if leader else TICK_LO
    hi = LEADER_TICK_HI if leader else TICK_HI
    return lo + np.asarray(n, float) / 100.0 * (hi - lo)


def safe_joint_limits() -> np.ndarray:
    """Intersection of hardware tick limits and MJCF joint limits, in radians.

    The sim model MUST be clamped to this or the policy will learn poses the
    real arm cannot reach. For this arm the binding constraint is arm_base,
    where hardware is 71 deg narrower than the Menagerie default.
    """
    hw = np.stack([ticks_to_rad(TICK_LO), ticks_to_rad(TICK_HI)], axis=1)
    hw = np.sort(hw, axis=1)  # sign may flip lo/hi
    lo = np.maximum(hw[:, 0], MJCF_RANGE[:, 0])
    hi = np.minimum(hw[:, 1], MJCF_RANGE[:, 1])
    return np.stack([lo, hi], axis=1)


# ---------------------------------------------------------------------------
# DEPLOY-time joint envelope (radians, MJCF convention).
#
# safe_joint_limits() is the MECHANICAL range (hardware ticks intersect MJCF).
# Correct for training, but on hardware an OOD policy wanders out of the working
# region and JAMS. deploy-20260821-114259.log: the real jam was a SELF-COLLISION
# -- the gripper (Moving_Jaw) folding into the Upper_Arm as bicep climbed past
# ~2.04 (verified in sim, first contact at logged t=24, -26 mm penetration by
# t=34; NEVER a table contact). A coupled pose like "gripper touches upper arm"
# CANNOT be expressed as a per-joint range, so these caps are NOT the jam guard.
#
# The jam guard is deploy.would_collide() -- a per-tick MuJoCo collision check
# (self + table) that backs the commanded step off the collision boundary. See
# deploy.py. These caps are only a loose OPERATIONAL ENVELOPE: keep the arm near
# the front-table working region and off the hard end-stops, so first hardware
# runs don't fling to a wild pose. deploy.py clamps every commanded target to
# deploy_joint_limits() AND runs the collision guard. Home
# [-0.175, -1.57, 1.57, 1.57, -1.57, 1.4] sits inside every cap (asserted in
# __main__). Training is unaffected: lift_env uses safe_joint_limits().
_DEPLOY_CAP = {
    #  joint name       lo     hi        rationale (home in parens)
    "arm_base":     (-1.20,  1.20),  # aiming yaw; margin off the +-1.296 stop
    # Widened 2026-08-25 to give the arm reach headroom for a cube on the RAISED-base
    # rig (base_riser: cube ~15mm lower -> arm must reach deeper). BI jammed with the
    # elbow pinned at its old +1.60 cap while shoulder/bicep had 27-47deg spare, and
    # profiled a dead band at r=0.237 (reachability wall). Elbow opened to mechanical
    # (+-1.66); shoulder/bicep given more lean-forward room. would_collide() remains
    # the real self-jam guard, so these looser caps only free the working region.
    "arm_shoulder": (-2.70, -0.30),  # band around home (-1.57); more forward lean
    "arm_bicep":    ( 0.30,  2.70),  # band around home (1.57)
    "arm_elbow":    (-1.66,  1.66),  # wrist pitch; to mechanical +-95deg (home 1.57)
    "arm_wrist":    (-2.70,  2.70),  # wrist roll; margin (home -1.57)
    "arm_gripper":  (-0.10,  1.75),  # full close .. open (home 1.4)
}


def deploy_joint_limits() -> np.ndarray:
    """Operational joint envelope for HARDWARE deployment (radians).

    Intersection of safe_joint_limits() (mechanical) with _DEPLOY_CAP (the
    working-region envelope). deploy.py clamps every commanded target -- home
    ramp and policy alike -- to this. NOTE this is not the jam guard: the
    observed jam was a gripper->upper-arm self-collision, which no per-joint
    range can express. deploy.would_collide() is the actual guard. Training is
    unaffected: lift_env uses safe_joint_limits(); only deployment tightens.
    """
    safe = safe_joint_limits()
    cap = np.array([_DEPLOY_CAP[n] for n in NAMES], dtype=np.float64)
    lo = np.maximum(safe[:, 0], cap[:, 0])
    hi = np.minimum(safe[:, 1], cap[:, 1])
    return np.stack([lo, hi], axis=1)


def gripper_leader_bias_rad() -> float:
    """Physical over-close of follower vs leader when both are commanded 0.

    Leader min is 2050 ticks, follower min is 1900. A leader gripper reading of
    0 (fully closed) therefore commands the follower 150 ticks further closed
    than the leader physically was. Subtract this from teleop demo gripper
    targets, or the policy learns the bias as ground truth.
    """
    return (LEADER_TICK_LO[NAMES.index("arm_gripper")]
            - TICK_LO[NAMES.index("arm_gripper")]) * TICK2RAD


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    lim = safe_joint_limits()
    print(f"{'joint':14}{'mjcf':13}{'safe_lo':>9}{'safe_hi':>9}{'span':>8}  binding")
    for i, n in enumerate(NAMES):
        hw = np.sort([ticks_to_rad(TICK_LO)[i], ticks_to_rad(TICK_HI)[i]])
        binding = []
        if lim[i, 0] > MJCF_RANGE[i, 0] + 1e-6: binding.append("lo:HW")
        if lim[i, 1] < MJCF_RANGE[i, 1] - 1e-6: binding.append("hi:HW")
        print(f"{n:14}{MJCF[i]:13}{lim[i,0]:9.3f}{lim[i,1]:9.3f}"
              f"{lim[i,1]-lim[i,0]:8.3f}  {','.join(binding) or 'mjcf'}")
    print(f"\ngripper leader->follower bias: {gripper_leader_bias_rad():.4f} rad "
          f"({np.degrees(gripper_leader_bias_rad()):.1f} deg over-close)")

    dep = deploy_joint_limits()
    home = np.array([-0.175, -1.57, 1.57, 1.57, -1.57, 1.4])
    print(f"\n{'joint':14}{'deploy_lo':>10}{'deploy_hi':>10}{'home':>8}{'  vs mechanical safe'}")
    for i, n in enumerate(NAMES):
        tighter = []
        if dep[i, 0] > lim[i, 0] + 1e-6: tighter.append(f"lo {lim[i,0]:+.2f}->{dep[i,0]:+.2f}")
        if dep[i, 1] < lim[i, 1] - 1e-6: tighter.append(f"hi {lim[i,1]:+.2f}->{dep[i,1]:+.2f}")
        inside = dep[i, 0] - 1e-9 <= home[i] <= dep[i, 1] + 1e-9
        print(f"{n:14}{dep[i,0]:10.3f}{dep[i,1]:10.3f}{home[i]:8.2f}   "
              f"{'; '.join(tighter) or 'same'}{'' if inside else '  <-- HOME OUT OF RANGE!'}")
    assert np.all((home >= dep[:, 0] - 1e-9) & (home <= dep[:, 1] + 1e-9)), \
        "home pose falls outside deploy_joint_limits -- a cap is too tight"
    print("home pose inside deploy limits: OK")

    # round-trip property check
    for _ in range(2000):
        t = np.random.uniform(TICK_LO, TICK_HI)
        assert np.allclose(rad_to_ticks(ticks_to_rad(t)), t, atol=1e-6)
    print("tick<->rad round-trip: OK (2000 random samples)")
