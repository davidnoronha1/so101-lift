"""Map physical joint readings to the policy observation."""
from __future__ import annotations

import json
import sys

import numpy as np

from so101_lift import so101_calib as C
from so101_lift.observation import policy_observation

_LOAD_MAP = None


def load_gripper_map(path="load_characterisation.json"):
    """Endpoints from measure_load.py phase 1, or None if it was never run."""
    global _LOAD_MAP
    if _LOAD_MAP is None:
        try:
            with open(path) as f:
                _LOAD_MAP = json.load(f)["gripper"].get("deploy_map", False)
        except (FileNotFoundError, KeyError):
            _LOAD_MAP = False
    return _LOAD_MAP or None


# Which load channels the hardware can actually supply, per hwcheck_full.py:
# arm_shoulder, arm_bicep, arm_wrist, arm_gripper. MUST equal
# lift_env.TaskConfig.load_channels -- checked at startup by
# check_load_channel_parity(), because the failure is silent: the policy would
# be trained on a signal that reads a constant zero here, which is the exact
# ablation that took grasping from 9/60 to 0/60.
LOAD_CHANNELS = (0, 1, 1, 0, 1, 1)


def check_load_channel_parity():
    """Abort if deploy and lift_env disagree about which load channels are live."""
    from so101_lift.sim.config import TaskConfig
    sim = tuple(int(round(v)) for v in TaskConfig().load_channels)
    if sim != tuple(int(v) for v in LOAD_CHANNELS):
        sys.exit(
            "load-channel mismatch -- refusing to deploy.\n"
            f"  lift_env.TaskConfig.load_channels = {sim}\n"
            f"  deploy.LOAD_CHANNELS              = {tuple(LOAD_CHANNELS)}\n"
            "The policy was trained with the sim mask. Any channel live in sim "
            "but off here is fed a constant 0 on hardware; any channel off in "
            "sim but on here feeds the policy an input it never saw. Make them "
            "equal before running.")


def map_gripper_load(raw_gripper_load, mp) -> float:
    """Present_Load -> the sim's actuator_force/forcerange convention.

    These two are NOT the same quantity and the mismatch is large enough to
    invert the signal. Measured:

      sim   closed on air -0.007  ->  holding the cube -1.000
      hw    closed on air +0.047  ->  holding the cube +0.141

    The sim gripper drives far past its 3.5 N.m forcerange, so its load channel
    saturates and is effectively a BINARY grasp flag (sd 0.0000 across every
    grasping sample). The real servo reaches only 11-14% of full scale and does
    not even carry a sign here. Feeding the raw register would put every hardware
    state near 0.0, which the policy reads as "not grasping" always -- the same
    input as the ablation that took grasping from 9/60 to 0/60.

    The map ramps to saturation at a KNEE rather than fitting the span, because
    the span is not repeatable: over two runs air came back at 0.0469 to the
    count, but cube at 0.1408 then 0.1564, purely from cube seating. Contact is
    reliable; its magnitude is not. The knee is the air->cube midpoint.
    """
    knee = mp.get("knee", mp["air"] + 0.5 * (mp["cube"] - mp["air"]))
    rise = knee - mp["air"]
    t = np.clip((raw_gripper_load - mp["air"]) / rise, 0.0, 1.0) if rise else 0.0
    return float(mp["sim_air"] + t * (mp["sim_cube"] - mp["sim_air"]))


# Present_Load -> the sim's actuator_force/forcerange, for the ARM joints.
#
# Calibrated from hwcheck_full.json: for every joint, regress |Present_Load|
# against the sim's own normalised force at the SAME position error,
# clip(kp*err/forcerange, 0, 1). The gains came out
#
#   base 0.268   shoulder 0.372   bicep 0.342   elbow 0.296   wrist 0.316
#   gripper 0.360
#
# clustered in 0.27-0.37 across six joints with different kp, gear ratios and
# loads. That tight a cluster is one physical constant, not six coincidences,
# so a single scalar is used rather than six weakly-determined per-joint fits
# (only shoulder r2=0.995, gripper 0.798 and bicep 0.639 were well determined;
# fitting the noisy ones individually would bake their noise into deploy).
#
# WHY THE TWO SIDES ARE COMPARABLE AT ALL: the sim channel is
# actuator_force/forcerange, and for a position actuator that force IS
# kp*err - kv*qd clipped to forcerange. Present_Load is PWM duty as a fraction
# of maximum. Both are "fraction of maximum effort", which is why one gain
# relates them. They are NOT both torque -- neither side is.
LOAD_TO_SIM_GAIN = 0.35
# Reading with the joint unloaded, subtracted before scaling. Averaged over the
# per-joint intercepts (-0.052..+0.020); it is the register's rest offset.
LOAD_ZERO_OFFSET = 0.043


def map_arm_load(raw_load: np.ndarray, channels) -> np.ndarray:
    """Map the enabled ARM channels onto the sim's convention.

    Sign is preserved: lerobot decodes Present_Load's sign bit before we see
    it, and the sim's force is signed by the direction of the position error,
    so the two agree in sign as well as scale. An earlier hardware script threw
    away every negative reading by range-checking (0, 2047) and lost one whole
    direction of the signal -- do not reintroduce that.
    """
    out = np.zeros(6)
    if raw_load is None:
        return out
    for j, on in enumerate(channels):
        if not on or j == 5 or not np.isfinite(raw_load[j]):
            continue                      # gripper keeps its own knee map
        mag = max(abs(float(raw_load[j])) - LOAD_ZERO_OFFSET, 0.0)
        out[j] = np.sign(raw_load[j]) * np.clip(mag / LOAD_TO_SIM_GAIN, 0.0, 1.0)
    return out


def build_obs(q, target, cube, cube_yaw, limits, raw_load=None, qd=None) -> np.ndarray:
    """Assemble lift_env's 30-dim observation from hardware readings.

    Layout must match lift_env._obs exactly:
      q(6) 0.1*qd(6) load(6) ee(3) cube(3) cube-ee(3) grasp_frac sin/cos(yaw)
    """
    import mujoco

    from so101_lift.sim.model import SCENE_PATH
    global _OBS
    try:
        m, d, qadr, fixed, moving = _OBS
    except NameError:
        m = mujoco.MjModel.from_xml_path(SCENE_PATH)
        d = mujoco.MjData(m)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
        qadr = np.array([m.jnt_qposadr[j] for j in jid])
        g = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        fixed, moving = g("fixed_jaw_pad_3"), g("moving_jaw_pad_3")
        _OBS = (m, d, qadr, fixed, moving)
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    # NOTE: an earlier deploy-side ee shift of +BASE_RISER_M here (to force the
    # policy 15mm lower onto the real cube) was REVERTED -- it destabilised the
    # z-sensitive policy and worsened lateral alignment (deploy-20260825-125916:
    # x -1.7mm->+20mm, y +23mm->+36mm). The 15mm base riser is instead corrected at
    # the SOURCE by retraining with the table plane lowered (TaskConfig.base_riser_m),
    # so the policy is in-distribution for this rig and no obs hack is needed.
    ee = 0.5 * (d.geom_xpos[fixed] + d.geom_xpos[moving])
    lo, hi = limits[5]
    grasp_frac = float((q[5] - lo) / (hi - lo))
    # FOUR channels survive transfer, not one. measure_load.py phase 2 concluded
    # "gripper only" by regressing against STATIC holds, where a geared servo
    # parked on target draws ~6 mA regardless of load -- so it was measuring the
    # gearbox, not the sensor. hwcheck_full.py re-measured while MOVING and found
    # gravity-loaded joints drawing 15-54x more current climbing than descending:
    # arm_shoulder, arm_bicep, arm_wrist and arm_gripper all carry real signal.
    # arm_elbow (r2=0.475) is a judgement call and is currently left out.
    load = map_arm_load(raw_load, LOAD_CHANNELS)
    mp = load_gripper_map()
    if mp is not None and raw_load is not None:
        load[5] = map_gripper_load(raw_load[5], mp)

    return policy_observation(q, qd, load, ee, cube, cube_yaw, grasp_frac)
