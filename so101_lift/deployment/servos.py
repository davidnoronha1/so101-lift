"""Feetech bus I/O, settling and homing."""
from __future__ import annotations

import sys
import time

import numpy as np

from so101_lift import so101_calib as C


def build_bus(port):
    try:
        from lerobot.motors import Motor, MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus
    except ImportError as e:  # pragma: no cover - hardware-only path
        sys.exit(f"Could not import lerobot motor classes: {e}")

    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def read_rad(bus) -> np.ndarray:
    """Present position -> MJCF radians. RANGE_0_100 is bypassed on purpose:
    normalized units mean different physical angles per joint and change
    silently if a calibration file appears."""
    return C.ticks_to_rad(read_ticks(bus))


def read_ticks(bus) -> np.ndarray:
    """Read raw position ticks in the calibrated joint order."""
    raw = bus.sync_read("Present_Position", normalize=False)
    return np.array([raw[name] for name in C.NAMES], float)


def write_ticks(bus, ticks):
    """Send raw position ticks in the calibrated joint order."""
    bus.sync_write("Goal_Position",
                   {name: int(round(tick)) for name, tick in zip(C.NAMES, ticks)},
                   normalize=False)


def decode_load(raw: float) -> float:
    """STS3215 Present_Load -> signed value in [-1, 1].

    The register is 10 bits of magnitude (0..1023) with bit 10 (0x400) as the
    direction sign, i.e. a PWM-duty proxy rather than a torque. Some lerobot
    versions pre-decode it; a magnitude above 1023 means the sign bit is still
    packed in, so handle both.
    """
    v = int(round(raw))
    if abs(v) > 1023:
        sign = -1.0 if (v & 0x400) else 1.0
        return sign * (v & 0x3FF) / 1023.0
    return float(v) / 1023.0


def read_load(bus) -> np.ndarray:
    raw = bus.sync_read("Present_Load", normalize=False)
    return np.array([decode_load(raw[n]) for n in C.NAMES], float)


def write_rad(bus, q: np.ndarray, limits: np.ndarray):
    q = np.clip(q, limits[:, 0], limits[:, 1])
    write_ticks(bus, C.rad_to_ticks(q))


def wait_settle(bus, goal: np.ndarray, limits: np.ndarray, tol_rad: float,
                timeout_s: float, check=None, poll_hz: float = 100.0):
    """Block until the CHECKED servos' Present_Position are within tol_rad of
    `goal`, or timeout_s elapses. Returns (settled: bool, present, waited_s).

    `check` is a boolean mask over joints (default: all). The GRIPPER is excluded
    by the caller: once its jaws close on the cube the cube physically blocks the
    servo, so it can NEVER reach goal -- gating on it made every close step wait
    the full timeout (the "gripper closes really slowly" + the slow jaw nudging
    the cube off-centre). The arm joints (positioning) are what must settle.

    Why: deploy's `target` is an OPEN-LOOP integrator that marches at
    max_delta/tick whether or not the real servo -- which lags ~2-3 control steps
    (measured 100-150ms), MORE than the 1-2 steps the policy trained against --
    has caught up. So the policy reacts to a q that lags more on hardware than in
    sim, over-drives the base swing, and bakes a systematic +x lateral overshoot
    into the committed target early in the descent (CC8: BH and BK4 both land
    ~2.3-2.9cm past the cube, same side, every run). Waiting for present~=goal
    each step forces the arm to actually TRACK the commanded trajectory
    step-for-step, removing the lag/momentum that causes the overshoot."""
    goal = np.clip(goal, limits[:, 0], limits[:, 1])
    if check is None:
        check = np.ones(len(goal), bool)
    period = 1.0 / poll_hz
    t0 = time.time()
    present = read_rad(bus)
    while time.time() - t0 < timeout_s:
        present = read_rad(bus)
        if float(np.max(np.abs((present - goal)[check]))) <= tol_rad:
            return True, present, time.time() - t0
        time.sleep(period)
    return False, present, time.time() - t0


def dump_present_vs_goal(bus, log=None):
    """Steady-state servo tracking readout: Present vs Goal for every joint, in
    ticks and physical degrees (sign-correct via ticks_to_rad). Run at a freeze/
    stall to split the two remaining hypotheses for the deploy miss (CC6 sec 6.5,
    sec 8): a servo that has NOT reached its commanded angle (d_deg != 0 -> a
    controls/tracking problem: P-gain, backlash) vs a servo that HAS (d_deg ~= 0
    while the gripper is still off -> FK/geometry -> signcheck.py). Reads only."""
    pres = bus.sync_read("Present_Position", normalize=False)
    goal = bus.sync_read("Goal_Position", normalize=False)
    p = np.array([pres[n] for n in C.NAMES], float)
    g = np.array([goal[n] for n in C.NAMES], float)
    d_deg = np.degrees(C.ticks_to_rad(p) - C.ticks_to_rad(g))
    print("\n-- present vs goal (servo steady-state tracking) --")
    print(f"{'joint':<12}{'id':>4}{'present':>9}{'goal':>9}{'d_ticks':>9}{'d_deg':>8}")
    for i, n in enumerate(C.NAMES):
        print(f"{n:<12}{C.MOTOR_IDS[i]:>4}{p[i]:>9.0f}{g[i]:>9.0f}"
              f"{p[i] - g[i]:>9.0f}{d_deg[i]:>+8.2f}")
    if log is not None:
        log.info("present_vs_goal present=%s goal=%s d_deg=%s",
                 p.tolist(), g.tolist(), [round(float(x), 2) for x in d_deg])


def ramp_to_home(bus, q, limits, max_delta, control_hz, stopkey=None, log=None):
    """Slowly drive the arm to the sim home pose, then return the reached q.

    S1 starts EVERY episode from this pose (lift_env.py:407); starting the
    policy from any other pose is an out-of-distribution state and it misbehaves
    (the "went right and down" failure). The cube is latched BEFORE this in the
    base frame, so moving the arm here does not invalidate it. Writes servos even
    under --dry-run, because a valid policy run requires physically being here.

    The COMMANDED target is advanced toward home, NOT the measured position.
    Feetech torque ~= kp*(goal - present); if the goal only ever sits max_delta
    ahead of the *measured* q, a joint lagging under gravity (e.g. the shoulder
    lifting the whole arm from a drooped start) keeps a tiny error and tiny
    torque, so it stalls partway. Marching the goal itself to home lets the error
    -- and thus torque -- grow when a joint falls behind, then holding home lets
    the servo close the gap under full authority.
    """
    from so101_lift.sim.config import TaskConfig
    # MUST match lift_env.py:407 self._home. Base comes from TaskConfig so the
    # two cannot silently drift; the rest are the fixed home joint angles.
    home = np.array([TaskConfig().home_base_rot, -1.57, 1.57, 1.57, -1.57, 1.4])
    home = np.clip(home, limits[:, 0], limits[:, 1])
    dt = 1.0 / control_hz
    print(f"homing to {np.round(home, 3).tolist()} -- KEEP A HAND ON POWER "
          f"(big sweep from {np.round(q, 2).tolist()})")
    target = q.copy()
    # Phase 1: march the commanded target to home at <= max_delta/tick (bounded
    # speed for safety), independent of how far the arm actually lags behind.
    for _ in range(int(30 * control_hz)):           # hard cap ~30s
        t0 = time.time()
        target = np.clip(target + np.clip(home - target, -max_delta, max_delta),
                         limits[:, 0], limits[:, 1])
        write_rad(bus, target, limits)
        if stopkey is not None and stopkey.pressed():
            write_rad(bus, read_rad(bus), limits)   # freeze where it is now
            print("\n*** STOP (space) during homing -- arm holding. ***")
            if log is not None:
                log.info("STOP (space) during homing -- holding")
            return None
        time.sleep(max(0.0, dt - (time.time() - t0)))
        if np.max(np.abs(home - target)) <= 1e-3:
            break
    # Phase 2: hold home so lagging joints finish under full position error.
    for _ in range(int(2.0 * control_hz)):
        t0 = time.time()
        write_rad(bus, home, limits)
        if stopkey is not None and stopkey.pressed():
            write_rad(bus, read_rad(bus), limits)   # freeze where it is now
            print("\n*** STOP (space) during homing -- arm holding. ***")
            if log is not None:
                log.info("STOP (space) during homing -- holding")
            return None
        time.sleep(max(0.0, dt - (time.time() - t0)))
    q = read_rad(bus)
    resid = home - q
    print(f"at home: {np.round(q, 3).tolist()}  residual(deg) "
          f"{np.round(np.degrees(resid), 1).tolist()}")
    if log is not None:
        log.info("home reached q=%s resid_deg=%s", np.round(q, 3).tolist(),
                 np.round(np.degrees(resid), 1).tolist())
    if np.max(np.abs(resid)) > 0.12:               # ~7 deg
        stuck = [C.NAMES[i] for i in np.where(np.abs(resid) > 0.12)[0]]
        print(f"  WARNING: {stuck} did not reach home (>7 deg off). Likely a "
              "gravity/torque stall -- the servo cannot hold this pose against "
              "load. The policy will start OFF-home; do NOT trust the run. Try a "
              "start pose that needs less lift, or check servo torque limits.")
    return q
