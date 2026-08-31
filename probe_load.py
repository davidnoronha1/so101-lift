#!/usr/bin/env python3
"""Re-test whether the arm reports usable torque on more than one channel.

WHY THIS EXISTS
    `measure_load.py` concluded that five of six load channels carry nothing:
    regressing Present_Load against MuJoCo's qfrc_bias over static holds gave
    R^2 = 0.027 on arm_shoulder while that joint swept 1.14 N.m, and the sim
    now masks those five channels off. That conclusion rests on two things
    that are worth re-testing before it is treated as settled:

    1. IT ONLY EVER READ Present_Load. The STS3215 also exposes
       Present_Current at address 69, which is a direct current measurement
       rather than a PWM-duty proxy. It was never sampled. If the servo
       reports current at all, that is the register a torque observation
       should come from.

    2. IT ONLY EVER MEASURED STATIC HOLDS. A geared servo parked on its
       target with near-zero position error commands near-zero PWM no matter
       what load is on the output shaft -- the gearbox reacts the torque, not
       the motor. So "R^2 = 0.027 at a static pose" is the expected reading
       for a working sensor on a high-ratio gearbox, and is NOT evidence the
       channel is dead. Torque appears in the electrical signal only when the
       motor is actually doing work: while moving, or while holding a real
       position error.

    So this script sweeps FOUR protocols across EVERY readable register and
    reports which combinations carry signal. It is a measurement, not a fix;
    it does not touch lift_env.

PROTOCOLS
    static   Hold at K poses spanning the joint's travel. Reproduces
             measure_load.py, as the control. Expect flat.
    moving   Traverse the same span at constant slow speed, once in each
             direction, sampling continuously. Gravity opposes the motor one
             way and assists it the other, so a real torque channel must
             separate the two. This is the protocol most likely to work.
    error    Command a step and sample DURING the transient, where position
             error is large and PWM is proportional to error plus load.
    stall    Opt-in (--stall). Command past a travel limit so the joint
             cannot arrive, briefly, at a reduced Torque_Limit. Gives a
             large known-torque reference point. Off by default.

SAFETY
    Motions are slow and bounded to the calibrated tick range. `stall` is
    opt-in, time-boxed by --stall-s, and restores Torque_Limit in a finally
    block. Nothing here writes EEPROM.

    Temperature aborts the run above --max-temp (default 55 C), but only when
    the reading SURVIVES three confirming re-reads. The first hardware run of
    this script tripped on a single 64 C sample two seconds after the arm read
    35 C at rest -- thermally impossible, and in fact a corrupted packet from
    the bus under the moving sweep's write traffic. Pass --max-temp 0 to
    disable the interlock entirely.

    python probe_load.py --port /dev/ttyACM0                  # all six, no stall
    python probe_load.py --port /dev/ttyACM0 --joint arm_shoulder
    python probe_load.py --port /dev/ttyACM0 --stall          # adds the stall probe
    python probe_load.py --dry-run                            # no hardware; plan only
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

import so101_calib as C

# Registers to sample. Present_Load is what the old work used; Present_Current
# is the one it never read. The rest are context -- velocity separates "moving"
# from "stalled", temperature is the safety interlock, voltage catches a sagging
# supply faking a load trend across a long run.
REGISTERS = ("Present_Load", "Present_Current", "Present_Velocity",
             "Present_Position", "Present_Temperature", "Present_Voltage")

# Minimum span a channel must move before a high R^2 means anything. Without
# this a flat channel scores well on noise alone: in testing, a dead Present_Load
# hit R^2 = 0.45 across a 3.6-LSB span over 7 points. One Present_Load LSB is
# 1/1023 = 0.00098; one Present_Current LSB is 0.0065 A. These are ~20 and ~10
# LSB respectively -- comfortably above quantisation, well below a real signal.
MIN_SPAN = {"load": 0.020, "current": 0.065}
R2_USABLE = 0.5
R2_WEAK = 0.25

# ---------------------------------------------------------------------------
# From the STS3215 datasheet (501-STS3215.pdf, Feetech, rev A/0 2020-04-10).
#
# 5-11  Kt constant ............ 8 kg.cm/A
# 5-5   Stall current .......... 2 A (6 V) / 2.5 A (7.4 V)
# 5-4   Stall torque ........... 16.5 kg.cm (6 V) / 19.5 kg.cm (7.4 V)
# 5-6   Idle current (stopped) . 6 mA
# 5-3   Running current (no load) 130 mA (6 V) / 150 mA (7.4 V)
# 5-9   Rated current .......... 500 mA (6 V) / 650 mA (7.4 V)
# 7-11  Over-current protection  >2 A sustained 2 s -> output disabled
# 7-11  Over-hot protection .... >70 C -> torque output off
#
# Kt is OUTPUT-referenced, not motor-referenced: 16.5 kg.cm at 2 A stall gives
# 8.25 kg.cm/A, matching the quoted 8. So it converts directly against MuJoCo's
# qfrc_bias, which is also an output-shaft joint torque. No gear ratio needed.
KT_NM_PER_A = 8.0 * 0.0980665          # 0.785 N.m per amp
A_PER_NM = 1.0 / KT_NM_PER_A           # 1.274 A per N.m

# THE DATASHEET SETTLES THE ORIGINAL QUESTION. Idle current at a stopped servo
# is 6 mA -- against a 500-650 mA rated and 2 A stall. A geared servo holding a
# static pose draws essentially nothing NO MATTER WHAT LOAD IS ON IT, exactly
# as argued at the top of this file. measure_load.py's static sweep was
# measuring idle current and reading the resulting flatness as a dead sensor.
#
# It also says how big the real signal should be. arm_shoulder sweeps 1.14 N.m
# of qfrc_bias; at Kt that is 1.45 A if the motor actually supplies it -- 240x
# the idle current, above the rated current, and impossible to miss. So if
# `moving` shows nothing on that joint, the channel really is dead. This
# protocol has the dynamic range to give a decisive answer either way.
IDLE_CURRENT_A = 0.006
STALL_CURRENT_A = 2.0

# Below this much gravity-torque variation across the sweep, regressing against
# qfrc_bias is meaningless -- x is essentially constant, so any R^2 is fitting
# noise and the slope is a division by ~zero. The first hardware run reported
# arm_base "USABLE, R2=0.568" off a tau span of 0.0000 N.m and a slope of
# +7422, which is nonsense: arm_base rotates about a VERTICAL axis, so gravity
# exerts no torque about it at any pose. Same for arm_wrist (roll) and
# arm_gripper. Those three cannot be characterised by a gravity sweep at all --
# for them the load has to come from position error or a stall, not from
# gravity, so use --stall and read the `error`/`stall` rows.
MIN_TAU_SPAN = 0.05

N_POSES = 7           # static/error poses across the span
SPAN_FRACTION = 0.55  # fraction of travel used, centred -- keeps clear of limits
SETTLE_S = 0.8
SAMPLES = 10
SAMPLE_DT = 0.02
MOVE_STEPS = 40       # samples along a moving sweep
MOVE_DWELL = 0.10     # s between commanded waypoints; sets the sweep speed

try:
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
except ImportError as e:  # pragma: no cover - hardware only
    FeetechMotorsBus = None
    _IMPORT_ERR = e


def build_bus(port):
    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def decode_load(raw: float) -> float:
    """Present_Load -> signed [-1, 1]. Same decode as measure_load.py.

    10 bits of magnitude with bit 10 (0x400) as sign. Kept identical so the two
    scripts' numbers are directly comparable.

    NaN in, NaN out: read_all yields NaN for a packet it rejected as corrupt,
    and that has to survive the decode rather than crash on int(round(nan)).
    fit() drops NaN, so a rejected packet costs one sample.
    """
    if not np.isfinite(raw):
        return float("nan")
    v = int(round(raw))
    if abs(v) > 1023:
        sign = -1.0 if (v & 0x400) else 1.0
        return sign * (v & 0x3FF) / 1023.0
    return float(v) / 1023.0


def decode_current(raw: float) -> float:
    """Present_Current -> amps.

    ~6.5 mA per LSB. NOTE this scale is NOT in 501-STS3215.pdf -- that document
    is a product specification and lists the feedback channels (7-10) without
    their register encodings. 6.5 mA/LSB is the widely used figure for the
    STS/SCS series and it is what the Kt cross-check in _kt_note will confirm
    or refute: if the measured slope comes out a consistent factor off 1/Kt
    across several joints, this constant is the first suspect, and the fix is
    to scale it by that factor rather than to disbelieve the channel.

    UNSIGNED as far as the datasheet goes, so
    this is magnitude: it cannot tell you which way the motor is pushing. That
    is fine for the question being asked here -- whether the magnitude tracks
    |torque| -- but it means a policy observation built on this needs a sign
    from somewhere else (commanded direction, or Present_Load's sign bit).

    NaN-safe for the same reason as decode_load.
    """
    if not np.isfinite(raw):
        return float("nan")
    return abs(float(raw)) * 0.0065


# Plausible range per register. A read outside these is a corrupted packet, not
# a measurement. This is not paranoia: on the first hardware run the arm
# reported 35 C at rest and 64 C two seconds later while moving, which is
# thermally impossible for a motor with real mass -- the bus was returning
# garbage under the write traffic of the moving sweep. The same corruption
# lands in Present_Load and Present_Current, where it is far harder to spot
# because any value there looks superficially reasonable.
VALID_RANGE = {
    # SIGNED. lerobot's MODEL_ENCODING_TABLE lists Present_Load with sign bit
    # 10, so sync_read has ALREADY unpacked 0x400 into a negative number by the
    # time we see it. An earlier (0, 2047) here rejected every negative reading
    # as "corrupt" -- 5156 of them in one run, and not at random: 39/40 samples
    # in direction +1 versus 1/40 in direction -1, because direction +1 is the
    # gravity-assisted one where the motor pushes the other way. That silently
    # deleted one whole arm of the direction comparison the moving protocol
    # exists to make.
    "Present_Load": (-2047, 2047),
    "Present_Current": (0, 4095),
    "Present_Velocity": (-4095, 4095),
    "Present_Position": (0, 4095),
    "Present_Temperature": (-5, 100),
    "Present_Voltage": (0, 250),
}
GLITCHES: dict[str, int] = {}


def read_all(bus, retries: int = 2) -> dict[str, np.ndarray]:
    """Read every register, rejecting out-of-range values as corrupt packets.

    A rejected value becomes NaN and is counted in GLITCHES rather than being
    silently averaged into the result. `fit()` already ignores NaN, so one bad
    packet costs a sample instead of biasing a regression.
    """
    out = {}
    for reg in REGISTERS:
        lo, hi = VALID_RANGE.get(reg, (-np.inf, np.inf))
        vals = np.full(len(C.NAMES), np.nan)
        for attempt in range(retries + 1):
            try:
                raw = bus.sync_read(reg, normalize=False)
                v = np.array([float(raw[n]) for n in C.NAMES])
            except Exception as e:
                out.setdefault("_errors", {})[reg] = str(e)
                break
            ok = (v >= lo) & (v <= hi)
            vals = np.where(ok, v, vals)
            if ok.all():
                break
            GLITCHES[reg] = GLITCHES.get(reg, 0) + int((~ok).sum())
        out[reg] = vals
    return out


def goto(bus, ticks, settle=SETTLE_S):
    bus.sync_write("Goal_Position",
                   {n: int(round(t)) for n, t in zip(C.NAMES, ticks)},
                   normalize=False)
    if settle:
        time.sleep(settle)


def gravity_torque(model, data, mujoco, qadr, dadr, ticks):
    """qfrc_bias at this pose: the torque the servo must supply at rest.

    At zero velocity qfrc_bias IS the gravity+bias torque, so it is the
    ground truth any torque channel has to correlate with.
    """
    mujoco.mj_resetData(model, data)
    data.qpos[qadr] = C.ticks_to_rad(ticks)
    mujoco.mj_forward(model, data)
    return data.qfrc_bias[dadr].copy()


def fit(x, y):
    """(slope, r2, n) for y ~ x, ignoring NaN. r2 = 0 when x barely moves.

    Outliers are trimmed by MAD before fitting. Range-checking in read_all only
    catches corruption that lands OUTSIDE a register's valid span; a garbled
    Present_Load of 600 counts looks perfectly reasonable and would otherwise
    drag a 40-point regression on its own. MAD is used rather than a standard
    deviation because the contamination we are guarding against is exactly the
    kind that inflates sigma and hides itself.
    """
    m = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[m], np.asarray(y)[m]
    if len(x) < 3 or np.ptp(x) < 1e-9 or np.ptp(y) < 1e-12:
        return 0.0, 0.0, len(x)
    # Trim on RESIDUALS, not on y. When y has a genuine trend -- which is the
    # whole hypothesis under test -- the trend itself inflates MAD(y) and the
    # filter stops firing exactly on the data we care about. Residuals from a
    # first-pass fit have the trend removed, so MAD measures scatter alone.
    if len(x) >= 8:
        A0 = np.vstack([x, np.ones_like(x)]).T
        c0, *_ = np.linalg.lstsq(A0, y, rcond=None)
        res = y - A0 @ c0
        mad = np.median(np.abs(res - np.median(res)))
        if mad > 0:
            keep = np.abs(res - np.median(res)) <= 4.0 * mad
            if keep.sum() >= max(3, int(0.6 * len(y))):
                x, y = x[keep], y[keep]
        if np.ptp(x) < 1e-9 or np.ptp(y) < 1e-12:
            return 0.0, 0.0, len(x)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(coef[0]), (1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0), len(x)


def check_temp(bus, rec, max_temp, where, confirmations=3):
    """Abort on sustained overheating, but never on a single hot reading.

    A servo's thermal mass means a genuine rise is slow -- it cannot gain 30 C
    between two samples 20 ms apart. A lone spike is a bad packet. So an
    over-threshold read triggers CONFIRMING RE-READS, and the run aborts only
    if the temperature is still high on every one. That keeps the interlock
    (a real overheat still stops the arm within ~0.2 s) while making a garbled
    frame cost nothing.

    Pass --max-temp 0 to disable entirely.
    """
    if max_temp <= 0:
        return
    t = rec.get("Present_Temperature")
    if t is None or not np.isfinite(t).any() or np.nanmax(t) <= max_temp:
        return
    hot = []
    for _ in range(confirmations):
        time.sleep(0.03)
        again = read_all(bus)["Present_Temperature"]
        hot.append(np.isfinite(again).any() and np.nanmax(again) > max_temp)
    if all(hot):
        raise RuntimeError(
            f"motor temperature {np.nanmax(t):.0f} C sustained over "
            f"--max-temp={max_temp:.0f} across {confirmations + 1} reads "
            f"during {where}; aborting. Let the arm cool, or pass "
            f"--max-temp 0 to disable this check.")
    GLITCHES["temp_spike_rejected"] = GLITCHES.get("temp_spike_rejected", 0) + 1


def poses_for(j, zero, n=N_POSES):
    lo, hi = C.TICK_LO[j], C.TICK_HI[j]
    mid, half = (lo + hi) / 2.0, (hi - lo) * SPAN_FRACTION / 2.0
    out = []
    for frac in np.linspace(-1.0, 1.0, n):
        p = zero.copy()
        p[j] = np.clip(mid + frac * half, lo, hi)
        out.append(p)
    return out


# ---------------------------------------------------------------- protocols
def run_static(bus, j, poses, ctx, max_temp):
    rows = []
    for p in poses:
        goto(bus, p)
        acc = []
        for _ in range(SAMPLES):
            rec = read_all(bus)
            check_temp(bus, rec, max_temp, "static")
            acc.append(rec)
            time.sleep(SAMPLE_DT)
        rows.append(_condense(acc, j, p, ctx, phase="static", direction=0))
    return rows


def run_moving(bus, j, poses, ctx, max_temp):
    """Traverse the span in both directions, sampling on the way.

    The joint is commanded through intermediate waypoints rather than to the
    endpoint, so it is genuinely in motion at each sample instead of settling.
    Direction is recorded because gravity assists one way and opposes the
    other -- if a channel is real, the two directions must separate.
    """
    rows = []
    for direction, seq in ((+1, poses), (-1, list(reversed(poses)))):
        goto(bus, seq[0], settle=1.2)
        way = np.linspace(seq[0][j], seq[-1][j], MOVE_STEPS)
        for target in way:
            p = seq[0].copy()
            p[j] = target
            goto(bus, p, settle=0.0)
            time.sleep(MOVE_DWELL)
            rec = read_all(bus)
            check_temp(bus, rec, max_temp, "moving")
            rows.append(_condense([rec], j, p, ctx, phase="moving",
                                  direction=direction))
    return rows


def run_error(bus, j, poses, ctx, max_temp):
    """Sample DURING the transient after a step, where position error is large."""
    rows = []
    for p in poses[:-1]:
        goto(bus, p, settle=1.0)
        step = p.copy()
        span = C.TICK_HI[j] - C.TICK_LO[j]
        step[j] = np.clip(p[j] + 0.12 * span, C.TICK_LO[j], C.TICK_HI[j])
        goto(bus, step, settle=0.0)
        for _ in range(SAMPLES):
            rec = read_all(bus)
            check_temp(bus, rec, max_temp, "error")
            rows.append(_condense([rec], j, step, ctx, phase="error",
                                  direction=+1))
            time.sleep(SAMPLE_DT)
    return rows


def run_stall(bus, j, zero, ctx, max_temp, stall_s, torque_limit):
    """Command past the travel limit so the joint cannot arrive.

    Deliberately produces a large, sustained torque -- the one condition under
    which every one of these registers should read something if it works at
    all. Torque_Limit is reduced first and restored in `finally`, and the whole
    thing is time-boxed.
    """
    rows = []
    name = C.NAMES[j]
    prev = None
    try:
        try:
            prev = bus.read("Torque_Limit", name, normalize=False)
            bus.write("Torque_Limit", name, int(torque_limit), normalize=False)
        except Exception as e:
            print(f"    (could not set Torque_Limit: {e}; skipping stall)")
            return rows
        for direction in (+1, -1):
            base = zero.copy()
            goto(bus, base, settle=1.2)
            tgt = base.copy()
            # Past the calibrated limit: the joint stops, the motor keeps trying.
            tgt[j] = C.TICK_HI[j] if direction > 0 else C.TICK_LO[j]
            goto(bus, tgt, settle=0.0)
            t0 = time.time()
            while time.time() - t0 < stall_s:
                rec = read_all(bus)
                check_temp(bus, rec, max_temp, "stall")
                rows.append(_condense([rec], j, tgt, ctx, phase="stall",
                                      direction=direction))
                time.sleep(SAMPLE_DT)
            goto(bus, base, settle=1.0)
    finally:
        if prev is not None:
            try:
                bus.write("Torque_Limit", name, int(prev), normalize=False)
            except Exception:
                print("    WARNING: could not restore Torque_Limit")
    return rows


def _condense(recs, j, commanded_ticks, ctx, phase, direction):
    """One row: decoded channels for joint j plus the modelled gravity torque."""
    def med(reg):
        vals = [r[reg][j] for r in recs if np.isfinite(r[reg][j])]
        return float(np.median(vals)) if vals else np.nan

    pos = med("Present_Position")
    actual = commanded_ticks.copy()
    if np.isfinite(pos):
        actual[j] = pos
    tau = gravity_torque(*ctx, actual)
    return dict(
        phase=phase, direction=direction,
        load=decode_load(med("Present_Load")),
        load_raw=med("Present_Load"),
        current_a=decode_current(med("Present_Current")),
        current_raw=med("Present_Current"),
        velocity=med("Present_Velocity"),
        position=pos,
        temperature=med("Present_Temperature"),
        voltage=med("Present_Voltage"),
        tau=float(tau[j]),
        tau_all=[float(v) for v in tau],
    )


# ----------------------------------------------------------------- analysis
def _span(y):
    """Peak-to-peak ignoring NaN; NaN when nothing finite survived.

    np.ptp propagates NaN, and `nan < MIN_SPAN` is False -- so without this a
    channel whose every packet was rejected would be treated as NOT flat and
    could be ranked as a working sensor.
    """
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    return float(np.ptp(y)) if len(y) else float("nan")


def _kt_note(chan, slope, flat):
    """For the current channel, how the measured slope compares to Kt.

    The datasheet's Kt (8 kg.cm/A, output-referenced) predicts exactly how many
    amps a given joint torque costs: 1.274 A per N.m. That turns a correlation
    into a PHYSICAL check. R^2 alone can be high for a channel that tracks
    something incidental -- back-EMF from velocity, say, which in a
    constant-speed sweep is nearly constant and would correlate with anything
    monotonic in the pose. A slope within ~2x of 1/Kt is hard to fake.

    Ratios far below 1 mean the register moves but reports far less current
    than the torque requires: a scaled or clipped register, or an LSB other
    than the assumed 6.5 mA. Ratios far above 1 mean it is reading something
    that is not this joint's torque.
    """
    if chan != "current" or flat or not np.isfinite(slope) or slope == 0:
        return ""
    # Band is asymmetric on purpose. Kt describes an ideal, lossless conversion,
    # but the real joint pays gearbox friction on top of the load -- and this
    # arm's sysid fit wants 16x the MJCF's nominal joint friction, so the losses
    # are not small. Real current should therefore come out AT OR ABOVE the Kt
    # prediction. A ratio below ~0.7 means the register reports less current
    # than the physics requires, which points at the assumed 6.5 mA/LSB or at a
    # clipped register rather than at the torque.
    ratio = abs(slope) / A_PER_NM
    verdict = ("consistent with Kt (losses included)" if 0.7 <= ratio <= 3.0
               else "LOW vs Kt -- suspect the LSB scale" if ratio < 0.7
               else "HIGH vs Kt -- not this joint's torque?")
    return f"   [{ratio:.2f}x Kt-predicted, {verdict}]"


def analyse(name, rows):
    """Per-protocol R^2 of each candidate channel against modelled torque."""
    print(f"\n--- {name} ---")
    verdicts = {}
    for phase in ("static", "moving", "error", "stall"):
        sub = [r for r in rows if r["phase"] == phase]
        if not sub:
            continue
        tau = np.array([r["tau"] for r in sub])
        tau_span = float(np.ptp(tau))
        gravity_ok = tau_span >= MIN_TAU_SPAN and phase in ("static", "moving")
        print(f"  {phase:7s} n={len(sub):3d}  tau span {tau_span:.3f} N.m"
              + ("" if tau_span >= MIN_TAU_SPAN else
                 "   <- TOO SMALL: gravity cannot load this joint, "
                 "results below are meaningless"))
        if tau_span < MIN_TAU_SPAN:
            verdicts[f"{phase}/untestable"] = dict(r2=0.0, slope=0.0, n=len(sub),
                                                   span=0.0, flat=True,
                                                   untestable=True)
        for chan, key in (("load", "load"), ("current", "current_a")):
            y = np.array([r[key] for r in sub])
            if phase == "moving":
                # Split by direction: gravity opposes one way, assists the
                # other. A pooled fit hides exactly the effect we are after.
                for d in (+1, -1):
                    m = np.array([r["direction"] == d for r in sub])
                    if m.sum() < 3:
                        continue
                    s, r2, n = fit(tau[m], y[m])
                    span = _span(y[m])
                    flat = (not np.isfinite(span)) or span < MIN_SPAN[chan]
                    print(f"      {chan:8s} dir{d:+d}  R2={r2:5.3f}  "
                          f"slope={s:+.4g}  span={span:.4g}"
                          + _kt_note(chan, s, flat)
                          + ("   (flat: span below noise floor)" if flat else ""))
                    verdicts[f"{phase}/{chan}/dir{d:+d}"] = dict(
                        r2=r2, slope=s, n=n, span=span,
                        flat=flat or tau_span < MIN_TAU_SPAN)
                yp = y[np.array([r["direction"] == +1 for r in sub])]
                ym = y[np.array([r["direction"] == -1 for r in sub])]
                if len(yp) and len(ym):
                    print(f"      {chan:8s} direction split: "
                          f"mean(+)={yp.mean():+.4g} mean(-)={ym.mean():+.4g} "
                          f"delta={yp.mean()-ym.mean():+.4g}")
            else:
                s, r2, n = fit(tau, y)
                span = _span(y)
                flat = (not np.isfinite(span)) or span < MIN_SPAN[chan]
                print(f"      {chan:8s}        R2={r2:5.3f}  "
                      f"slope={s:+.4g}  span={span:.4g}"
                      + _kt_note(chan, s, flat)
                      + ("   (flat: span below noise floor)" if flat else ""))
                verdicts[f"{phase}/{chan}"] = dict(
                    r2=r2, slope=s, n=n, span=span,
                    flat=flat or tau_span < MIN_TAU_SPAN)
    return verdicts


def summarise(results):
    print("\n" + "=" * 72)
    print("WHICH CHANNELS CARRY TORQUE")
    print("=" * 72)
    if GLITCHES:
        total = sum(v for k, v in GLITCHES.items() if k != "temp_spike_rejected")
        print(f"\n  BUS GLITCHES: {GLITCHES}")
        if total:
            print("  Out-of-range values were rejected as corrupt packets, and")
            print("  fits are MAD-trimmed, so these did not enter the numbers.")
            print("  But a noisy bus is worth fixing before trusting a marginal")
            print("  result: check the cable and the daisy-chain connectors.")
        print()
    usable = []
    for name, v in results.items():
        # Rank only channels that actually MOVED. A flat channel with a lucky
        # R^2 is not a measurement, and ranking by R^2 alone would surface it.
        live = {k: d for k, d in v.items() if not d.get("flat", False)}
        best = max(live.items(), key=lambda kv: kv[1]["r2"], default=None)
        if best is None:
            why = ("no usable gravity torque on this joint -- run --stall"
                   if all(d.get("untestable") for d in v.values()) or not v
                   else "every channel flat (span below noise floor)")
            print(f"  {name:14s} {why}")
            continue
        k, d = best
        mark = ("USABLE" if d["r2"] >= R2_USABLE
                else "weak" if d["r2"] >= R2_WEAK else "-")
        print(f"  {name:14s} best {k:26s} R2={d['r2']:5.3f} "
              f"span={d['span']:.4g}  {mark}")
        if d["r2"] >= R2_USABLE:
            usable.append((name, k, d["r2"]))
    print()
    if usable:
        print("  At least one protocol/register pair carries torque on:")
        for n, k, r2 in usable:
            print(f"    {n:14s} via {k}  (R2={r2:.3f})")
        print("\n  This CONTRADICTS the single-channel conclusion in")
        print("  CONTINUE_CONTEXT.md section 1. Before acting on it, check the")
        print("  static rows for the same joint: if static is flat and moving")
        print("  is not, the register works and the OLD PROTOCOL was the")
        print("  problem, which also means the sim's load_channels mask")
        print("  (0,0,0,0,0,1) is throwing away real signal.")
    else:
        print("  No protocol produced R2 >= 0.5 on any joint. That is a much")
        print("  stronger negative than the original static-only result: it")
        print("  now also covers Present_Current and three loading conditions")
        print("  the first pass never tried. The one-channel mask stands.")


def plan(args):
    print("probe_load.py plan (dry run -- no hardware touched)\n")
    names = [args.joint] if args.joint else list(C.NAMES)
    zero = (C.TICK_LO + C.TICK_HI) / 2.0
    print(f"  registers : {', '.join(REGISTERS)}")
    print(f"  joints    : {', '.join(names)}")
    print(f"  protocols : static, moving, error"
          + (", stall" if args.stall else "  (stall OFF; pass --stall)"))
    per = N_POSES * SAMPLES * SAMPLE_DT + N_POSES * SETTLE_S
    per += 2 * MOVE_STEPS * MOVE_DWELL + 2 * 1.2
    per += (N_POSES - 1) * (1.0 + SAMPLES * SAMPLE_DT)
    if args.stall:
        per += 2 * (args.stall_s + 2.2)
    print(f"\n  ~{per:.0f} s per joint, ~{per*len(names)/60:.1f} min total")
    for n in names:
        j = C.NAMES.index(n)
        ps = poses_for(j, zero)
        print(f"    {n:14s} ticks {ps[0][j]:.0f} .. {ps[-1][j]:.0f} "
              f"(limits {C.TICK_LO[j]:.0f}..{C.TICK_HI[j]:.0f})")
    print("\n  Nothing here writes EEPROM. Temperature is checked every sample.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default=None)
    p.add_argument("--joint", default=None, help="one joint (default: all six)")
    p.add_argument("--out", default="load_probe.json")
    p.add_argument("--stall", action="store_true",
                   help="add the stall probe (large torque; opt-in)")
    # Datasheet 7-11: >2 A sustained for 2 s disables the output and latches an
    # over-current flag. Stall current IS 2-2.5 A, so a stall probe sits right
    # on that boundary. 1.2 s keeps a real margin under the 2 s trip, and
    # --stall-torque-limit caps the current well below 2 A anyway. Raising this
    # past ~1.8 s will start tripping servos into protection mid-run.
    p.add_argument("--stall-s", type=float, default=1.2)
    p.add_argument("--stall-torque-limit", type=int, default=400,
                   help="Torque_Limit during stall, of 1000")
    # Datasheet 7-11: the servo cuts its own torque output above 70 C. 55 C
    # leaves margin to stop the experiment before the hardware stops it for us
    # -- a servo that disables torque mid-sweep would silently produce a run of
    # zero-load samples that look like a dead channel.
    p.add_argument("--max-temp", type=float, default=55.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes", action="store_true")
    a = p.parse_args()

    if a.dry_run:
        return plan(a)
    if not a.port:
        sys.exit("--port is required (or use --dry-run)")
    if FeetechMotorsBus is None:
        sys.exit(f"Could not import lerobot motor classes: {_IMPORT_ERR}")

    import mujoco
    from lift_env import _SCENE
    model = mujoco.MjModel.from_xml_path(_SCENE)
    data = mujoco.MjData(model)
    jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
    qadr = np.array([model.jnt_qposadr[j] for j in jid])
    dadr = np.array([model.jnt_dofadr[j] for j in jid])
    ctx = (model, data, mujoco, qadr, dadr)

    names = [a.joint] if a.joint else list(C.NAMES)
    for n in names:
        if n not in C.NAMES:
            sys.exit(f"unknown joint {n}; expected one of {list(C.NAMES)}")

    zero = (C.TICK_LO + C.TICK_HI) / 2.0
    bus = build_bus(a.port)
    print("Connected. Moving to the zero pose...")
    goto(bus, zero, settle=2.5)

    probe = read_all(bus)
    missing = [r for r in REGISTERS if not np.isfinite(probe[r]).any()]
    if missing:
        print(f"  NOT READABLE on this firmware: {', '.join(missing)}")
        if "Present_Current" in missing:
            print("  Present_Current unavailable -- the main new signal in this")
            print("  script is absent, so a null result here says little more")
            print("  than measure_load.py already did.")
    else:
        print(f"  all {len(REGISTERS)} registers readable, including "
              f"Present_Current")
    print(f"  temperatures: {probe['Present_Temperature']}")

    if not a.yes:
        input("Workspace clear? Slow bounded motions"
              + (" plus a time-boxed stall" if a.stall else "")
              + ". Press Enter...")

    results, raw = {}, {}
    try:
        for n in names:
            j = C.NAMES.index(n)
            ps = poses_for(j, zero)
            print(f"\n=== {n} ===")
            rows = []
            print("  static...");  rows += run_static(bus, j, ps, ctx, a.max_temp)
            print("  moving...");  rows += run_moving(bus, j, ps, ctx, a.max_temp)
            print("  error...");   rows += run_error(bus, j, ps, ctx, a.max_temp)
            if a.stall:
                print("  stall...")
                rows += run_stall(bus, j, zero, ctx, a.max_temp,
                                  a.stall_s, a.stall_torque_limit)
            goto(bus, zero, settle=1.2)
            raw[n] = rows
            results[n] = analyse(n, rows)
    finally:
        goto(bus, zero, settle=1.5)
        bus.disconnect()

    summarise(results)
    with open(a.out, "w") as f:
        json.dump(dict(fits=results, rows=raw), f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
