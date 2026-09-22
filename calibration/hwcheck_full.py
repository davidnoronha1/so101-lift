#!/usr/bin/env python3
"""Complete hardware characterisation of the SO-101 arm. One run, one file.

Supersedes probe_load.py and the gravity phase of measure_load.py. Everything
here is something the sim currently GUESSES, or something a previous protocol
got wrong. Results land in hwcheck_full.json.

WHAT IT MEASURES, and why each one matters

  comms     Round-trip latency and dropout rate per register. Sets the ceiling
            on deploy's control rate, and tells you whether a marginal result
            elsewhere is the arm or the cable.

  encoder   Position noise at rest. DRConfig.obs_joint_noise_rad is currently
            0.008 with the comment "~5 ticks of encoder jitter" -- a guess that
            has never been measured. This measures it.

  velocity  Whether Present_Velocity is usable, and its LSB scale, by
            regressing it against d(position)/dt. deploy.py currently
            finite-differences position to get qd because nobody checked. If
            this register works, deploy should read it instead.

  torque    The big one. Does any channel report torque? Two independent
            regressors, because gravity alone cannot answer it:
              * vs qfrc_bias      -- only valid where gravity actually loads
                                     the joint. arm_base rotates about a
                                     VERTICAL axis, so its gravity torque span
                                     is 0.0000 N.m at every pose; same for
                                     wrist roll and the gripper. Regressing
                                     against a constant is how the first run
                                     produced "arm_base USABLE, slope +7422".
              * vs |position error| -- valid for ALL SIX. Under PD control the
                                     commanded torque is proportional to error,
                                     so this loads every joint regardless of
                                     its axis.
            Sampled while MOVING and under ERROR, never only at rest: the
            datasheet's 6 mA idle current (5-6) means a settled geared servo
            draws nothing whatever the load, which is exactly what made the
            original static-only sweep read as a dead sensor.

  gripper   Grasp signature: jaws on air vs closed on themselves. The one
            channel already known to work; re-measured here so all six sit in
            one file on one protocol.

  supply    Voltage sag and temperature drift across the whole run. A sagging
            supply fakes a load trend; a servo above 70 C cuts its own torque
            output (datasheet 7-11) and would produce a run of zero-load
            samples that look like a dead channel.

  speed     Peak no-load velocity and command->motion latency. Cross-checks
            the datasheet's 0.238 s/60 deg and the sysid fit's 2-3 step delay.

ROBUSTNESS
    Every phase is independently wrapped. A phase that raises is recorded as
    failed and the run continues; results are flushed to disk after each phase
    of each joint, so an abort never costs more than the phase in flight. Use
    --only / --skip to re-run one phase without repeating the rest.

SAFETY
    Motions stay inside the calibrated tick range. Temperature aborts above
    --max-temp (default 55 C, datasheet cutoff is 70) but only after three
    confirming re-reads, because a single hot sample is a bad packet, not a hot
    motor. --stall is opt-in and time-boxed under the 2 s over-current trip.
    Nothing writes EEPROM.

    python hwcheck_full.py --dry-run
    python hwcheck_full.py --port /dev/ttyACM0 --stall
    python hwcheck_full.py --port /dev/ttyACM0 --only torque --joint arm_shoulder
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import so101_calib as C

# ---------------------------------------------------------------- constants
REGISTERS = ("Present_Position", "Present_Load", "Present_Current",
             "Present_Velocity", "Present_Voltage", "Present_Temperature")

# Present_Load and Present_Velocity are SIGNED: lerobot's MODEL_ENCODING_TABLE
# lists them with sign bit 10 and 15, so sync_read has already unpacked the sign
# by the time we see it. An earlier (0, 2047) bound on Present_Load rejected
# every negative reading as corrupt -- 5156 in one run, 39/40 of them in the
# gravity-ASSISTED direction, silently deleting one arm of the comparison the
# moving protocol exists to make.
VALID_RANGE = {
    "Present_Position": (0, 4095),
    "Present_Load": (-2047, 2047),
    "Present_Current": (-4095, 4095),
    "Present_Velocity": (-4095, 4095),
    "Present_Voltage": (0, 250),
    "Present_Temperature": (-5, 100),
}

# Datasheet 501-STS3215.pdf rev A/0. Kt is OUTPUT-referenced (16.5 kg.cm at 2 A
# stall = 8.25 kg.cm/A, matching the quoted 8), so it converts straight against
# MuJoCo's qfrc_bias with no gear ratio.
KT_NM_PER_A = 8.0 * 0.0980665      # 0.785 N.m/A
A_PER_NM = 1.0 / KT_NM_PER_A       # 1.274 A/N.m
IDLE_CURRENT_A = 0.006             # 5-6, at stopped
RATED_CURRENT_A = 0.5              # 5-9, at 6 V
DATASHEET_DEG_PER_S = 60.0 / 0.238  # 5-2, no-load at 6 V -> 252 deg/s

# ~6.5 mA/LSB is the conventional STS/SCS figure and is NOT in the datasheet,
# which lists the feedback channels (7-10) without register encodings. The Kt
# cross-check reports how far off it is; if several joints agree on a constant
# factor, rescale this rather than disbelieving the channel.
CURRENT_LSB_A = 0.0065

MIN_SPAN = {"load": 0.020, "current": 0.065}   # ~20 and ~10 LSB
MIN_TAU_SPAN = 0.05        # N.m; below this gravity cannot load the joint
MIN_ERR_SPAN = 0.05        # rad; below this the error regressor is degenerate
R2_USABLE, R2_WEAK = 0.5, 0.25

N_POSES = 7
SPAN_FRACTION = 0.55
SETTLE_S = 0.8
SAMPLES = 10
SAMPLE_DT = 0.02
MOVE_STEPS = 40
MOVE_DWELL = 0.10

PHASES = ("comms", "encoder", "velocity", "torque", "gripper", "supply", "speed")

try:
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
except ImportError as e:                       # pragma: no cover - hardware only
    FeetechMotorsBus = None
    _IMPORT_ERR = e

GLITCHES: dict[str, int] = {}
_SUPPLY: list[tuple[float, float, float]] = []   # (t, min_voltage, max_temp)


# ------------------------------------------------------------------- io
def build_bus(port):
    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def decode_load(raw: float) -> float:
    """Present_Load -> signed [-1, 1]. NaN in, NaN out."""
    if not np.isfinite(raw):
        return float("nan")
    v = int(round(raw))
    if abs(v) > 1023:                       # sign bit still packed
        sign = -1.0 if (v & 0x400) else 1.0
        return sign * (v & 0x3FF) / 1023.0
    return float(v) / 1023.0


def decode_current(raw: float) -> float:
    """Present_Current -> amps (magnitude). NaN in, NaN out."""
    if not np.isfinite(raw):
        return float("nan")
    return abs(float(raw)) * CURRENT_LSB_A


def read_all(bus, retries: int = 2) -> dict:
    out = {}
    for reg in REGISTERS:
        lo, hi = VALID_RANGE[reg]
        vals = np.full(len(C.NAMES), np.nan)
        for _ in range(retries + 1):
            try:
                raw = bus.sync_read(reg, normalize=False)
                v = np.array([float(raw[n]) for n in C.NAMES])
            except Exception as e:
                out.setdefault("_errors", {})[reg] = str(e)
                GLITCHES[f"{reg}/exception"] = GLITCHES.get(f"{reg}/exception", 0) + 1
                break
            ok = (v >= lo) & (v <= hi)
            vals = np.where(ok, v, vals)
            if ok.all():
                break
            GLITCHES[reg] = GLITCHES.get(reg, 0) + int((~ok).sum())
        out[reg] = vals
    v, t = out.get("Present_Voltage"), out.get("Present_Temperature")
    if v is not None and np.isfinite(v).any():
        _SUPPLY.append((time.time(), float(np.nanmin(v)),
                        float(np.nanmax(t)) if t is not None
                        and np.isfinite(t).any() else np.nan))
    return out


def goto(bus, ticks, settle=SETTLE_S):
    ticks = np.clip(np.asarray(ticks, float), C.TICK_LO, C.TICK_HI)
    bus.sync_write("Goal_Position",
                   {n: int(round(t)) for n, t in zip(C.NAMES, ticks)},
                   normalize=False)
    if settle:
        time.sleep(settle)
    return ticks


def check_temp(bus, rec, max_temp, where, confirmations=3):
    """Abort on SUSTAINED heat only. A lone hot sample is a bad packet: a servo
    cannot gain 30 C between two reads 20 ms apart, and the first hardware run
    of the predecessor script tripped on exactly that."""
    if max_temp <= 0:
        return
    t = rec.get("Present_Temperature")
    if t is None or not np.isfinite(t).any() or np.nanmax(t) <= max_temp:
        return
    for _ in range(confirmations):
        time.sleep(0.03)
        again = read_all(bus)["Present_Temperature"]
        if not (np.isfinite(again).any() and np.nanmax(again) > max_temp):
            GLITCHES["temp_spike_rejected"] = GLITCHES.get("temp_spike_rejected", 0) + 1
            return
    raise RuntimeError(f"temperature {np.nanmax(t):.0f} C sustained over "
                       f"{max_temp:.0f} during {where}; datasheet cutoff is 70. "
                       f"Cool the arm or pass --max-temp 0.")


# -------------------------------------------------------------- statistics
def _span(y) -> float:
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    return float(np.ptp(y)) if len(y) else float("nan")


def fit(x, y):
    """(slope, intercept, r2, n, span) for y ~ x, NaN-safe, outliers trimmed.

    `span` is the peak-to-peak of y AFTER trimming, and callers must use it
    rather than computing their own. Measuring span on untrimmed data defeats
    the MIN_SPAN guard with exactly the corruption the guard exists to catch:
    in testing, a genuinely flat channel (0.006 A idle current at rest, per
    datasheet 5-6) reported span 1.607 A off a single bad packet and so was
    not marked flat, while the regression -- correctly run on trimmed data --
    returned r2 = 0. Reported dynamic range and fitted data must agree.

    Trims RESIDUALS rather than y: when y has the genuine trend we are testing
    for, that trend inflates MAD(y) and the filter stops firing on exactly the
    data that matters.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3 or np.ptp(x) < 1e-9 or np.ptp(y) < 1e-12:
        return 0.0, 0.0, 0.0, len(x), _span(y)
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
            return 0.0, 0.0, 0.0, len(x), _span(y)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return (float(coef[0]), float(coef[1]),
            (1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0), len(x), _span(y))


def kt_ratio(slope_a_per_nm):
    """Measured A/N.m against the datasheet's 1.274. Band is asymmetric because
    gearbox friction makes real current sit AT OR ABOVE the ideal."""
    if not np.isfinite(slope_a_per_nm) or slope_a_per_nm == 0:
        return None, ""
    r = abs(slope_a_per_nm) / A_PER_NM
    v = ("consistent with Kt" if 0.7 <= r <= 3.0
         else "LOW -- suspect CURRENT_LSB_A" if r < 0.7
         else "HIGH -- not this joint's torque?")
    return r, f" [{r:.2f}x Kt, {v}]"


# ------------------------------------------------------------------- sim
def make_ctx():
    import mujoco
    from lift_env import _SCENE
    model = mujoco.MjModel.from_xml_path(_SCENE)
    data = mujoco.MjData(model)
    jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
    return (mujoco, model, data,
            np.array([model.jnt_qposadr[j] for j in jid]),
            np.array([model.jnt_dofadr[j] for j in jid]))


def gravity_torque(ctx, ticks):
    mujoco, model, data, qadr, dadr = ctx
    mujoco.mj_resetData(model, data)
    data.qpos[qadr] = C.ticks_to_rad(np.asarray(ticks, float))
    mujoco.mj_forward(model, data)
    return data.qfrc_bias[dadr].copy()


def poses_for(j, zero, n=N_POSES):
    lo, hi = C.TICK_LO[j], C.TICK_HI[j]
    mid, half = (lo + hi) / 2.0, (hi - lo) * SPAN_FRACTION / 2.0
    out = []
    for f in np.linspace(-1.0, 1.0, n):
        p = zero.copy()
        p[j] = np.clip(mid + f * half, lo, hi)
        out.append(p)
    return out


# ---------------------------------------------------------------- phases
def phase_comms(bus, zero, args, ctx):
    """Round-trip latency and error rate per register."""
    goto(bus, zero, 1.0)
    out = {}
    for reg in REGISTERS:
        lat, bad = [], 0
        for _ in range(40):
            t0 = time.perf_counter()
            try:
                raw = bus.sync_read(reg, normalize=False)
                v = np.array([float(raw[n]) for n in C.NAMES])
                lo, hi = VALID_RANGE[reg]
                bad += int(((v < lo) | (v > hi)).sum())
            except Exception:
                bad += len(C.NAMES)
            lat.append((time.perf_counter() - t0) * 1e3)
        out[reg] = dict(ms_median=float(np.median(lat)),
                        ms_p95=float(np.percentile(lat, 95)),
                        bad_values=bad, samples=40 * len(C.NAMES))
        print(f"    {reg:22s} {np.median(lat):6.2f} ms  p95 "
              f"{np.percentile(lat,95):6.2f}  bad {bad}/{40*len(C.NAMES)}")
    full = sum(v["ms_median"] for v in out.values())
    print(f"    all {len(REGISTERS)} registers: {full:.1f} ms/cycle "
          f"-> {1000.0/max(full,1e-6):.0f} Hz ceiling "
          f"(deploy runs at 20 Hz = 50 ms)")
    out["_full_cycle_ms"] = full
    return out


def phase_encoder(bus, zero, args, ctx):
    """Encoder noise at rest -> DRConfig.obs_joint_noise_rad."""
    goto(bus, zero, 2.0)
    rows = []
    for _ in range(120):
        rows.append(read_all(bus)["Present_Position"])
        time.sleep(0.02)
    a = np.array(rows, float)
    out = {}
    print(f"    {'joint':14}{'sd ticks':>10}{'sd rad':>10}{'p2p ticks':>11}")
    for j, n in enumerate(C.NAMES):
        col = a[:, j][np.isfinite(a[:, j])]
        sd = float(np.std(col)) if len(col) > 2 else float("nan")
        out[n] = dict(sd_ticks=sd, sd_rad=sd * C.TICK2RAD,
                      p2p_ticks=float(np.ptp(col)) if len(col) else float("nan"),
                      n=len(col))
        print(f"    {n:14}{sd:10.3f}{sd*C.TICK2RAD:10.5f}"
              f"{np.ptp(col) if len(col) else np.nan:11.1f}")
    sds = [v["sd_rad"] for v in out.values() if np.isfinite(v["sd_rad"])]
    if sds:
        out["_suggested_obs_joint_noise_rad"] = float(np.max(sds))
        print(f"    -> obs_joint_noise_rad = {np.max(sds):.5f} "
              f"(worst joint; currently 0.008)")
    return out


def phase_velocity(bus, zero, args, ctx, j=None):
    """Is Present_Velocity usable, and at what scale?"""
    out = {}
    for name in ([C.NAMES[j]] if j is not None else C.NAMES):
        jj = C.NAMES.index(name)
        ps = poses_for(jj, zero)
        goto(bus, ps[0], 1.2)
        way = np.linspace(ps[0][jj], ps[-1][jj], MOVE_STEPS)
        t_prev = pos_prev = None
        meas, rep = [], []
        for tgt in way:
            p = ps[0].copy()
            p[jj] = tgt
            goto(bus, p, 0.0)
            time.sleep(MOVE_DWELL)
            rec = read_all(bus)
            check_temp(bus, rec, args.max_temp, "velocity")
            now = time.perf_counter()
            pos, vel = rec["Present_Position"][jj], rec["Present_Velocity"][jj]
            if t_prev is not None and np.isfinite(pos) and np.isfinite(pos_prev):
                dt = now - t_prev
                if dt > 1e-4:
                    meas.append((pos - pos_prev) / dt)   # ticks/s
                    rep.append(vel)
            t_prev, pos_prev = now, pos
        s, b, r2, n, _sp = fit(rep, meas)
        out[name] = dict(slope_ticks_per_s_per_lsb=s, intercept=b, r2=r2, n=n,
                         reported_span=_span(rep))
        print(f"    {name:14s} r2={r2:5.3f}  {s:+8.3f} (ticks/s)/LSB  n={n}")
    # A per-joint verdict, and a GLOBAL one that requires a majority. The
    # earlier version declared `usable=True` off a single passing joint and then
    # published the median slope -- which, with one passer, is just that joint's
    # slope -- as if it were a bus-wide constant. On the real arm exactly one
    # joint passed (arm_wrist, r2=0.900, span 850 LSB) while the other five sat
    # at r2 <= 0.19 with near-zero slopes and large constant intercepts, i.e. the
    # register reporting a fixed number unrelated to actual speed. Generalising
    # from the one channel that worked is the same mistake measure_load.py made
    # in the other direction, and it would have put a sensor on one obs channel
    # and a finite difference on five.
    good = {k: v for k, v in out.items() if v["r2"] >= R2_USABLE}
    for k, v in out.items():
        v["usable"] = v["r2"] >= R2_USABLE
    n_ok = len(good)
    if n_ok >= 4:
        sl = float(np.median([v["slope_ticks_per_s_per_lsb"] for v in good.values()]))
        out["_verdict"] = dict(usable=True, n_usable=n_ok,
                               usable_joints=sorted(good),
                               ticks_per_s_per_lsb=sl,
                               rad_per_s_per_lsb=sl * C.TICK2RAD)
        print(f"    -> USABLE on {n_ok}/{len(C.NAMES)} joints, "
              f"{sl*C.TICK2RAD:.5f} (rad/s)/LSB. deploy.py can read this "
              f"instead of finite-differencing position.")
    else:
        out["_verdict"] = dict(usable=False, n_usable=n_ok,
                               usable_joints=sorted(good))
        print(f"    -> NOT usable: only {n_ok}/{len(C.NAMES)} joints "
              f"({', '.join(sorted(good)) or 'none'}) carry a real speed signal. "
              f"deploy.py's finite difference stays -- mixing a sensor on some "
              f"channels with a finite difference on the rest puts two noise "
              f"characteristics in one obs vector.")
    return out


def _condense(rec, j, cmd_ticks, ctx, phase, direction):
    pos = rec["Present_Position"][j]
    actual = np.asarray(cmd_ticks, float).copy()
    if np.isfinite(pos):
        actual[j] = pos
    tau = gravity_torque(ctx, actual)
    err_ticks = (cmd_ticks[j] - pos) if np.isfinite(pos) else np.nan
    return dict(phase=phase, direction=direction,
                load=decode_load(rec["Present_Load"][j]),
                current_a=decode_current(rec["Present_Current"][j]),
                velocity=float(rec["Present_Velocity"][j]),
                position=float(pos), tau=float(tau[j]),
                err_rad=float(abs(err_ticks) * C.TICK2RAD)
                if np.isfinite(err_ticks) else float("nan"))


def phase_torque(bus, zero, args, ctx, j):
    """static / moving / error (/ stall) rows for one joint."""
    ps = poses_for(j, zero)
    rows = []
    for p in ps:                                       # static
        goto(bus, p, SETTLE_S)
        for _ in range(SAMPLES):
            rec = read_all(bus)
            check_temp(bus, rec, args.max_temp, "static")
            rows.append(_condense(rec, j, p, ctx, "static", 0))
            time.sleep(SAMPLE_DT)
    for d, seq in ((+1, ps), (-1, list(reversed(ps)))):  # moving
        goto(bus, seq[0], 1.2)
        for tgt in np.linspace(seq[0][j], seq[-1][j], MOVE_STEPS):
            p = seq[0].copy()
            p[j] = tgt
            goto(bus, p, 0.0)
            time.sleep(MOVE_DWELL)
            rec = read_all(bus)
            check_temp(bus, rec, args.max_temp, "moving")
            rows.append(_condense(rec, j, p, ctx, "moving", d))
    span = C.TICK_HI[j] - C.TICK_LO[j]                  # error
    for p in ps[:-1]:
        goto(bus, p, 1.0)
        step = p.copy()
        step[j] = np.clip(p[j] + 0.15 * span, C.TICK_LO[j], C.TICK_HI[j])
        goto(bus, step, 0.0)
        for _ in range(SAMPLES):
            rec = read_all(bus)
            check_temp(bus, rec, args.max_temp, "error")
            rows.append(_condense(rec, j, step, ctx, "error", +1))
            time.sleep(SAMPLE_DT)
    if args.stall:                                      # stall
        name = C.NAMES[j]
        prev = None
        try:
            prev = bus.read("Torque_Limit", name, normalize=False)
            bus.write("Torque_Limit", name, int(args.stall_torque_limit),
                      normalize=False)
            for d in (+1, -1):
                goto(bus, zero, 1.2)
                tgt = zero.copy()
                tgt[j] = C.TICK_HI[j] if d > 0 else C.TICK_LO[j]
                goto(bus, tgt, 0.0)
                t0, taken = time.time(), 0
                # Bounded by BOTH time and count: with a fast bus the time
                # limit alone let this collect thousands of samples, which
                # then dominate every pooled statistic downstream.
                while time.time() - t0 < args.stall_s and taken < 60:
                    rec = read_all(bus)
                    check_temp(bus, rec, args.max_temp, "stall")
                    rows.append(_condense(rec, j, tgt, ctx, "stall", d))
                    taken += 1
                    time.sleep(SAMPLE_DT)
                goto(bus, zero, 1.0)
        except Exception as e:
            print(f"    stall skipped: {e}")
        finally:
            if prev is not None:
                try:
                    bus.write("Torque_Limit", name, int(prev), normalize=False)
                except Exception:
                    print("    WARNING: could not restore Torque_Limit")
    goto(bus, zero, 1.0)
    return rows


def phase_gripper(bus, zero, args, ctx):
    """Grasp signature: open, closed on air, clamped shut."""
    jg = C.NAMES.index("arm_gripper")
    out = {}
    for label, frac in (("open", 0.95), ("mid", 0.5), ("closed", 0.02)):
        p = zero.copy()
        p[jg] = C.TICK_LO[jg] + frac * (C.TICK_HI[jg] - C.TICK_LO[jg])
        goto(bus, p, 1.2)
        acc = []
        for _ in range(SAMPLES * 2):
            rec = read_all(bus)
            check_temp(bus, rec, args.max_temp, "gripper")
            acc.append((decode_load(rec["Present_Load"][jg]),
                        decode_current(rec["Present_Current"][jg])))
            time.sleep(SAMPLE_DT)
        a = np.array(acc, float)
        out[label] = dict(load=float(np.nanmedian(a[:, 0])),
                          load_sd=float(np.nanstd(a[:, 0])),
                          current_a=float(np.nanmedian(a[:, 1])))
        print(f"    {label:8s} load {out[label]['load']:+.4f} "
              f"+/-{out[label]['load_sd']:.4f}   "
              f"current {out[label]['current_a']:.4f} A")
    # Separation has to beat the NOISE, not a fixed constant. The predecessor
    # called 0.0235 "usable" while the per-state sd was 0.43 -- 18x larger, so
    # the two states were statistically indistinguishable.
    sep = abs(out["closed"]["load"] - out["open"]["load"])
    noise = max(out["closed"]["load_sd"], out["open"]["load_sd"], 1e-9)
    snr = sep / noise
    out["_separation"], out["_snr"] = sep, snr
    print(f"    -> open/closed load separation {sep:.4f} vs noise "
          f"{noise:.4f}  SNR {snr:.1f} "
          f"({'usable' if snr >= 3.0 else 'NOT SEPARABLE'})")
    goto(bus, zero, 1.0)
    return out


def phase_speed(bus, zero, args, ctx, j):
    """Peak no-load velocity and command->motion latency."""
    lo, hi = C.TICK_LO[j], C.TICK_HI[j]
    start = zero.copy()
    start[j] = lo + 0.25 * (hi - lo)
    goto(bus, start, 1.5)
    tgt = start.copy()
    tgt[j] = lo + 0.75 * (hi - lo)
    # ONLY Present_Position here. read_all costs one round trip per register,
    # ~6x the latency, which would put the sampling period in the same order as
    # the 100-150 ms action delay being measured -- the instrument would be
    # slower than the effect. The comms phase reports the actual per-register
    # cost; onset resolution is bounded by it.
    def _pos():
        try:
            raw = bus.sync_read("Present_Position", normalize=False)
            v = float(raw[C.NAMES[j]])
            lo, hi = VALID_RANGE["Present_Position"]
            return v if lo <= v <= hi else np.nan
        except Exception:
            return np.nan
    p0 = _pos()
    t0 = time.perf_counter()
    goto(bus, tgt, 0.0)
    trace = []
    while time.perf_counter() - t0 < 1.5:
        trace.append((time.perf_counter() - t0, _pos()))
    tr = np.array([(t, p) for t, p in trace if np.isfinite(p)], float)
    onset = float("nan")
    if len(tr) > 3:
        moved = np.where(np.abs(tr[:, 1] - p0) > 3.0)[0]
        if len(moved):
            onset = float(tr[moved[0], 0])
    v = (np.diff(tr[:, 1]) / np.maximum(np.diff(tr[:, 0]), 1e-6)
         if len(tr) > 2 else np.array([np.nan]))
    peak = float(np.nanmax(np.abs(v))) if len(v) else float("nan")
    out = dict(onset_s=onset, onset_control_steps=onset * 20.0,
               peak_ticks_per_s=peak, peak_deg_per_s=peak * 360.0 / 4096.0,
               datasheet_deg_per_s=DATASHEET_DEG_PER_S, n=len(tr))
    print(f"    {C.NAMES[j]:14s} onset {onset*1e3:6.1f} ms "
          f"({onset*20:.2f} control steps @20Hz)   peak "
          f"{out['peak_deg_per_s']:6.1f} deg/s "
          f"(datasheet {DATASHEET_DEG_PER_S:.0f})")
    goto(bus, zero, 1.0)
    return out


# --------------------------------------------------------------- analysis
def analyse_torque(name, rows):
    """Two regressors: gravity torque where valid, position error always."""
    print(f"\n  --- {name} torque ---")
    v = {}
    for phase in ("static", "moving", "error", "stall"):
        sub = [r for r in rows if r["phase"] == phase]
        if not sub:
            continue
        tau = np.array([r["tau"] for r in sub])
        err = np.array([r["err_rad"] for r in sub])
        tau_ok = _span(tau) >= MIN_TAU_SPAN
        err_ok = _span(err) >= MIN_ERR_SPAN
        print(f"    {phase:7s} n={len(sub):3d}  tau span {_span(tau):.3f} N.m"
              f"{'' if tau_ok else ' (gravity cannot load this joint)'}"
              f"   err span {_span(err):.3f} rad")
        for chan, key in (("load", "load"), ("current", "current_a")):
            y = np.array([r[key] for r in sub])
            for reg_name, xs, xok in (("tau", tau, tau_ok), ("err", err, err_ok)):
                groups = ([(0, np.ones(len(sub), bool))] if phase != "moving"
                          else [(d, np.array([r["direction"] == d for r in sub]))
                                for d in (+1, -1)])
                for d, m in groups:
                    if m.sum() < 3:
                        continue
                    s, _b, r2, n, span = fit(xs[m], y[m])
                    flat = (not np.isfinite(span)) or span < MIN_SPAN[chan]
                    note = ""
                    if chan == "current" and reg_name == "tau" and not flat:
                        _, note = kt_ratio(s)
                    key_ = (f"{phase}/{chan}/{reg_name}"
                            + (f"/dir{d:+d}" if phase == "moving" else ""))
                    v[key_] = dict(r2=r2, slope=s, n=n, span=span,
                                   usable=bool(xok and not flat
                                               and r2 >= R2_USABLE),
                                   flat=flat, regressor_ok=bool(xok))
                    if xok:
                        print(f"      {chan:7s} vs {reg_name}"
                              f"{f' dir{d:+d}' if phase=='moving' else '     '}"
                              f"  R2={r2:5.3f} slope={s:+.4g} span={span:.4g}"
                              f"{note}{' (flat)' if flat else ''}")
    return v


def summarise(results):
    print("\n" + "=" * 74)
    print("SUMMARY")
    print("=" * 74)
    if GLITCHES:
        print(f"  bus glitches: {GLITCHES}")
    tq = results.get("torque", {})
    usable = {}
    for name, v in tq.items():
        if not isinstance(v, dict):
            continue
        good = {k: d for k, d in v.items() if d.get("usable")}
        if good:
            k, d = max(good.items(), key=lambda kv: kv[1]["r2"])
            usable[name] = (k, d["r2"])
            print(f"  {name:14s} TORQUE OK   best {k:28s} R2={d['r2']:.3f}")
        else:
            live = {k: d for k, d in v.items() if d.get("regressor_ok")}
            why = ("no valid regressor -- gravity cannot load it and position "
                   "error span was too small; re-run with --stall"
                   if not live else "no channel reached R2 >= 0.5")
            print(f"  {name:14s} no torque signal ({why})")
    # The gripper has its OWN phase with a direct open/closed comparison, which
    # is a better test than a gravity or error sweep on a joint gravity cannot
    # load. Consulting only the torque phase reported "arm_gripper no signal"
    # on a run whose gripper phase separated open from closed by 0.297 with
    # essentially zero variance -- and whose mid reading, +0.04692, reproduced
    # measure_load.py's documented air value to five decimals.
    g = results.get("gripper", {})
    if isinstance(g, dict) and g.get("_snr", 0) >= 3.0 and \
            g.get("_separation", 0) >= MIN_SPAN["load"]:
        if "arm_gripper" not in usable:
            usable["arm_gripper"] = ("gripper-phase open/closed",
                                     float(g["_separation"]))
            print(f"  arm_gripper    TORQUE OK   via gripper phase, "
                  f"separation {g['_separation']:.4f} (SNR "
                  f"{min(g['_snr'],9999):.0f})")
    print()
    if usable:
        mask = tuple(1 if n in usable else 0 for n in C.NAMES)
        print(f"  Suggested TaskConfig.load_channels = {mask}")
        print(f"  (currently (0,0,0,0,0,1))")
        if sum(mask) > 1:
            print("\n  More than one channel carries torque, so the sim is")
            print("  discarding real signal. Before changing load_channels,")
            print("  check deploy.py can produce the SAME quantity: the sim")
            print("  feeds actuator_force/forcerange, and whatever is used here")
            print("  must be mapped onto that scale exactly as")
            print("  map_gripper_load already does for the gripper.")
    else:
        print("  No joint produced a usable torque channel on any protocol.")
        print("  That is now a strong negative: it covers Present_Current, two")
        print("  independent regressors, and four loading conditions.")
        print("  load_channels = (0,0,0,0,0,1) stands.")
    supply = results.get("_supply") or _SUPPLY
    if supply:
        a = np.array(supply, float)
        # PERCENTILES, not min/max. A raw max turns two corrupt packets into a
        # hardware scare: one run reported "36-80 C" when the true trace was a
        # flat 37-38 C for its whole length and exactly 2 of 2000 samples were
        # bad. Extremes of a glitchy channel are the glitches.
        v = a[np.isfinite(a[:, 1]), 1] / 10.0
        t = a[np.isfinite(a[:, 2]), 2]
        print(f"\n  supply: voltage {np.percentile(v,1):.2f}-"
              f"{np.percentile(v,99):.2f} V (p1-p99)   temperature "
              f"{np.percentile(t,1):.0f}-{np.percentile(t,99):.0f} C over "
              f"{(a[-1,0]-a[0,0])/60:.1f} min")
        hot = int((t > 60).sum())
        if hot > 0.01 * len(t):
            print(f"  NOTE: {hot}/{len(t)} samples over 60 C -- approaching the")
            print("  70 C cutoff, so late samples may under-report load.")
        elif hot:
            print(f"  ({hot}/{len(t)} isolated hot samples -- packet noise, "
                  f"not a hot arm)")
        if np.percentile(v, 50) > 8.0:
            print(f"\n  *** SUPPLY IS {np.percentile(v,50):.1f} V. The datasheet"
                  f" used for Kt, idle/stall")
            print("  current and no-load speed (501-STS3215.pdf) specifies a")
            print("  4.0-7.4 V part. This is a 12 V STS3215 variant, so ALL")
            print("  datasheet-derived constants above are for the wrong motor:")
            print("  the Kt ratio and CURRENT_LSB_A checks are not meaningful.")
            print("  R^2 is scale-invariant, so the DETECTION results stand.")


def plan(args, names):
    print("hwcheck_full.py plan (dry run -- no hardware touched)\n")
    print(f"  registers : {', '.join(REGISTERS)}")
    print(f"  joints    : {', '.join(names)}")
    print(f"  phases    : {', '.join(args.phases)}")
    per = (N_POSES * (SETTLE_S + SAMPLES * SAMPLE_DT)
           + 2 * (1.2 + MOVE_STEPS * MOVE_DWELL)
           + (N_POSES - 1) * (1.0 + SAMPLES * SAMPLE_DT))
    if args.stall:
        per += 2 * (args.stall_s + 2.2)
    tot = 0.0
    if "torque" in args.phases:
        tot += per * len(names)
    if "velocity" in args.phases:
        tot += (1.2 + MOVE_STEPS * MOVE_DWELL) * len(names)
    if "speed" in args.phases:
        tot += 3.0 * len(names)
    tot += 15 * ("comms" in args.phases) + 5 * ("encoder" in args.phases)
    tot += 8 * ("gripper" in args.phases)
    print(f"\n  ~{tot/60:.1f} min total")
    zero = C.TICK_ZERO.copy()
    print(f"\n  {'joint':14}{'sweep ticks':>18}{'limits':>16}{'gravity?':>10}")
    ctx = make_ctx()
    for n in names:
        j = C.NAMES.index(n)
        ps = poses_for(j, zero)
        taus = [gravity_torque(ctx, p)[j] for p in ps]
        g = "yes" if np.ptp(taus) >= MIN_TAU_SPAN else "NO (use err/stall)"
        print(f"  {n:14}{ps[0][j]:8.0f}..{ps[-1][j]:<8.0f}"
              f"{C.TICK_LO[j]:7.0f}..{C.TICK_HI[j]:<7.0f}{g:>10}")
    print("\n  Nothing writes EEPROM. Results flush after every phase.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default=None)
    p.add_argument("--joint", default=None)
    p.add_argument("--out", default="hwcheck_full.json")
    p.add_argument("--only", default=None,
                   help="comma-separated subset of: " + ",".join(PHASES))
    p.add_argument("--skip", default=None, help="comma-separated phases to skip")
    p.add_argument("--stall", action="store_true")
    p.add_argument("--stall-s", type=float, default=1.2,
                   help="datasheet: >2 A for 2 s latches over-current")
    p.add_argument("--stall-torque-limit", type=int, default=400)
    p.add_argument("--max-temp", type=float, default=55.0,
                   help="datasheet cutoff is 70 C; 0 disables")
    p.add_argument("--analyse", default=None, metavar="JSON",
                   help="re-print the summary from a saved run; no hardware. "
                        "Every raw sample is stored, so reporting fixes never "
                        "require repeating the bench work.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes", action="store_true")
    a = p.parse_args()

    a.phases = [x for x in (a.only.split(",") if a.only else list(PHASES))]
    if a.skip:
        a.phases = [x for x in a.phases if x not in a.skip.split(",")]
    for x in a.phases:
        if x not in PHASES:
            sys.exit(f"unknown phase {x}; expected from {PHASES}")
    names = [a.joint] if a.joint else list(C.NAMES)
    for n in names:
        if n not in C.NAMES:
            sys.exit(f"unknown joint {n}")

    if a.analyse:
        res = json.load(open(a.analyse))
        GLITCHES.clear()
        GLITCHES.update(res.get("_glitches", {}))
        for n, rows in res.get("torque_rows", {}).items():
            res.setdefault("torque", {})[n] = analyse_torque(n, rows)
        return summarise(res)
    if a.dry_run:
        return plan(a, names)
    if not a.port:
        sys.exit("--port is required (or use --dry-run)")
    if FeetechMotorsBus is None:
        sys.exit(f"lerobot import failed: {_IMPORT_ERR}")

    ctx = make_ctx()
    zero = C.TICK_ZERO.copy()
    bus = build_bus(a.port)
    results: dict = {"_meta": dict(phases=a.phases, joints=names,
                                   stall=bool(a.stall), t0=time.time())}

    def flush():
        results["_glitches"] = dict(GLITCHES)
        results["_supply"] = [[float(x) for x in r] for r in _SUPPLY[-2000:]]
        with open(a.out, "w") as f:
            json.dump(results, f, indent=2)

    def run(label, fn, *fa):
        try:
            return fn(*fa)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"    PHASE FAILED ({label}): {e}")
            traceback.print_exc(limit=2)
            return {"_failed": str(e)}

    print("Connected. Moving to the zero pose...")
    goto(bus, zero, 2.5)
    probe = read_all(bus)
    missing = [r for r in REGISTERS if not np.isfinite(probe[r]).any()]
    print(f"  registers readable: {len(REGISTERS)-len(missing)}/{len(REGISTERS)}"
          + (f"  MISSING {missing}" if missing else ""))
    print(f"  temperatures {probe['Present_Temperature']}  "
          f"voltage {probe['Present_Voltage']/10}")
    if not a.yes:
        input("Workspace clear? Press Enter...")

    try:
        for ph in ("comms", "encoder"):
            if ph in a.phases:
                print(f"\n[{ph}]")
                results[ph] = run(ph, {"comms": phase_comms,
                                       "encoder": phase_encoder}[ph],
                                  bus, zero, a, ctx)
                flush()
        if "velocity" in a.phases:
            print("\n[velocity]")
            results["velocity"] = run("velocity", phase_velocity, bus, zero, a, ctx)
            flush()
        if "torque" in a.phases:
            print("\n[torque]")
            results["torque"], results["torque_rows"] = {}, {}
            for n in names:
                print(f"  {n}...")
                rows = run(f"torque/{n}", phase_torque, bus, zero, a, ctx,
                           C.NAMES.index(n))
                if isinstance(rows, list):
                    results["torque_rows"][n] = rows
                    results["torque"][n] = analyse_torque(n, rows)
                flush()
        if "gripper" in a.phases:
            print("\n[gripper]")
            results["gripper"] = run("gripper", phase_gripper, bus, zero, a, ctx)
            flush()
        if "speed" in a.phases:
            print("\n[speed]")
            results["speed"] = {}
            for n in names:
                results["speed"][n] = run(f"speed/{n}", phase_speed, bus, zero,
                                          a, ctx, C.NAMES.index(n))
                flush()
    finally:
        try:
            goto(bus, zero, 1.5)
        finally:
            bus.disconnect()
        flush()

    summarise(results)
    flush()
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
