#!/usr/bin/env python3
"""Verify so101_calib.SIGN by asking ONE unambiguous physical question per joint.

WHAT THIS IS FOR
    `so101_calib.SIGN` decides whether a commanded +0.08 rad turns into a
    physical +0.08 or -0.08 on the real joint. Get one wrong and sim looks
    perfect while the arm mirror-images that joint -- the single easiest way to
    fold the arm into the table on hardware. SIGN touches hardware I/O only, so
    nothing you train is affected; only deployment is.

WHY THE PREVIOUS TWO ATTEMPTS DISAGREED
    verify_on_hardware.py asked you to judge the arm against a written sentence
    ("the gripper swings toward the arm's LEFT"). Left from whose side? It
    logged commanded vs encoder ticks, which agree by construction and prove
    nothing, and took the sign from the y/n.

    The first version of this script asked you to judge the arm against a
    rendered image: "did the ARM move the same way as the SIM?". That is the
    same failure -- it needs you to mentally align a camera you did not choose
    with the side of the table you happen to be standing on, and for a wrist
    ROLL it showed you a grasp point that moves 1.0 cm, which is unreadable.

    Those two sessions disagreed on exactly the four joints where the call was
    not obvious. That is not a contradiction to arbitrate; it means the question
    was never posed in a form that has only one reading.

WHAT THIS SCRIPT DOES INSTEAD
    You are never asked to compare the arm to the sim. You are asked, for each
    joint, ONE two-way question about what the arm physically did, phrased in a
    frame that does not depend on where you are standing:

        arm_base      seen from ABOVE, did the arm swing clockwise or anti-?
        arm_shoulder  did the gripper go DOWN or UP?
        arm_bicep     did the gripper go DOWN or UP?
        arm_elbow     did the gripper's POINTING DIRECTION tilt down or up?
        arm_wrist     standing behind the gripper looking out along the way it
                      points, did the jaws roll clockwise or anti-clockwise?
        arm_gripper   did the jaws OPEN or CLOSE?

    "Above", "down", "the direction the gripper points" and "the jaws" are
    properties of the world and of the arm. None of them change if you walk
    around the table. The script computes the same observable in sim and does
    the comparison itself, and it does not show you its prediction until after
    you have answered.

    Which question gets asked is chosen automatically: all five observables are
    evaluated in sim and the most legible one wins. It also drives hardware
    through `rad_to_ticks` -- the same conversion `deploy.py` uses -- so it
    exercises SIGN, TICK_ZERO and the clamp together, which is what
    verify_on_hardware.py could not do by writing tick deltas directly.

THE RE-RUN IS SELF-CORRECTING
    If a joint mismatches, flip its SIGN and run again. Flipping reverses the
    tick delta the arm receives, so a joint that was genuinely mirrored now
    matches, and a joint you merely misread now mismatches. Iterate until clean.
    Do not deploy on a run with any MISMATCH or COULD-NOT-TELL left in it.

SAFETY
    One joint at a time, ~30 deg, clamped to a fraction of the headroom left to
    that joint's calibrated limit, so it cannot reach a hard stop or the table.
    Nothing writes EEPROM. The arm returns to zero at the end, including on
    Ctrl-C.

    python signcheck.py --dry-run                    # sim only, no port opened
    python signcheck.py --port /dev/ttyACM0
    python signcheck.py --port /dev/ttyACM0 --joint arm_wrist
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import so101_calib as C

DELTA_DEG = 30.0          # visible by eye, well inside every joint's travel
HEADROOM_FRACTION = 0.45  # never use more than this much of the room left
CYCLES = 3                # oscillations per joint before the final hold
DWELL_S = 0.9
FRAME_DIR = "signcheck_frames"

# The scene has exactly ONE camera, `wrist`, and it is bolted to the arm -- the
# worst possible viewpoint for judging how the arm moved, since it moves with
# it. MuJoCo's default free camera left a 30 deg shoulder swing changing under
# 1% of pixels. So the view is built explicitly here. These numbers only affect
# the PNG, which is now a secondary aid -- the verdict comes from the numeric
# observables, not from the picture. They touch nothing the policy or the
# calibration sees, and in particular they do not go near the wrist camera pose,
# which is off limits.
CAM_LOOKAT = (0.0, -0.12, 0.12)
CAM_DISTANCE = 0.75
CAM_AZIMUTH = 135.0
CAM_ELEVATION = -15.0


# ---------------------------------------------------------------------------
# Observables. Each is a signed scalar measured between the zero pose and the
# +delta pose, together with the two phrasings of its sign, and a `floor` that
# says how much of it a human can reliably see. Score = |value| / floor, and the
# highest score is the question actually asked -- so a wrist ROLL is never
# judged by its 1.0 cm of grasp-point translation.
#
# Every phrasing below is anchored to gravity, to the world's vertical axis, or
# to the gripper's own geometry. None of them contain "left", "right", "toward
# me" or any other word whose meaning depends on where the observer stands.
# ---------------------------------------------------------------------------

OBSERVABLES = [
    # key       floor  unit      watch                              pos / neg
    ("height",   3.0, "cm",
     "the gripper's height above the table",
     "STAND ANYWHERE -- this one is about gravity, not about sides.",
     "the gripper moved UP", "the gripper moved DOWN"),
    ("yaw",      8.0, "deg",
     "the whole arm swinging about the vertical axis through the base",
     "LOOK DOWN AT THE ARM FROM ABOVE (stand up, look straight down).",
     "the arm swung ANTI-CLOCKWISE", "the arm swung CLOCKWISE"),
    ("tilt",     8.0, "deg",
     "the direction the gripper POINTS (not where it is -- which way it aims)",
     "STAND ANYWHERE -- 'toward the table' vs 'toward the ceiling'.",
     "the gripper tilted UP toward the ceiling",
     "the gripper tilted DOWN toward the table"),
    ("roll",     8.0, "deg",
     "the jaws rolling about the gripper's own pointing axis",
     "GET BEHIND THE GRIPPER AND LOOK OUT ALONG THE WAY IT POINTS.",
     "the jaws rolled CLOCKWISE", "the jaws rolled ANTI-CLOCKWISE"),
    ("jaw",      3.0, "mm",
     "the gap between the two jaw pads",
     "STAND ANYWHERE.",
     "the jaws OPENED", "the jaws CLOSED"),
]
OBS_BY_KEY = {o[0]: o for o in OBSERVABLES}


def _geom(mujoco, model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


def _frame(mujoco, model, data):
    """Grasp point, gripper pointing axis, jaw-opening axis, jaw gap.

    `approach` runs from the third fixed pad out to the first, i.e. along the
    finger toward the fingertips: pad_1 sits at y=-0.1014 and pad_3 at -0.0768
    in Fixed_Jaw, so pad_1 is the further-out one. `open_axis` runs across from
    the fixed pad to the moving pad, which is by definition the direction the
    jaws separate in. Both are properties of the gripper itself, so a human can
    point at them without being told a coordinate convention.
    """
    f1, f3 = _geom(mujoco, model, "fixed_jaw_pad_1"), _geom(mujoco, model, "fixed_jaw_pad_3")
    m3 = _geom(mujoco, model, "moving_jaw_pad_3")
    if min(f1, f3, m3) < 0:
        sys.exit("jaw pad geoms not found in the model; cannot build observables")
    pf1, pf3, pm3 = (data.geom_xpos[g].copy() for g in (f1, f3, m3))
    grasp = 0.5 * (pf3 + pm3)
    approach = pf1 - pf3
    approach /= np.linalg.norm(approach)
    open_vec = pm3 - pf3
    gap = float(np.linalg.norm(open_vec))
    return grasp, approach, open_vec / max(gap, 1e-12), gap


def measure(mujoco, model, data, qadr, q0, q1, base_xy=(0.0, 0.0)):
    """All five observables between pose q0 and pose q1, as a {key: value} dict."""
    states = []
    for q in (q0, q1):
        mujoco.mj_resetData(model, data)
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        states.append(_frame(mujoco, model, data))
    (p0, a0, o0, g0), (p1, a1, o1, g1) = states

    out = {"height": (p1[2] - p0[2]) * 100.0,
           "jaw": (g1 - g0) * 1000.0}

    # Yaw about the vertical line through the BASE JOINT'S OWN ANCHOR, not
    # through the world origin -- the two differ by the base offset in the
    # scene, and using the origin reported 26.4 deg for a 30 deg base rotation.
    # Meaningless if the gripper sits nearly on that axis, so it is gated on the
    # horizontal radius.
    b = np.asarray(base_xy, float)
    d0, d1 = p0[:2] - b, p1[:2] - b
    if np.linalg.norm(d0) > 0.05:
        d = np.degrees(np.arctan2(d1[1], d1[0]) - np.arctan2(d0[1], d0[0]))
        out["yaw"] = (d + 180.0) % 360.0 - 180.0
    else:
        out["yaw"] = 0.0

    # Elevation of the pointing axis. Positive = aiming further toward the
    # ceiling than it was.
    out["tilt"] = float(np.degrees(np.arcsin(np.clip(a1[2], -1, 1))
                                   - np.arcsin(np.clip(a0[2], -1, 1))))

    # Roll of the jaw-opening axis about the pointing axis, right-hand rule
    # about a0. Only defined while the pointing axis itself holds still: if the
    # joint swings it (a wrist PITCH does, by 30 deg) then "roll about it" is
    # not a thing a human can see, so it is zeroed rather than reported wrong.
    axis_swing = np.degrees(np.arccos(np.clip(float(a0 @ a1), -1, 1)))
    if axis_swing < 20.0:
        perp = lambda v: v - (v @ a0) * a0
        u, w = perp(o0), perp(o1)
        nu, nw = np.linalg.norm(u), np.linalg.norm(w)
        if nu > 1e-6 and nw > 1e-6:
            u, w = u / nu, w / nw
            out["roll"] = float(np.degrees(np.arctan2(float(np.cross(u, w) @ a0),
                                                      float(u @ w))))
        else:
            out["roll"] = 0.0
    else:
        out["roll"] = 0.0
    return out


def rank(vals):
    """Observables sorted by legibility, most legible first."""
    scored = [(abs(vals[k]) / OBS_BY_KEY[k][1], k) for k in vals]
    return [k for s, k in sorted(scored, reverse=True)]


def phrase(key, value):
    """The sim's own answer for this observable, as the sentence the user picks."""
    o = OBS_BY_KEY[key]
    return o[5] if value > 0 else o[6]


# ---------------------------------------------------------------------------


def _sim():
    import mujoco
    from lift_env import _SCENE
    model = mujoco.MjModel.from_xml_path(_SCENE)
    data = mujoco.MjData(model)
    jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
    qadr = np.array([model.jnt_qposadr[j] for j in jid])
    # World xy of the base joint's rotation axis; the `yaw` observable is
    # measured about the vertical through this, not through the world origin.
    mujoco.mj_forward(model, data)
    base_xy = tuple(float(v) for v in data.xanchor[jid[0]][:2])
    return mujoco, model, data, qadr, base_xy


def safe_delta(j: int) -> float:
    """Delta in RADIANS for joint j, clamped to the headroom at the zero pose."""
    want = np.radians(DELTA_DEG)
    zero_t = C.TICK_ZERO[j]
    room_t = min(C.TICK_HI[j] - zero_t, zero_t - C.TICK_LO[j])
    return float(min(want, room_t * C.TICK2RAD * HEADROOM_FRACTION))


def render_strip(mujoco, model, data, qadr, j, q0, q1, outdir, n=3):
    """Write an n-frame strip, left to right in time. Secondary aid only."""
    try:
        import imageio.v2 as imageio
    except ImportError:
        return None
    os.makedirs(outdir, exist_ok=True)
    r = mujoco.Renderer(model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CAM_LOOKAT
    cam.distance = CAM_DISTANCE
    cam.azimuth = CAM_AZIMUTH
    cam.elevation = CAM_ELEVATION
    frames = []
    for f in np.linspace(0.0, 1.0, n):
        mujoco.mj_resetData(model, data)
        data.qpos[qadr] = q0 + f * (q1 - q0)
        mujoco.mj_forward(model, data)
        r.update_scene(data, camera=cam)
        frames.append(r.render())
    r.close()
    path = os.path.join(outdir, f"{C.NAMES[j]}.png")
    imageio.imwrite(path, np.concatenate(frames, axis=1))
    return path


def build_bus(port):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def goto_rad(bus, q_rad, settle):
    """Command a pose given in MJCF RADIANS.

    Deliberately routed through rad_to_ticks -- SIGN, TICK_ZERO and the clamp
    all live in there, and that is the path being verified. Writing tick deltas
    directly (as verify_on_hardware.py does) would bypass the very thing this
    script exists to check.
    """
    ticks = np.clip(C.rad_to_ticks(np.asarray(q_rad, float)), C.TICK_LO, C.TICK_HI)
    bus.sync_write("Goal_Position",
                   {n: int(round(t)) for n, t in zip(C.NAMES, ticks)},
                   normalize=False)
    time.sleep(settle)
    return ticks


def ask(key, value_mag):
    """Pose the two-way question. Returns +1 / -1 / None(unsure) / 's'(skip)."""
    o = OBS_BY_KEY[key]
    _, floor, unit, watch, where, pos, neg = o
    print(f"\n  WATCH  : {watch}")
    print(f"  STAND  : {where}")
    print(f"  SIZE   : about {value_mag:.1f} {unit} of it -- if you see much "
          f"less than that, answer '?'")
    print(f"\n  >>> What did the ARM do?")
    print(f"        [1] {pos}")
    print(f"        [2] {neg}")
    print(f"        [?] could not tell        [s] skip this joint")
    while True:
        r = input("      answer: ").strip().lower()[:1]
        if r == "1":
            return +1
        if r == "2":
            return -1
        if r == "?":
            return None
        if r == "s":
            return "s"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default=None)
    p.add_argument("--joint", default=None)
    p.add_argument("--out", default="signcheck.json")
    p.add_argument("--frames", default=FRAME_DIR)
    p.add_argument("--cycles", type=int, default=CYCLES)
    p.add_argument("--dry-run", action="store_true",
                   help="sim and images only; never opens the port")
    a = p.parse_args()

    names = [a.joint] if a.joint else list(C.NAMES)
    for n in names:
        if n not in C.NAMES:
            sys.exit(f"unknown joint {n}; expected one of {list(C.NAMES)}")

    mujoco, model, data, qadr, base_xy = _sim()
    q_zero = C.ticks_to_rad(C.TICK_ZERO)

    rt = C.rad_to_ticks(C.ticks_to_rad(C.TICK_ZERO))
    if not np.allclose(rt, C.TICK_ZERO, atol=1e-6):
        sys.exit(f"rad_to_ticks(ticks_to_rad(x)) != x: {rt} vs {C.TICK_ZERO}")
    print("tick<->rad round-trip OK")
    print(f"SIGN under test: {dict(zip(C.NAMES, C.SIGN.astype(int)))}")
    print("""
================================================================
HOW THIS WORKS -- read once, then it is one question per joint.

  You will NOT be asked to compare the arm against the sim. You
  are asked what the ARM did, in words that mean the same thing
  from every side of the table. Answer only what you actually
  saw. If you could not see it, answer '?' -- a guess here is
  worse than no answer, because a wrong SIGN is invisible until
  the arm drives itself into the table.

  Each joint oscillates a few times so the direction is easy to
  read, then HOLDS at the end position while you answer.
================================================================""")

    bus = None
    if not a.dry_run:
        if not a.port:
            sys.exit("--port is required (or use --dry-run)")
        bus = build_bus(a.port)
        print("\nConnected. Moving to the zero pose...")
        goto_rad(bus, q_zero, 2.5)
        input("Workspace clear? One joint at a time, ~30 deg. Press Enter...")

    results = {}
    try:
        for n in names:
            j = C.NAMES.index(n)
            d = safe_delta(j)
            q1 = q_zero.copy()
            q1[j] = q_zero[j] + d

            vals = measure(mujoco, model, data, qadr, q_zero, q1, base_xy)
            order = rank(vals)
            key = order[0]
            sim_sign = 1 if vals[key] > 0 else -1
            path = render_strip(mujoco, model, data, qadr, j, q_zero, q1, a.frames)

            print("\n" + "=" * 64)
            print(f"=== {n}   (MJCF {C.MJCF[j]}, motor {C.MOTOR_IDS[j]}, "
                  f"SIGN {int(C.SIGN[j]):+d})")
            print(f"    commanding +{np.degrees(d):.1f} deg  ->  ticks "
                  f"{C.TICK_ZERO[j]:.0f} -> {C.rad_to_ticks(q1)[j]:.0f}")
            if path:
                print(f"    sim strip: {path}  (left to right = the motion)")
            if abs(vals[key]) / OBS_BY_KEY[key][1] < 1.5:
                print(f"    NOTE: even the clearest effect here is small. Take "
                      f"your time, and use '?' rather than guessing.")

            if a.dry_run:
                print(f"    question would be: {OBS_BY_KEY[key][3]}")
                print(f"    sim says: {phrase(key, vals[key])} "
                      f"({vals[key]:+.1f} {OBS_BY_KEY[key][2]})")
                print("    also, but less legible: " + ", ".join(
                    f"{k}={vals[k]:+.1f}{OBS_BY_KEY[k][2]}" for k in order[1:]))
                continue

            print(f"    oscillating x{a.cycles}, then holding -- watch the arm")
            for _ in range(a.cycles):
                goto_rad(bus, q1, DWELL_S)
                goto_rad(bus, q_zero, DWELL_S)
            goto_rad(bus, q1, DWELL_S)          # hold at +delta while answering

            ans = ask(key, abs(vals[key]))
            goto_rad(bus, q_zero, DWELL_S)

            if ans == "s":
                conf = None
                print("      -> skipped")
            elif ans is None:
                conf = None
                print(f"      -> COULD NOT TELL. {n} stays unverified; its SIGN "
                      f"is not trustworthy for deployment.")
            else:
                conf = (ans == sim_sign)
                print(f"      sim says: {phrase(key, vals[key])}")
                print(f"      -> {'MATCH' if conf else 'MISMATCH'}")
            results[n] = dict(observable=key, sim_value=float(vals[key]),
                              sim_answer=phrase(key, vals[key]),
                              user_answer=(None if ans in ("s", None)
                                           else phrase(key, ans)),
                              all_observables={k: float(v) for k, v in vals.items()},
                              sign=int(C.SIGN[j]), confirmed=conf)
    finally:
        if bus is not None:
            goto_rad(bus, q_zero, 1.5)
            bus.disconnect()

    print("\n" + "=" * 64)
    bad = [n for n, r in results.items() if r["confirmed"] is False]
    unk = [n for n, r in results.items() if r["confirmed"] is None]
    if a.dry_run:
        # Deliberately NOT written to --out: a dry run has no answers in it, and
        # dropping a file of nulls on top of a real hardware run destroys the
        # only record of that run.
        print("dry run: sim observables computed, hardware not touched.")
        print("nothing written -- re-run with --port to record a verdict.")
        return
    if bad:
        print("MISMATCH on: " + ", ".join(bad))
        print("\nEdit the last column of so101_calib.JOINTS:")
        for n in bad:
            j = C.NAMES.index(n)
            print(f"    {n:14s} {int(C.SIGN[j]):+d}  ->  {-int(C.SIGN[j]):+d}")
        print("""
Then RUN THIS SCRIPT AGAIN. That re-run is the actual check, and it
is self-correcting: flipping SIGN reverses the ticks the arm gets,
so a joint that was genuinely mirrored will now match, and a joint
you merely misread will now mismatch. Iterate until it is clean.

Do NOT deploy until a single run comes back with every joint MATCH.""")
    elif not unk:
        print("ALL CHECKED JOINTS MATCH. SIGN is verified end to end "
              "(rad_to_ticks -> servo -> arm).")
    else:
        print("no mismatches, but the run is incomplete -- see below.")
    if unk:
        print("\nNOT VERIFIED (skipped or unreadable): " + ", ".join(unk))
        print("These are not passes. Re-run them, e.g.:")
        for n in unk:
            print(f"    python signcheck.py --port {a.port or '/dev/ttyACM0'} "
                  f"--joint {n}")

    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
