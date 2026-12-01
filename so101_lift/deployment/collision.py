"""MuJoCo collision checks for proposed servo targets."""
from __future__ import annotations

import numpy as np

from so101_lift import so101_calib as C

_COL = None
# Set by would_collide on the contact that blocked: (kind, geomA, geomB, dist).
# kind is "self" (arm link vs link -- the OOD jam), "plunge" (link driven >FLOOR_PEN
# into the table) or "table". Surfaced in the guard-trim log so a hardware jam
# reveals WHICH geoms trip and by how much, distinguishing a real contact from a
# sim/real-kinematics false positive. See deploy-20260824 jam analysis.
last_collision = None


def would_collide(q, margin: float = 0.003, include_table: bool = True,
                  floor_pen: float | None = None) -> bool:
    """True if joint pose `q` self-collides (arm link vs arm link) or, when
    include_table, drives a link into the table.

    Uses the MJCF's own collision geoms via mj_forward, so it catches the exact
    failure deploy-20260821 hit: the gripper (Moving_Jaw) folding into the
    Upper_Arm -- a COUPLED pose no per-joint limit can express. The base resting
    on the table and the cube on the table are ignored. ~0.01 ms/call, so it is
    free to run every control tick.

    include_table=False is the LIVE-GUARD predicate (see guarded_step): the
    grasp policy was trained to reach a cube sitting ON the table, so its
    Fixed_Jaw legitimately grazes the table on nearly every step -- keeping the
    table branch trims 95% of commanded steps and the arm never reaches the
    cube (verified in sim; matches the hardware 153/160 trim). The real OOD
    hazard is the SELF-collision jam, which include_table=False still catches.
    This mirrors lift_env._in_collision(include_table=False) so sim and hardware
    agree on what a jam is. See [[cc5-collision-penalty-table-trap]].
    include_table=True (default) is kept for check_deploy_limits.py diagnostics.
    """
    import mujoco

    from so101_lift.sim.model import SCENE_PATH
    global _COL
    if _COL is None:
        m = mujoco.MjModel.from_xml_path(SCENE_PATH)
        d = mujoco.MjData(m)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
        qadr = np.array([m.jnt_qposadr[j] for j in jid])
        gbody = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                                             m.geom_bodyid[g]) or "").lower()
        gname = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
        floor = {g for g in range(m.ngeom) if "table" in gname(g)}
        # Lower the table plane by the base riser so the guard evaluates plunge
        # against the REAL table (~15mm below the base origin), not the flush z=0
        # the scene models. With this the jaw may descend to the real cube; before
        # it, the guard froze the descent ~15mm high (deploy-20260825). See
        # BASE_RISER_M / build_obs.
        for g in floor:
            m.geom_pos[g, 2] -= BASE_RISER_M
        # CRITICAL: the table is a plane welded to the world body, so MuJoCo bakes
        # its collision position (geom_xpos) at COMPILE time -- mj_forward never
        # recomputes it from the geom_pos edit above. Without mj_setConst the guard
        # table stayed at flush z=0, NOT the real -BASE_RISER_M, so the plunge check
        # ran against the wrong plane (same latent bug as lift_env base_riser). See
        # lift_env base_riser + mj_setConst.
        mujoco.mj_setConst(m, d)
        cube = {g for g in range(m.ngeom) if "cube" in gbody(g)}
        base = {g for g in range(m.ngeom) if gbody(g) in ("base", "rotation_pitch", "world")}
        # Collision geoms in the MJCF are unnamed; label by BODY (Upper_Arm,
        # Moving_Jaw, ...) which is what identifies the jam.
        glabel = lambda g: gbody(g) or gname(g) or f"geom{g}"
        _COL = (m, d, qadr, floor, cube, base, glabel)
    m, d, qadr, floor, cube, base, gname = _COL
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    global last_collision
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist >= margin:
            continue
        g1, g2 = c.geom1, c.geom2
        if g1 in cube or g2 in cube:
            continue
        if g1 in floor or g2 in floor:
            other = g2 if g1 in floor else g1
            if other in base:            # base legitimately rests on the table
                continue
            if include_table:
                last_collision = ("table", gname(g1), gname(g2), float(c.dist))
                return True              # diagnostics: any table contact
            # Live guard: a graze is how the gripper grasps a cube ON the table,
            # so allow contact; block only a PLUNGE -- a commanded pose driving a
            # link more than `floor_pen` into the table (c.dist < -floor_pen).
            # This stops the deploy-20260821-171713 dive (bad z-estimate -> gripper
            # 2cm below the surface -> servo torque overload) without re-trimming
            # every legitimate grasp.
            if floor_pen is not None and c.dist < -floor_pen:
                last_collision = ("plunge", gname(g1), gname(g2), float(c.dist))
                return True
            continue
        if m.geom_bodyid[g1] != m.geom_bodyid[g2]:
            last_collision = ("self", gname(g1), gname(g2), float(c.dist))
            return True                  # arm self-collision
    return False


# How deep (metres) a commanded pose may drive a link into the table before the
# live guard trims it. Grazing (~0) is how the gripper grasps a cube ON the
# table and is allowed; beyond this is a plunge (bad z-estimate) that stalls the
# servos, so it is blocked. See would_collide / guarded_step.
#
# Raised 0.006 -> 0.010 on 2026-08-24. deploy-20260824-151438 jammed 149/160: the
# fixed_jaw legitimately reaches 6.2-7.7mm below the table surface to grasp a cube
# sitting ON the table (the guard excludes the cube from its FK, so it cannot see
# the cube that physically stops the jaw), just over the old 6mm cutoff -- so every
# grasp descent was frozen (plunge: world<->fixed_jaw dist=-0.0077). The real
# arm_wrist -6.2deg home residual tips it further over. 10mm clears the grasp with
# margin while still blocking a real dive: the deploy-20260821-171713 bad-z plunge
# was ~20mm. NOTE: this is looser than lift_env.TaskConfig.floor_pen_m (0.006) the
# policy trained under -- safe (a more permissive guard never blocks what training
# allowed); bump floor_pen_m to match only on the next retrain.
#
# Briefly raised to 0.014 (deploy-20260824-185507) -- REVERTED. The plunge just grew
# to fill it (flat 15.9mm), proving the jaw is driven CONTINUOUSLY downward, not
# stopping at a grasp depth: the gripper descends ~2.4cm BESIDE the cube (lateral
# mis-alignment), never contacts it, so nothing arrests the descent and it drives
# into the table. Here the guard freezing is PROTECTING the arm; raising the line
# just lets it plunge deeper. The real fix is the alignment (localization/kinematics
# audit), not a looser guard.
# Measured base-plate height: the real arm base sits ~15mm above the table, while
# scene_lift.xml models it flush at z=0 ("Table top is the z=0 plane, coincident
# with the arm base mounting face"). fk_audit.py confirmed it: forward reach matches
# the model within +-1cm across a 0.20-0.30m sweep, but the grasp point reads a
# consistent ~15mm too HIGH -- a pure vertical translation, i.e. the table is 15mm
# BELOW the base origin, not a joint or link error. This one number caused the whole
# deploy-20260825 failure: the cube-z snap placed the cube 15mm high, the policy
# hovered above it, and the guard froze the descent on a phantom plunge. build_obs
# shifts the policy's ee up by this; would_collide lowers the guard table by this.
BASE_RISER_M = 0.015

# Now that the 15mm riser is modeled geometrically (guard table lowered, policy ee
# raised), FLOOR_PEN returns toward the value the policy trained under
# (TaskConfig.floor_pen_m = 0.006). The earlier 0.006->0.010 bump (and the reverted
# 0.014) were ad-hoc compensation for this un-modeled riser; with the table at its
# true height a small graze margin is all that is needed. 0.008 keeps ~2mm of slack
# for hardware FK noise / the wrist home residual over the bare training value.
FLOOR_PEN = 0.008


def guarded_step(target, delta, limits):
    """Advance `target` by `delta` (already clipped to +-max_delta), but never
    INTO a self-collision or a table PLUNGE: if the full step would, back it off
    to the last clear fraction. Returns (new_target, blocked_fraction); a
    blocked_fraction < 1.0 means the guard trimmed the motion (0.0 = fully held).

    The guard allows the gripper to graze the table (that is how it grasps a cube
    sitting ON the table -- guarding all table contact trims ~95% of steps and the
    arm never grasps) but blocks two hazards: the gripper->Upper_Arm SELF-jam
    (deploy-20260821) and a table PLUNGE deeper than FLOOR_PEN (a bad cube
    z-estimate driving the gripper through the surface into a servo overload,
    deploy-20260821-171713). See would_collide.
    """
    guard = lambda q: would_collide(q, include_table=False, floor_pen=FLOOR_PEN)
    cand = np.clip(target + delta, limits[:, 0], limits[:, 1])
    if not guard(cand):
        return cand, 1.0
    # Back off the ARM joints (0..4) only; the GRIPPER joint (5) always advances
    # in full -- jaw closure cannot drive a link into the table, and freezing it
    # whenever the arm is held at the surface is what stops the grasp.
    arm = delta.copy()
    for f in (0.66, 0.33):
        arm[:5] = delta[:5] * f
        trial = np.clip(target + arm, limits[:, 0], limits[:, 1])
        if not guard(trial):
            return trial, f
    arm[:5] = 0.0
    return np.clip(target + arm, limits[:, 0], limits[:, 1]), 0.0
