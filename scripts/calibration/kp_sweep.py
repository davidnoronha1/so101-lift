"""Sensitivity of RMSE to kp_scale, holding the other fitted params fixed.

Answers whether a joint's kp is actually identified by the data or whether the
grid search is tie-breaking along a flat optimum.
"""
import sys, json
import numpy as np
import mujoco

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift import so101_calib as C
from scripts.calibration.sysid import _simulate, PENETRATION_M, MAX_PENETRATING_CONTACTS
from so101_lift.sim.model import SCENE_PATH

LOG = sys.argv[1]
FIT = json.load(open(sys.argv[2]))
JOINTS = sys.argv[3:] or list(FIT)
KP_G = (0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0, 4.0)

log = np.load(LOG)
hz = float(log["control_hz"])
model = mujoco.MjModel.from_xml_path(SCENE_PATH)
data = mujoco.MjData(model)
jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
aid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in C.MJCF]
qadr = np.array([model.jnt_qposadr[j] for j in jid])
dadr = np.array([model.jnt_dofadr[j] for j in jid])
n_substeps = int(round(1.0 / (hz * model.opt.timestep)))
kp0 = model.actuator_gainprm[aid, 0].copy()
kv0 = model.actuator_biasprm[aid, 2].copy()
fr0 = model.dof_frictionloss[dadr].copy()
zero = (C.TICK_LO + C.TICK_HI) / 2.0

for n in JOINTS:
    i = C.NAMES.index(n)
    f = FIT[n]
    rows = log[n]
    base_ticks = rows[:, 4:10]

    def t2r(ticks):
        full = np.tile(zero, (len(ticks), 1))
        full[:, i] = ticks
        return C.ticks_to_rad(full)[:, i]

    cmd_rad, meas_rad = t2r(rows[:, 1]), t2r(rows[:, 2])
    t = rows[:, 0]
    starts = [0] + [k for k in range(1, len(t)) if t[k] < t[k - 1]]
    segs = [(a, b) for a, b in zip(starts, starts[1:] + [len(t)]) if b - a > 2]
    kept = []
    for a0, b0 in segs:
        mujoco.mj_resetData(model, data)
        data.qpos[qadr] = C.ticks_to_rad(base_ticks[a0])
        mujoco.mj_forward(model, data)
        pen = sum(1 for c in range(data.ncon)
                  if data.contact[c].dist < -PENETRATION_M)
        if pen <= MAX_PENETRATING_CONTACTS:
            kept.append((a0, b0))

    print(f"\n=== {n}  ({len(kept)}/{len(segs)} segments)  "
          f"kv x{f['kv_scale']} friction x{f['friction_scale']} "
          f"delay {f['delay_steps']}  fitted kp x{f['kp_scale']} ===")
    model.actuator_biasprm[aid[i], 2] = kv0[i] * f["kv_scale"]
    model.dof_frictionloss[dadr[i]] = fr0[i] * f["friction_scale"]
    curve = []
    for kp_s in KP_G:
        model.actuator_gainprm[aid[i], 0] = kp0[i] * kp_s
        model.actuator_biasprm[aid[i], 1] = -kp0[i] * kp_s
        res = [_simulate(model, data, aid, qadr, i, cmd_rad[a0:b0],
                         f["delay_steps"], n_substeps,
                         C.ticks_to_rad(base_ticks[a0])) - meas_rad[a0:b0]
               for a0, b0 in kept]
        curve.append((kp_s, float(np.sqrt(np.mean(np.concatenate(res) ** 2)))))
    model.actuator_gainprm[aid[i], 0] = kp0[i]
    model.actuator_biasprm[aid[i], 1] = -kp0[i]
    model.actuator_biasprm[aid[i], 2] = kv0[i]
    model.dof_frictionloss[dadr[i]] = fr0[i]

    best = min(c[1] for c in curve)
    for kp_s, e in curve:
        d = np.degrees(e)
        bar = "#" * int(round((np.degrees(e) - np.degrees(best)) * 20))
        mark = "  <-- fit" if kp_s == f["kp_scale"] else ""
        print(f"  kp x{kp_s:<5.2f} RMSE {d:6.3f} deg  "
              f"(+{d - np.degrees(best):5.3f}) {bar}{mark}")
    within = [k for k, e in curve if np.degrees(e) - np.degrees(best) < 0.05]
    print(f"  within 0.05 deg of optimum: kp x{min(within)} .. x{max(within)}")
