"""
SO101LiftEnv -- grasp-and-lift a cube with custom_arm_follower_v1.

Design decisions that exist specifically for sim2real, not for sim score:

  * Action = per-joint delta in RADIANS, clipped to a small per-step budget.
    Maps 1:1 onto an STS3215 position command. Cartesian actions explore the
    workspace better but require an IK layer whose failure modes differ between
    sim and hardware; joint deltas keep the interface trivially auditable.
  * Joint limits are the INTERSECTION of hardware tick limits and the MJCF
    model, so the policy can never learn a pose the real arm cannot reach.
  * A fixed action-delay buffer models serial bus + servo latency. Set this
    from a measured step response, not a guess.
  * Control rate is explicit and must equal your deploy rate.
"""
from __future__ import annotations

import cv2
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from so101_lift import so101_calib as C
from so101_lift.observation import policy_observation
from so101_lift.sim import rewards as R

from .config import TaskConfig
from .model import SCENE_PATH


class SO101LiftEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, cfg: TaskConfig | None = None, render_mode=None,
                 camera: str = "wrist"):
        self.cfg = cfg or TaskConfig()
        self.render_mode = render_mode
        self.camera = camera

        self.model = mujoco.MjModel.from_xml_path(SCENE_PATH)
        self.data = mujoco.MjData(self.model)

        # ---- clamp sim to reachable-on-hardware limits -------------------
        # Full mechanical range by default; the conservative deploy envelope when
        # use_deploy_limits is set (train a policy inside what deploy commands).
        self.jlim = (C.deploy_joint_limits() if self.cfg.use_deploy_limits
                     else C.safe_joint_limits())
        self.jid = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                    for n in C.MJCF]
        self.aid = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                    for n in C.MJCF]
        self._load_mask = np.asarray(self.cfg.load_channels, float)
        for k, (j, a) in enumerate(zip(self.jid, self.aid)):
            self.model.jnt_range[j] = self.jlim[k]
            self.model.actuator_ctrlrange[a] = self.jlim[k]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in self.jid])
        self.dadr = np.array([self.model.jnt_dofadr[j] for j in self.jid])

        # ---- ids we need every step --------------------------------------
        g = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.cube_gid = g("cube")
        self.table_gid = g("table")
        # Lower the table plane to model the real base riser (base sits base_riser_m
        # ABOVE the table). Everything table-referenced -- the runtime/floor_clamp
        # guard, _grasp_state's on_table contact, floor_pen_m -- then evaluates
        # against the true table with no per-site offset. reset() spawns the cube on
        # this lowered plane. See TaskConfig.base_riser_m.
        if self.cfg.base_riser_m:
            self.model.geom_pos[self.table_gid, 2] -= self.cfg.base_riser_m
            # CRITICAL: the table is a plane welded to the world body, so MuJoCo
            # bakes its collision position (geom_xpos) at COMPILE time -- mj_forward
            # never recomputes it from a runtime geom_pos edit. Without this,
            # geom_pos read -0.015 but the physics plane stayed at z=0, so BI/BJ
            # "riser" runs trained against a FLUSH table with the cube spawned 15mm
            # low then settling back to flush -- a 15mm obs/physics aim corruption
            # that produced the bogus "low-cube 0.5 ceiling". mj_setConst rebakes it.
            mujoco.mj_setConst(self.model, self.data)
        self.fixed_pads = [g(f"fixed_jaw_pad_{i}") for i in range(1, 5)]
        self.moving_pads = [g(f"moving_jaw_pad_{i}") for i in range(1, 5)]
        # Geoms whose body is the static mount -- their contact with the table is
        # structural, not a jam. Used by _in_collision (mirrors deploy.would_collide).
        bname = lambda gi: (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                            self.model.geom_bodyid[gi]) or "").lower()
        self._base_geoms = {gi for gi in range(self.model.ngeom)
                            if bname(gi) in ("base", "rotation_pitch", "world")}
        # Scratch data for the commanded-target guard (floor_clamp): FK a
        # CANDIDATE pose without disturbing the live sim. Mirrors
        # deploy.would_collide(include_table=False, floor_pen).
        self._clamp_data = (mujoco.MjData(self.model)
                            if (self.cfg.floor_clamp
                                or self.cfg.dr.joint_offset_rad > 0.0) else None)
        # Latched per-episode joint calibration offset (see DRConfig.joint_offset_rad).
        self._joint_offset = np.zeros(6)
        self.cube_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_qadr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]

        # nominal params, snapshotted so DR resamples from clean values
        self._nom = dict(
            body_mass=self.model.body_mass.copy(),
            gainprm=self.model.actuator_gainprm.copy(),
            biasprm=self.model.actuator_biasprm.copy(),
            damping=self.model.dof_damping.copy(),
            frictionloss=self.model.dof_frictionloss.copy(),
            geom_friction=self.model.geom_friction.copy(),
        )
        self.arm_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b)
                         for b in ("Rotation_Pitch", "Upper_Arm", "Lower_Arm",
                                   "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw")]

        self.n_substeps = int(round(1.0 / (self.cfg.control_hz * self.model.opt.timestep)))
        self.max_steps = int(self.cfg.episode_seconds * self.cfg.control_hz)

        self.action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)
        # q(6) qd(6) load(6) ee(3) cube(3) cube-ee(3) grasp_frac sin/cos(yaw)
        self.observation_space = spaces.Box(-np.inf, np.inf, (30,), np.float32)

        self._renderer = None
        self._home = np.array([self.cfg.home_base_rot, -1.57, 1.57, 1.57, -1.57, 1.4])
        self._home = np.clip(self._home, self.jlim[:, 0], self.jlim[:, 1])

        # ArUco pipeline, built lazily -- "privileged" runs never render.
        self._detector = None
        self._obs_renderer = None
        self._cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA,
                                         self.camera)
        self._K = None

    # ------------------------------------------------------------------ aruco
    def _detect_cube(self):
        """Cube pose from a rendered wrist frame via the real OpenCV pipeline.

        Deliberately the same `aruco_pose.estimate_cube_pose` that deploy.py
        calls, given the same intrinsics and the same camera-to-base transform.
        Returns None when nothing is seen.
        """
        from so101_lift import aruco_pose as AP
        if self._detector is None:
            self._detector = AP.make_detector(refine=True)
            self._obs_renderer = mujoco.Renderer(
                self.model, self.cfg.render_height, self.cfg.render_width)
            self._K = AP.intrinsics_from_fovy(
                self.model.cam_fovy[self._cam_id],
                self.cfg.render_width, self.cfg.render_height)
        self._obs_renderer.update_scene(self.data, camera=self.camera)
        gray = cv2.cvtColor(self._obs_renderer.render(), cv2.COLOR_RGB2GRAY)
        gray = self._augment_gray(gray)
        T = AP.mujoco_camera_to_cv(self.data.cam_xpos[self._cam_id],
                                   self.data.cam_xmat[self._cam_id])
        return AP.estimate_cube_pose(gray, self._K, np.zeros(5), T,
                                     detector=self._detector)

    def _augment_gray(self, gray: np.ndarray) -> np.ndarray:
        """Photometric domain randomization on the rendered wrist frame.

        Order is the physical one -- optics, then sensor response, then readout
        -- because it is not commutative: blurring after adding readout noise
        would smooth the noise into something no sensor produces, and applying
        gamma after the noise would make the noise level depend on exposure.

        Parameters come from `self._img_aug`, drawn once per episode in
        `_randomize`, so every call within an episode is the same camera. That
        matters even though detection currently runs once at reset: a policy
        must not be able to infer anything from frame-to-frame changes in the
        augmentation, because on hardware the camera does not change mid-run.

        Deliberately NOT included: geometric warps and per-pixel dropout. The
        detector's whole job is geometry, and the extrinsics it consumes come
        from `mujoco_camera_to_cv` -- warping the image would desynchronise the
        two and teach the policy to distrust a pose that is actually correct.
        Lens distortion belongs in `estimate_cube_pose`'s distCoeffs (currently
        zeros, matching `camera/calibration.npz`), not here.
        """
        a = getattr(self, "_img_aug", None)
        if a is None:
            return gray
        out = gray
        if a["blur"] > 0.05:
            k = int(2 * round(3.0 * a["blur"]) + 1)     # +/-3 sigma, odd
            out = cv2.GaussianBlur(out, (k, k), a["blur"])
        x = out.astype(np.float32) / 255.0
        x = np.power(x, a["gamma"], dtype=np.float32)
        x = x * (255.0 * a["gain"]) + a["offset"]
        if a["noise"] > 0.0:
            x += self.np_random.normal(0.0, a["noise"], x.shape)
        return np.clip(x, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ utils
    def _ee_pos(self) -> np.ndarray:
        """Grasp point: midpoint of the two mid jaw pads."""
        return 0.5 * (self.data.geom_xpos[self.fixed_pads[2]]
                      + self.data.geom_xpos[self.moving_pads[2]])

    def _ee_pos_from(self, q: np.ndarray) -> np.ndarray:
        """Grasp point the policy BELIEVES it is at, given encoder angles `q`.
        FK on scratch data (does not touch the live sim). Used only when a joint
        calibration offset is active, so the observed ee is FK(encoder) rather than
        the true pad midpoint -- see DRConfig.joint_offset_rad."""
        d = self._clamp_data
        d.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, d)
        return 0.5 * (d.geom_xpos[self.fixed_pads[2]]
                      + d.geom_xpos[self.moving_pads[2]])

    def _cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_bid].copy()

    def _cube_yaw_true(self) -> float:
        """Cube yaw about world Z, wrapped to [-pi/4, pi/4).

        A cube is 90-degree symmetric, so yaw is only defined modulo pi/2.
        Wrapping matches what aruco_pose returns, and keeps the signal
        continuous instead of jumping whenever a different face wins the vote.
        """
        R = self.data.xmat[self.cube_bid].reshape(3, 3)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        return (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4

    def _jaw_yaw(self) -> float:
        """World yaw of the jaw CLOSING axis, from the two mid pads.

        Taken from geometry rather than from a joint angle so it stays correct
        however the wrist is rolled -- the closing direction is what has to line
        up with a cube face, and no single joint encodes it.
        """
        v = (self.data.geom_xpos[self.moving_pads[2]]
             - self.data.geom_xpos[self.fixed_pads[2]])
        return float(np.arctan2(v[1], v[0]))

    def _align_factor(self) -> tuple[float, float]:
        """(multiplier in [align_floor, 1], signed yaw error in [-pi/4, pi/4]).

        A cube is 90-degree symmetric, so the error is wrapped to +/-45 deg --
        the same wrap `_cube_yaw_true` and `aruco_pose` use. 0 means the jaws
        close onto a face, +/-45 deg means onto the diagonal, which is the
        failure being targeted.

        cos(2*err) rather than a linear ramp: it is flat near alignment (so a
        good grasp is not punished for a degree of error), steepest in the
        middle where the gradient is worth having, and reaches exactly 0 at the
        diagonal without a kink.
        """
        err = self._jaw_yaw() - self._cube_yaw_true()
        err = (err + np.pi / 4) % (np.pi / 2) - np.pi / 4
        floor = self.cfg.reward.align_floor
        a = float(np.cos(2.0 * err))
        return floor + (1.0 - floor) * a, float(err)

    def _grasp_state(self) -> tuple[float, bool, bool, bool]:
        """(is_grasped, fixed jaw touching, moving jaw touching, cube on table).

        A grasp requires more than "both jaws touch the cube". It requires both
        sides to carry real normal force AND to push at each other. Mirrors
        so101-nexus `_is_grasping` (so101-nexus/src/so101_nexus/mujoco/base_env.py:610):
        bilateral contact alone cannot tell a pinch from a straddle, where both
        finger sets rest on the same face of a cube that is still supported by
        the table. That reads as grasped, bears no load, and -- under the old
        predicate -- unlocked the entire lift reward term.
        """
        fixed_n = np.zeros(3)
        moving_n = np.zeros(3)
        fixed_f = moving_f = 0.0
        f_touch = m_touch = on_table = False
        ft = np.zeros(6)

        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.cube_gid not in (g1, g2):
                continue
            other = g2 if g1 == self.cube_gid else g1
            if other == self.table_gid:
                on_table = True
                continue
            if other in self.fixed_pads:
                f_touch = True
            elif other in self.moving_pads:
                m_touch = True
            else:
                continue

            mujoco.mj_contactForce(self.model, self.data, i, ft)
            fn = float(ft[0])
            if fn <= 0.0:
                continue
            # contact frame row 0 is the normal, directed geom1 -> geom2. We want
            # it pointing from the finger into the cube, so flip when the cube is
            # geom1.
            normal = np.array(c.frame[:3], dtype=float)
            if g1 == self.cube_gid:
                normal = -normal
            if other in self.fixed_pads:
                fixed_f += fn
                fixed_n += fn * normal
            else:
                moving_f += fn
                moving_n += fn * normal

        thr = self.cfg.grasp_force_threshold
        grasped = (
            fixed_f >= thr and moving_f >= thr
            and R.opposing_normals_ok(
                fixed_n, moving_n,
                threshold=self.cfg.grasp_opposing_normal_threshold)
        )
        return float(grasped), f_touch, m_touch, on_table

    def _in_collision(self, margin: float = 0.003,
                      include_table: bool = True) -> bool:
        """Arm self-collision, or (when include_table) a link driven into the table.
        Over the contacts the sim step already computed; base-on-table and cube
        contacts are ignored.

        include_table=True mirrors deploy.would_collide exactly -- that is the
        HARDWARE guard, which must stop any link short of the physical table.

        include_table=False is the TRAINING predicate. The OOD deploy jam is a
        SELF-collision (gripper Moving_Jaw into Upper_Arm), never a table contact
        -- see [[deploy-collision-guard]]. Counting table contacts in the reward
        punishes the gripper's Fixed_Jaw grazing the table while grasping a cube
        that SITS on the table (legitimate, necessary), which makes grasp
        unlearnable: isolation runs gave collision-penalty-only -> grasp_rate 0
        vs deploy-limits-only -> 0.15. So the reward penalises self-collision
        only; the solid sim table plus the runtime guard handle table contact."""
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.dist >= margin:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.cube_gid in (g1, g2):
                continue
            if self.table_gid in (g1, g2):
                if not include_table:
                    continue                       # training ignores table contact
                other = g2 if g1 == self.table_gid else g1
                if other in self._base_geoms:      # base legitimately rests on table
                    continue
                return True                        # a link is in the table
            if self.model.geom_bodyid[g1] != self.model.geom_bodyid[g2]:
                return True                        # arm self-collision
        return False

    def _target_blocked(self, q: np.ndarray) -> bool:
        """Would COMMANDING joint pose q self-collide, or drive a link more than
        floor_pen_m through the table? FK on scratch data (does not touch the live
        sim). Exactly deploy.would_collide(include_table=False, floor_pen); a table
        graze (the grasp) is allowed, a plunge is not."""
        d = self._clamp_data
        d.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, d)
        pen = self.cfg.floor_pen_m
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.cube_gid in (g1, g2):
                continue
            if self.table_gid in (g1, g2):
                other = g2 if g1 == self.table_gid else g1
                if other in self._base_geoms:
                    continue
                if c.dist < -pen:                  # a plunge, not a graze
                    return True
                continue
            if c.dist < 0.003 and self.model.geom_bodyid[g1] != self.model.geom_bodyid[g2]:
                return True                        # arm self-collision
        return False

    def _guarded_target(self, delta: np.ndarray) -> np.ndarray:
        """deploy.guarded_step, in the training loop: advance _target by delta but
        back off the ARM joints (0..4) so the COMMAND never self-collides or
        plunges the table. The GRIPPER joint (5) is always advanced in full -- jaw
        closure cannot drive a link into the table, and freezing it whenever the
        arm is held at the surface is exactly what stops the grasp (the jaws never
        close). Keeps sim and hardware on the same commanded pose."""
        lo, hi = self.jlim[:, 0], self.jlim[:, 1]
        cand = np.clip(self._target + delta, lo, hi)
        if not self._target_blocked(cand):
            return cand
        arm = delta.copy()
        for f in (0.66, 0.33):
            arm[:5] = delta[:5] * f                # gripper (5) stays full
            trial = np.clip(self._target + arm, lo, hi)
            if not self._target_blocked(trial):
                return trial
        arm[:5] = 0.0                              # hold the arm, still close jaws
        return np.clip(self._target + arm, lo, hi)

    def _loads(self) -> np.ndarray:
        """Per-joint actuator force, normalised to [-1, 1] by forcerange.

        Stands in for the STS3215's Present_Load register. This replaces the two
        per-jaw contact booleans the observation used to carry: those cannot be
        read on this arm at all -- a Feetech servo reports load, not which pad is
        touching what -- so a policy that leaned on them would have been training
        against a sensor that does not exist.
        """
        f = self.data.actuator_force[self.aid]
        lo, hi = self.model.actuator_forcerange[self.aid].T
        scale = np.maximum(np.abs(hi), np.abs(lo))
        scale = np.where(scale > 0, scale, 1.0)
        # Masked to the channels hardware can supply -- see TaskConfig.load_channels.
        return np.clip(f / scale, -1.0, 1.0) * self._load_mask

    def _obs(self) -> np.ndarray:
        q = self.data.qpos[self.qadr].copy()
        qd = self.data.qvel[self.dadr].copy()
        ee = self._ee_pos()
        cube = self._cube_est
        yaw = self._cube_yaw_est
        load = self._loads()
        # Joint calibration offset: the policy reads the miscalibrated encoder
        # (q + offset) and its ee belief is FK(encoder), while cube stays true.
        # See DRConfig.joint_offset_rad. grasp_frac uses the true gripper q (the
        # offset is arm-only), so it is left on the true pose.
        if np.any(self._joint_offset):
            q = q + self._joint_offset
            ee = self._ee_pos_from(q)
        if self.cfg.dr.enabled:
            q = q + self.np_random.normal(0, self.cfg.dr.obs_joint_noise_rad, 6)
            load = load * (1.0 + self.np_random.normal(0, self.cfg.dr.obs_load_noise, 6))
            if self._load_dropped:
                load = np.zeros(6)
        if self.cfg.zero_load:              # match deploy's zero-load default
            load = np.zeros(6)
        return policy_observation(q, qd, load, ee, cube, yaw, self._grasp_frac())

    def _grasp_frac(self) -> float:
        """Normalised gripper opening, 0 closed .. 1 open."""
        lo, hi = self.jlim[5]
        return float((self.data.qpos[self.qadr[5]] - lo) / (hi - lo))

    # ------------------------------------------------------------------ DR
    def _randomize(self):
        d, m = self.cfg.dr, self.model
        m.body_mass[:] = self._nom["body_mass"]
        m.actuator_gainprm[:] = self._nom["gainprm"]
        m.actuator_biasprm[:] = self._nom["biasprm"]
        m.dof_damping[:] = self._nom["damping"]
        m.dof_frictionloss[:] = self._nom["frictionloss"]
        m.geom_friction[:] = self._nom["geom_friction"]
        self._delay = 0
        self._img_aug = None
        self._backlash = np.asarray(d.backlash_rad, float)

        # ---- the measured plant, applied whether or not DR is on -------------
        # A sysid fit is not randomization. With DR off the sim must still be the
        # arm we measured; otherwise smoke_test and eval report numbers for a
        # machine that does not exist.
        kp_f = np.asarray(d.fit_kp_scale, float)
        kv_f = np.asarray(d.fit_kv_scale, float)
        fr_f = np.asarray(d.fit_friction_scale, float)
        for k, (a, dof) in enumerate(zip(self.aid, self.dadr)):
            m.actuator_gainprm[a, 0] *= kp_f[k]
            m.actuator_biasprm[a, 1] *= kp_f[k]
            m.actuator_biasprm[a, 2] *= kv_f[k]
            m.dof_frictionloss[dof] *= fr_f[k]

        # Action delay is MEASURED PLANT too -- sysid put the serial bus + servo
        # latency at 2-3 control steps (100-150 ms at 20 Hz) -- so it belongs
        # here with the fit, not below the DR gate where it used to sit.
        #
        # It was below, which meant `easy` (DRConfig(enabled=False)) trained at
        # ZERO latency, and so did every eval and smoke_test. The curriculum then
        # stepped straight from 0 ms to 100-150 ms at `mid`, and that single
        # discontinuity is what destroyed the transfer: ablating mid's DR
        # component by component against runs/K_liftfix_fresh (2026-08-07),
        #
        #   mid as-is                  6/40 lift      all DR off  22/40
        #   NO ACTION DELAY           20/40 lift   <- recovers nearly all of it
        #   obs noise -> default       6/40      shoulder friction tamed  7/40
        #   backlash fixed             6/40      kp/kv bands off          5/40
        #
        # every other component was within noise. Two `mid` runs (M, N) decayed
        # monotonically to 0.000 lift from a policy that scored 0.15 zero-shot,
        # because they were asked to acquire latency tolerance in one jump.
        # Drawn per episode so the spread is still randomized; only its presence
        # is now unconditional.
        self._delay = int(self.np_random.integers(d.action_delay_steps[0],
                                                  d.action_delay_steps[1] + 1))

        # Latched joint calibration offset (arm joints only; gripper stays true).
        # Applied whether or not the DR bands are on -- it is the robustness term
        # the hardware needs at every stage (arm_wrist -6.2deg deploy residual),
        # like the fitted plant and the action delay above. See
        # DRConfig.joint_offset_rad and _obs.
        jo = d.joint_offset_rad
        if jo > 0.0:
            self._joint_offset = self.np_random.uniform(-jo, jo, 6) * \
                np.array([1., 1., 1., 1., 1., 0.])
        else:
            self._joint_offset = np.zeros(6)

        if not d.enabled:
            return
        u = self.np_random.uniform
        # Independently per joint: one joint's slop says nothing about another's.
        self._backlash = self._backlash * u(*d.backlash_scale, size=6)
        if d.image_dr:
            # One camera per episode, not per frame -- see _augment_gray.
            self._img_aug = dict(blur=u(*d.img_blur_sigma),
                                 gamma=u(*d.img_gamma),
                                 gain=u(*d.img_gain),
                                 offset=u(*d.img_offset),
                                 noise=u(*d.img_noise_sd))
        for b in self.arm_bids:
            m.body_mass[b] *= u(*d.link_mass_scale)
        # Bands multiply the fitted values applied above, so the fit and the DR
        # range never stack.
        for k, (a, dof) in enumerate(zip(self.aid, self.dadr)):
            s = u(*d.actuator_kp_band)
            m.actuator_gainprm[a, 0] *= s
            m.actuator_biasprm[a, 1] *= s
            m.actuator_biasprm[a, 2] *= u(*d.actuator_kv_band)
            m.dof_damping[dof] *= u(*d.joint_damping_scale)
            m.dof_frictionloss[dof] *= u(*d.joint_friction_band[k])
        m.body_mass[self.cube_bid] = u(*d.cube_mass)
        m.geom_friction[self.cube_gid, 0] = u(*d.cube_friction)
        m.geom_friction[self.table_gid, 0] = u(*d.table_friction)
        # (the action-delay draw moved above the DR gate -- it is measured plant)
        # Per-episode, not per-step: on hardware the load reading is either
        # available for the whole run or it is not.
        self._load_dropped = bool(self.np_random.random() < d.obs_load_dropout_p)

    # ------------------------------------------------------------------ gym
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._randomize()
        mujoco.mj_resetData(self.model, self.data)

        q0 = self._home + self.np_random.normal(0, 0.02, 6)
        q0 = np.clip(q0, self.jlim[:, 0], self.jlim[:, 1])
        self.data.qpos[self.qadr] = q0
        self.data.ctrl[self.aid] = q0
        self._target = q0.copy()
        self._prev_target = q0.copy()

        r = self.np_random.uniform(*self.cfg.spawn_radius)
        th = self.np_random.uniform(*self.cfg.spawn_angle)
        self.data.qpos[self.cube_qadr:self.cube_qadr + 3] = [
            r * np.cos(th), r * np.sin(th),
            self.cfg.cube_half + 1e-4 - self.cfg.base_riser_m]
        yaw = self.np_random.uniform(-np.pi, np.pi)
        self.data.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = [
            np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

        mujoco.mj_forward(self.model, self.data)
        self._t = 0
        self._hold = 0
        self._ever_success = False
        # `_delay` entries, NOT `_delay + 1`. MEASURED 2026-08-10: with the +1,
        # `data.ctrl` first saw a step-0 command at step `_delay + 1`, so every
        # band simulated one step (50 ms) more latency than it named. The
        # (2,3)->(1,2) correction of 2026-08-07 therefore never reached the
        # plant -- it moved the sim from 150-200 ms to 100-150 ms, i.e. to
        # exactly the value that correction had just diagnosed as unlearnable.
        # With this fix (1,2) finally means 50-100 ms, bracketing the 62-78 ms
        # onset hwcheck_full measured directly.
        self._queue = [q0.copy() for _ in range(self._delay)]

        # Seed the potentials from the post-settle state, as
        # PickEnv._refresh_reset_reference_state does
        # (so101-nexus/src/so101_nexus/mujoco/pick_env.py:189). Without this the
        # first step pays a spurious delta against a stale or zero potential.
        self._obj_z0 = float(self._cube_pos()[2])   # per-episode lift baseline
        grasp0, *_ = self._grasp_state()
        scale = self.cfg.reward.tanh_shaping_scale
        d0 = float(np.linalg.norm(self._cube_pos() - self._ee_pos()))
        # Must use the SAME formula as _reward, alignment factor included, or the
        # first step pays a spurious delta for a yaw error it did not create.
        self._prev_reach = R.reach_progress(d0, scale=scale) * self._align_factor()[0]
        self._prev_grasp = grasp0
        # lift_progress(0, ...) == 0 regardless of grasp, since tanh(0) == 0.
        self._prev_lift = 0.0
        self._prev_action = np.zeros(6)

        # Latch the cube estimate for the episode.
        truth = self._cube_pos()
        self._detect_ok = True
        if self.cfg.obs_source == "aruco":
            est = self._detect_cube()
            self._detect_ok = est is not None
            if est is not None:
                self._cube_est, self._cube_yaw_est = est.position, est.yaw
            else:
                # The spawn annulus is clamped to the region the wrist camera can
                # actually see, so this should be rare. Fall back to truth rather
                # than feeding the policy a silent zero, and flag it in info so a
                # rising miss rate is visible instead of quietly poisoning the run.
                self._cube_est, self._cube_yaw_est = truth, self._cube_yaw_true()
        else:
            self._cube_est = truth
            self._cube_yaw_est = self._cube_yaw_true()
        # Per-episode cube-position error the policy must be robust to. Combine
        # the standalone knob with any DR band (in quadrature -- independent
        # sources) so it applies at every stage, `easy` included. Latched: drawn
        # once here, so the whole episode sees a constant offset, mirroring the
        # hardware latch. Also perturbs the "aruco" path, whose own estimator
        # error is then on top.
        dr_sigma = (self.cfg.dr.obs_cube_noise_m if self.cfg.dr.enabled else 0.0)
        sigma = float(np.hypot(self.cfg.cube_obs_noise_m, dr_sigma))
        if sigma > 0.0:
            self._cube_est = self._cube_est + self.np_random.normal(0, sigma, 3)
        return self._obs(), {"detect_ok": float(self._detect_ok)}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float64), -1, 1)
        delta = a * self.cfg.max_delta_rad

        # backlash: small commanded moves do not move the output shaft.
        # Applied UNCONDITIONALLY -- backlash_rad is MEASURED (measure_backlash.py,
        # 2026-08-07), so it is plant, not randomization, and belongs on the same
        # side of the gate as the fit_* scales and the action delay. It was inside
        # `if dr.enabled` until 2026-08-10, which meant stage `easy` AND every
        # eval env ran an arm with zero gearbox slop -- and made easy->mid a step
        # discontinuity in backlash on top of the DR bands. Only the SPREAD
        # (backlash_scale, applied in _randomize) is randomization.
        delta = np.where(np.abs(delta) < self._backlash, 0.0, delta)

        if self.cfg.floor_clamp:
            self._target = self._guarded_target(delta)
        else:
            self._target = np.clip(self._target + delta,
                                   self.jlim[:, 0], self.jlim[:, 1])
        self._queue.append(self._target.copy())
        self.data.ctrl[self.aid] = self._queue.pop(0)

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self._t += 1
        r, terminated, info = self._reward(a)
        truncated = self._t >= self.max_steps
        return self._obs(), r, terminated, truncated, info

    def set_lift_height(self, h: float):
        """Curriculum hook: raise the success bar during training. The lift is
        hard to discover from a grasp-only warm start because lifting high slips
        the grip (cube drops -> negative reward), so the policy learns to lift a
        few mm and stop. Starting the bar where it already succeeds (~5mm) and
        annealing to lift_height locks in a stable grasp-and-hold at each level
        before raising it. Called across subproc envs via env_method."""
        self.cfg.lift_height = float(h)

    def set_align_floor(self, f: float):
        """Curriculum hook: tighten the face-alignment floor during training.
        align_floor is what the reach potential retains when the jaws are fully
        diagonal to the cube (see RewardConfig.align_floor); at 0.5 the policy
        can grasp on a ~13deg corner and still bank most of the reach reward, so
        it never squares up. Lowering it late (after the approach/grasp are
        established) makes a diagonal grasp cost more without starving the reach
        gradient early. Pushed across subproc envs via env_method."""
        self.cfg.reward.align_floor = float(f)

    # -------------------------------------------------------------- reward
    def _reward(self, action):
        """Potential-shaped reach + grasp + lift, plus a terminal completion lift.

        Structure follows so101-nexus `_lift_reward`
        (so101-nexus/src/so101_nexus/mujoco/base_env.py:1091). Every sub-goal
        here -- reaching, grasping, lifting -- is a strict subset of success's
        completion surface, so each must enter as a potential *delta*. Fed as raw
        state values (what this env did before), they pay out every step forever
        and a policy that parks in a high-potential state without finishing
        out-earns one that completes the task.
        """
        rc = self.cfg.reward
        scale = rc.tanh_shaping_scale
        ee, cube = self._ee_pos(), self._cube_pos()
        d = float(np.linalg.norm(cube - ee))
        grasp_now, f, m, on_table = self._grasp_state()
        height = float(cube[2] - self._obj_z0)

        align, yaw_err = self._align_factor()
        reach_now = R.reach_progress(d, scale=scale) * align
        # grasp_only drops the lift potential: with d_lift==0 the task term never
        # pays out during the episode, so the only upward gradient after a grasp is
        # gone and the terminal grasp (below) becomes the sole global maximum.
        lift_now = 0.0 if self.cfg.grasp_only else R.lift_progress(
            height, scale=rc.lift_shaping_scale, grasped=grasp_now)

        d_reach = R.potential_shaping(reach_now, self._prev_reach)
        d_grasp = R.potential_shaping(grasp_now, self._prev_grasp)
        d_lift = R.potential_shaping(lift_now, self._prev_lift)
        self._prev_reach, self._prev_grasp, self._prev_lift = reach_now, grasp_now, lift_now

        # grasp_only: a firm grasp IS the objective, so it terminates on its own
        # (held success_hold_steps) at the full budget. The lift task additionally
        # requires clearing lift_height.
        success = grasp_now > 0.5 and (self.cfg.grasp_only
                                       or height > self.cfg.lift_height)
        self._hold = self._hold + 1 if success else 0
        terminated = self._hold >= self.cfg.success_hold_steps
        if terminated:
            self._ever_success = True

        reaching_term = rc.reaching * d_reach
        grasping_term = rc.grasping * d_grasp
        task_term = rc.task_objective * d_lift
        shaped = reaching_term + grasping_term + task_term

        # On completion, lift to the full budget so the terminal step is always
        # the global maximum (RewardConfig.compute, config.py:563).
        #
        # DO NOT "fix" this by switching to a fixed horizon. so101-nexus reports
        # terminate-on-success as its #1 finding -- with a DENSE PER-STEP reward,
        # succeeding ends the reward stream and PPO farms reaching forever -- and
        # PPO here does look like that failure (0.70 grasp, 0.000 lift, holds the
        # cube 135/160 steps at 5 mm). It is NOT that failure. MEASURED
        # 2026-08-10, same reward, same plant, 30 episodes:
        #
        #     S1 (lifts)          return +0.942    18/30 success   112 mm
        #     V  (holds at 5 mm)  return +0.190     0/30 success    5.3 mm
        #
        # Lifting already pays ~5x holding. The telescoping potentials make total
        # return nearly independent of episode length, so nexus's failure mode
        # cannot occur here -- which is exactly what the RewardConfig docstring
        # above already says. PPO's problem is exploration, not the horizon.
        base = shaped + (1.0 - shaped) * float(terminated)

        action_delta_norm = float(np.linalg.norm(action - self._prev_action))
        energy_norm = float(np.linalg.norm(action))
        self._prev_action = np.asarray(action, float).copy()
        r = (base
             - rc.action_delta_penalty * action_delta_norm
             - rc.energy_penalty * energy_norm)
        # A penalised success must never fall below the best a non-terminal step
        # can reach (RewardConfig.apply_penalties, config.py:669).
        if terminated:
            r = max(r, 1.0 - rc.completion_bonus)

        # Cube knocked out of the workspace: dead episode.
        out_of_bounds = bool(np.linalg.norm(cube[:2]) > 0.42 or cube[2] < -0.05)
        if out_of_bounds:
            terminated = True
            r -= rc.out_of_bounds_penalty

        collided = (rc.self_collision_penalty > 0.0
                    and self._in_collision(include_table=False))
        if collided:
            terminated = True
            r -= rc.self_collision_penalty

        return r, terminated, {
            # EVER succeeded this episode, not "is succeeding right now". Under
            # terminate_on_success the episode ends at success so the two are
            # identical, which keeps every historical lift_rate comparable. Under
            # fixed horizon they are NOT: the policy can succeed at step 50 and
            # drop the cube by truncation, and the instantaneous flag would score
            # that as a failure.
            "is_success": float(self._ever_success),
            "dist": d, "height": height, "grasped": grasp_now,
            # Watch these in `mid`. yaw_err -> 0 is the behaviour change the
            # alignment term is buying; if align stays near align_floor while
            # grasp_rate climbs, the policy is still taking the diagonal.
            "align": align, "yaw_err": yaw_err,
            "yaw_err_deg": float(np.degrees(abs(yaw_err))),
            "touch_fixed": float(f), "touch_moving": float(m),
            "on_table": float(on_table), "detect_ok": float(self._detect_ok),
            "collision": float(collided),
            "reward_components": {
                "reaching": reaching_term,
                "grasping": grasping_term,
                "task_objective": task_term,
                "completion_bonus": r - shaped
                                    + rc.action_delta_penalty * action_delta_norm
                                    + rc.energy_penalty * energy_norm,
                "action_delta_penalty": -rc.action_delta_penalty * action_delta_norm,
                "energy_penalty": -rc.energy_penalty * energy_norm,
            },
        }

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera=self.camera)
        return self._renderer.render()

    def close(self):
        for attr in ("_renderer", "_obs_renderer"):
            r = getattr(self, attr, None)
            if r is not None:
                r.close()
                setattr(self, attr, None)


gym.register(id="SO101Lift-v0", entry_point=SO101LiftEnv)
