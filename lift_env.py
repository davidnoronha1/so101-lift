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
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

import so101_calib as C
import rewards as R

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCENE = os.path.join(_HERE, "scene_lift.xml")


@dataclass
class DRConfig:
    """Domain randomization ranges. Widen until the policy stops caring."""
    enabled: bool = True
    link_mass_scale:   tuple[float, float] = (0.80, 1.20)
    # ------------------------------------------------- fitted plant (NOT random)
    # Per-joint scales on the MJCF nominals, from sysid_fit6_fit.json (log
    # sysid_fit6.json.npz -- despite the name that .npz is a RECORDING, 2026-08-07).
    # sysid_fit_v1/_v2_superseded.json are older passes; don't use them.
    #
    # These are applied UNCONDITIONALLY in _randomize, before and independently
    # of `enabled`, because a measured plant is not randomization -- it is the
    # plant. With DR off (smoke_test, eval) the sim should still be the arm we
    # measured, not the MJCF's out-of-the-box guess. The *_band fields below are
    # the randomization, and they multiply these. That ordering is what keeps the
    # fit and the DR range from stacking.
    #
    # Order is C.NAMES: base, shoulder, bicep, elbow, wrist, gripper.
    fit_kp_scale:  tuple[float, ...] = (2.20, 0.40, 1.70, 2.20, 2.20, 1.00)
    fit_kv_scale:  tuple[float, ...] = (1.00, 0.50, 2.00, 2.00, 2.00, 1.00)
    # arm_shoulder's fitted friction is 0.25x -- the grid FLOOR, and a 64x
    # disagreement with all five neighbours. It is not applied here: the fit is
    # most likely absorbing unmodelled gravity droop rather than measuring
    # friction, so the shoulder keeps the MJCF nominal (1.0) and instead carries
    # a deliberately wide band below to say "we do not know this one".
    fit_friction_scale: tuple[float, ...] = (16.0, 1.00, 16.0, 16.0, 16.0, 8.0)

    # ------------------------------------------------------ bands (the random part)
    # RELATIVE to the fitted values above, not to the MJCF. 1.0 means "exactly
    # the fit".
    #
    # kp identifiability, measured 2026-08-07 by kp_sweep.py: RMSE-vs-kp
    # saturates on four of six joints -- arm_base/elbow/wrist are flat within
    # 0.05 deg from x1.3-1.7 all the way to the x4.0 grid edge, so their fitted
    # values are the argmin of a plateau and mean only "kp is at least this".
    # arm_shoulder (x0.4) and arm_gripper (x1.0) ARE sharply identified. The
    # band is therefore asymmetric upward: below the knee the data genuinely
    # rejects the value, above it the data is silent, so uncertainty lives on
    # the high side.
    actuator_kp_band: tuple[float, float] = (0.75, 1.60)
    actuator_kv_band: tuple[float, float] = (0.70, 1.40)
    joint_damping_scale: tuple[float, float] = (0.5, 2.5)  # no-op: dof_damping is 0 in this MJCF
    # Per-joint because arm_shoulder's centre is a fallback, not a measurement.
    # Its band spans 0.25x-16x the nominal -- i.e. the whole range the other five
    # joints occupy -- so the policy cannot assume any particular shoulder
    # friction. The rest get a tight band around a value the grid confirmed as a
    # genuine optimum (16x survived a search that offered 32 and 64).
    joint_friction_band: tuple[tuple[float, float], ...] = (
        (0.75, 1.30),    # arm_base
        (0.25, 16.0),    # arm_shoulder -- unknown, see above
        (0.75, 1.30),    # arm_bicep
        (0.75, 1.30),    # arm_elbow
        (0.75, 1.30),    # arm_wrist
        (0.75, 1.30),    # arm_gripper
    )
    # Cube weighed at ~20 g. Band is +/-25% around it rather than the old
    # (0.010, 0.040), which spanned 4x and was centred on nothing.
    cube_mass:         tuple[float, float] = (0.015, 0.025)
    # STILL UNMEASURED. Left deliberately broad: a 3D-printed or painted cube
    # on a wooden bench plausibly sits anywhere in 0.5-1.2, and the failure
    # mode of guessing narrow is a policy that only works at the guess.
    cube_friction:     tuple[float, float] = (0.5, 1.2)
    # STILL UNMEASURED, same reasoning as cube_friction. Slightly lower centre
    # because the sliding pair that matters is cube-on-table and a smooth bench
    # surface is the more likely error.
    table_friction:    tuple[float, float] = (0.4, 1.0)
    # Serial bus + servo latency, in control steps at 20 Hz (50 ms each).
    #
    # CORRECTED 2026-08-07 from (2, 3). Two sources disagreed and the wrong one
    # was in use:
    #
    #   sysid_fit6_fit.json  delay_steps 2-3   fitted on an INTEGER GRID jointly
    #                                          with kp/kv/friction -- delay
    #                                          absorbs any sluggishness those get
    #                                          wrong, so it overestimates by
    #                                          construction
    #   hwcheck_full.json    onset_s
    #     arm_base 77.7ms  arm_bicep 71.7ms  arm_elbow 61.7ms
    #     arm_shoulder 63.0ms  arm_wrist 75.2ms  arm_gripper 68.6ms
    #                                          = 1.23-1.55 control steps
    #
    # The speed phase measures command->motion onset DIRECTLY: time from the
    # goal write to the first Present_Position sample moving >3 ticks, on a
    # single-register read. It is biased UP if anything (it includes the time to
    # accumulate those 3 ticks), so true transport latency is <= 62-78 ms.
    #
    # (2, 3) was therefore ~2x the real value. That is not a harmless margin:
    # runs/P_easy_latency trained 500k steps of fresh `easy` at (2,3) and never
    # learned the task at all -- peak grasp 0.005, ZERO lifts, only 19/60
    # episodes even touching the cube -- where the identical setup at zero delay
    # (runs/K_liftfix_fresh) reached 0.565 grasp / 0.515 lift.
    #
    # (1, 2) brackets the measurement and keeps a per-episode spread.
    action_delay_steps: tuple[int, int] = (1, 2)
    # MEASURED 2026-08-07 (hwcheck_full.py encoder phase): the worst joint's
    # position sd at rest is 0.00077 rad, i.e. half a tick -- not the ~5 ticks
    # the old guess assumed. Training against 10x the real encoder noise blunts
    # exactly the fine positioning the grasp needs, so this is now the measured
    # value with a margin rather than a guess.
    obs_joint_noise_rad: float = 0.0012
    obs_cube_noise_m: float = 0.004                  # vision localisation error
    # Latched per-episode joint CALIBRATION offset (rad, max abs per arm joint).
    # Models a miscalibrated servo zero: the encoder -- and therefore the policy's
    # FK belief of where its own gripper is -- is offset from the true physical
    # pose, while the camera-latched cube stays in the true frame. So the policy
    # cannot open-loop servo believed-ee to cube; it must close the loop on the
    # cube/ee error. This is the term the hardware needs: every deploy showed a
    # persistent arm_wrist -6.2deg home residual (deploy-20260824) that BE, trained
    # with zero calibration offset, could not tolerate. Applied to arm joints only
    # (gripper is force-based); latched at reset. Default 0.0 keeps runs unchanged.
    joint_offset_rad: float = 0.0
    # Noise and dropout on the ONE load channel hardware actually provides.
    # See TaskConfig.load_channels for why the other five are masked off.
    #
    # The policy learned to DEPEND on load: ablation on a 250k checkpoint took
    # grasping from 9/60 to 0/60. But measure_load.py showed the real signal is
    # narrower than the sim's, so the job here is no longer "tolerate zeros" --
    # deploy.py now sends a mapped gripper channel. What remains uncertain is
    # seating: the cube endpoint moved 144 -> 160 counts between runs. The knee
    # map absorbs that (both mapped to -1.000), so the residual risk is a missed
    # read, not a wrong scale. Hence lower noise and dropout than before.
    obs_load_noise: float = 0.05
    obs_load_dropout_p: float = 0.10
    # Gearbox slop + stiction, as a deadband on the commanded delta. MEASURED on
    # hardware 2026-08-07 by measure_backlash.py (backlast.dat), replacing a
    # 0.010 scalar guess. Per-joint in C.NAMES order -- base, shoulder, bicep,
    # elbow, wrist, gripper -- because the spread across joints is 3.7x and the
    # guess was wrong in BOTH directions:
    #
    #   joint         ticks    rad     % of max_delta_rad (0.08)
    #   arm_base        5.0   0.0077        9.6
    #   arm_shoulder   11.0   0.0169       21.1   <- worst, and gravity-loaded
    #   arm_bicep       7.0   0.0107       13.4
    #   arm_elbow       3.0   0.0046        5.8
    #   arm_wrist       3.0   0.0046        5.8   <- drives the grasp
    #   arm_gripper     4.0   0.0061        7.7   <- drives the grasp
    #
    # A single scalar cannot represent this. The old 0.010 over-modelled four
    # joints (killing fine positioning the real arm has) while under-modelling
    # arm_shoulder by 70%. Note the two joints that actually place the jaws are
    # the TIGHTEST -- the feared "fine positioning is dead on hardware" outcome
    # did not happen, so this is a correction, not a new constraint.
    backlash_rad: tuple[float, ...] = (0.0077, 0.0169, 0.0107,
                                       0.0046, 0.0046, 0.0061)
    # Per-joint, per-episode scale on the above. Backlash is not one number even
    # within a joint: it varies with gear engagement and, on the gravity-loaded
    # joints, with direction. arm_shoulder and arm_bicep both needed ~2x more
    # commanded step in -1 than in +1 at every pose, while arm_base (vertical
    # axis, no gravity torque) was symmetric. The model has one symmetric
    # deadband per joint, so that asymmetry is randomised over rather than
    # represented. Range covers the measured per-probe min/max about each median.
    backlash_scale: tuple[float, float] = (0.5, 1.8)

    # ---------------------------------------------------------------- image DR
    # Applies to the RENDERED WRIST FRAME before ArUco detection, so it only
    # bites when obs_source == "aruco". A MuJoCo render is a noiseless, evenly
    # lit, perfectly focused image; the real wrist camera is none of those, and
    # what breaks marker detection on hardware is almost always exposure, focus
    # or motion blur rather than geometry. Without this the policy trains on a
    # detector that never fails for photometric reasons and then meets one that
    # does.
    #
    # Cheap because the cube pose is LATCHED once per episode (see
    # TaskConfig.obs_source): augmentation touches one frame per ~160 steps.
    # Measured 3.11 ms/episode = 0.0195 ms/step against 0.347 ms/step of
    # physics, i.e. ~5.6% slower and only in the `vision` stage. If detection
    # ever moves per-step, re-measure before keeping this.
    #
    # Applied in physical order in _augment_gray: optics (blur) -> sensor
    # response (gamma, gain, offset) -> readout (noise). Ranges are per-episode.
    image_dr: bool = True
    img_blur_sigma: tuple[float, float] = (0.0, 1.2)   # px; defocus + motion
    img_gamma: tuple[float, float] = (0.7, 1.4)        # <1 brightens midtones
    img_gain: tuple[float, float] = (0.75, 1.30)       # contrast / exposure
    img_offset: tuple[float, float] = (-25.0, 25.0)    # counts, black level
    img_noise_sd: tuple[float, float] = (0.0, 6.0)     # counts, readout noise


@dataclass
class RewardConfig:
    """Normalised reward budget, mirroring so101-nexus `RewardConfig`
    (so101-nexus/src/so101_nexus/config.py:475), whose `MuJoCoPickLift-v1` is
    this same task.

    The four weights must sum to 1.0 and a successful terminal step is lifted to
    the full budget, so success is always the global maximum with
    `completion_bonus` as the guaranteed margin over any non-terminal state.
    That property is the whole point: the previous hand-scaled reward here paid
    ~314 over an episode for grasping the cube and hovering just below the
    success height, against 20 for actually completing the lift -- and since
    success terminates the episode, never finishing was strictly optimal.
    """
    reaching: float = 0.25
    grasping: float = 0.25
    task_objective: float = 0.25
    completion_bonus: float = 0.25
    # Smoothness, not magnitude. Penalising |action| (as this env used to)
    # discourages moving at all; penalising the step-to-step change is what
    # actually buys transferable, non-jerky trajectories on a real servo bus.
    #
    # Sized against measurements, not taste: per episode this costs a scripted
    # grasp 0.029 and random flailing 0.61, so it still separates smooth from
    # jerky by ~21x. The obvious-looking 0.01 gives the same ratio but bills
    # random exploration 3.07 -- an order of magnitude more than the entire
    # telescoped reach potential (0.21) -- so the first thing SAC would learn is
    # to stop moving. Raise it once the policy can already reach.
    action_delta_penalty: float = 0.002
    energy_penalty: float = 0.0
    tanh_shaping_scale: float = 5.0
    # Separate scale for the LIFT potential, because it measures a different
    # quantity over a different range and 5.0 was silently starving it.
    #
    #   reach_progress = 1 - tanh(scale*d), d spans ~0.22 m -> tanh(1.10)=0.80
    #   lift_progress  =     tanh(scale*h), h spans  0.08 m -> tanh(0.40)=0.38
    #
    # At a shared 5.0 a COMPLETE lift telescoped to only 0.25*0.38 = 0.095 of the
    # budget, against 0.25 paid in full for merely closing the jaws -- grasping
    # was worth 2.6x the entire lift. Measured on runs/F_align085 (60 episodes,
    # DR off, deterministic): the grip was solid (held 102 of 160 steps, yaw err
    # 8.7 deg at grasp, no slipping) and 14 of 18 grasps simply PARKED at a
    # median 9.6 mm. The policy was following the gradient it was given.
    #
    # 25.0 makes tanh(25*0.08) = 0.964, so a full lift telescopes to 0.241 --
    # on par with grasping's 0.25 -- and the gradient at the moment of decision
    # (just grasped, h=0) goes from 1.25 to 6.25 per metre. Success remains the
    # global maximum either way; this only changes how the sub-goal budget is
    # spent, not the ordering.
    lift_shaping_scale: float = 25.0
    # ------------------------------------------------------- face alignment
    # The lift_rate=2.5% diagnosis: the policy grips at 46 N (scripted 48 N, so
    # force is not the problem) but closes on the 30 mm cube's 42 mm DIAGONAL
    # instead of a face. At jaw 0.219 rad the pads are 37.7 mm apart -- enough
    # for a face, not for a corner -- so 7 of 9 grasps slip and median max
    # height is 2.2 mm. Cube yaw was already in the observation and unused,
    # because nothing in the reward ever paid for using it.
    #
    # This enters by MULTIPLYING the reach potential, not as a fifth budget
    # line. Two reasons:
    #   * The four weights must sum to 1.0 and a terminal step is lifted to the
    #     full budget, which is what makes success the global maximum. A fifth
    #     additive term would have to come out of the other four or break that.
    #   * Alignment is a strict subset of success's completion surface, exactly
    #     like reaching, so it has to telescope as part of a potential or it
    #     pays out every step and the policy learns to hover while aligned.
    #
    # Multiplying also gets the coupling right for free: the alignment gradient
    # is scaled by reach_progress, so it is negligible across the room and
    # sharpest at the cube -- which is where yaw actually matters.
    #
    # align_floor is what the potential retains when fully diagonal. It is NOT
    # 0: zeroing it would erase the reach gradient for a misaligned approach,
    # and early in training every approach is misaligned, so the policy would
    # lose the signal that gets it to the cube at all. At 0.5 an aligned
    # approach is worth exactly 2x a diagonal one.
    align_floor: float = 0.5
    # Out-of-workspace bailout. Scaled to the normalised budget (was -5.0).
    out_of_bounds_penalty: float = 1.0
    # Terminate + penalise a self-collision (or a link into the table), using the
    # SAME contact predicate as deploy.would_collide so sim and hardware agree on
    # what a jam is. 0.0 = off (existing runs unchanged); 1.0 mirrors
    # out_of_bounds_penalty. This is the term that teaches the policy to avoid the
    # deploy-20260821 gripper->upper-arm fold, which a joint range cannot express.
    self_collision_penalty: float = 0.0

    def __post_init__(self):
        total = self.reaching + self.grasping + self.task_objective + self.completion_bonus
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Reward weights must sum to 1.0, got {total:.6f}")


@dataclass
class TaskConfig:
    control_hz: float = 20.0
    episode_seconds: float = 8.0
    max_delta_rad: float = 0.08         # per control step, per joint
    # Feed the load obs channel (obs[12:18]) as ZEROS. The hardware Present_Load
    # saturates/sign-flips (deploy zeros it by DEFAULT, and BH/BL grasp fine
    # without it); training with it zeroed makes the obs match deploy EXACTLY, so
    # there is no sim2real load OOD and no deploy --zero-load assumption to carry.
    zero_load: bool = False
    cube_half: float = 0.015
    # Height (m) the arm base is mounted ABOVE the table. scene_lift.xml models the
    # base flush with the table (table plane at z=0), but the real rig sits on a
    # ~15mm base plate (measured; confirmed by fk_audit.py -- forward reach matches
    # the model within +-1cm while the grasp point reads a consistent ~15mm too
    # high). When >0, __init__ lowers the table plane by this and reset() spawns the
    # cube on the lowered table (centre at cube_half - base_riser_m), so the whole
    # sim matches the real rig and the policy trains IN-distribution for it. Default
    # 0.0 keeps every prior run byte-identical. See CC6 / deploy BASE_RISER_M.
    base_riser_m: float = 0.0
    # Cube spawn annulus in the base frame (metres, radians).
    #
    # The arm's workspace faces -Y, so the annulus is centred on -pi/2, NOT +X.
    # The bound that actually sets these numbers is not reach -- IK reaches
    # r=0.14..0.29 at +/-50 deg -- it is what the wrist camera can SEE. At the
    # real lens (fovy 32.8) the region where the cube is detected 100% of the
    # time at the home pose is only ~15 deg wide and ~6 cm deep, measured on a
    # grid. Spawning outside it means the policy starts blind, so the annulus is
    # clamped to that box. Widening any of these three numbers requires
    # re-measuring detection, not just checking reachability.
    spawn_radius: tuple[float, float] = (0.195, 0.255)
    spawn_angle:  tuple[float, float] = (-np.pi/2 - 0.131, -np.pi/2 + 0.131)
    # Home arm_base rotation. Offset so the wrist camera's visible cone is
    # centred on the spawn annulus instead of sitting entirely off to one side;
    # the cone slides with this angle but does not widen.
    home_base_rot: float = -0.175
    lift_height: float = 0.08           # above table, counts as success
    success_hold_steps: int = 5
    # Clamp the sim to the conservative HARDWARE deploy envelope
    # (so101_calib.deploy_joint_limits) instead of the full mechanical range.
    # Default False so every existing run (S1, the SAC pipeline) is byte-
    # identical; set True to train a policy that lives inside what deploy.py
    # will actually command. See RewardConfig.self_collision_penalty -- the two
    # are meant to be used together (deploy-20260821 self-jam).
    use_deploy_limits: bool = False
    # Per-episode isotropic error added to the cube position the policy OBSERVES
    # (metres, std), on top of any DR. Applied ONCE at reset and latched for the
    # episode -- this is exactly how the hardware ArUco estimate behaves (one
    # detection, fixed for the run), so it models real localization error, not
    # sensor jitter. Default 0.0 keeps existing runs byte-identical. Set it
    # generous (~0.015-0.02) so a policy trained on privileged truth stops
    # relying on perfect localization; deploy-20260821-171713 dove into the table
    # because the latched cube z was 2cm off and the easy policy had never seen
    # cube-position error. See [[cc5-collision-penalty-table-trap]].
    cube_obs_noise_m: float = 0.0
    # Clamp the COMMANDED target every step so it never drives a link into a
    # self-collision or more than floor_pen_m through the table -- the SAME guard
    # deploy.guarded_step runs on hardware. Without it the policy grasps by
    # commanding targets 9-17cm BELOW the table (median 89mm) and letting sim
    # contact arrest the arm for free; on position-controlled servos that target
    # is a torque overload (deploy-20260821-171713), and clamping it at deploy
    # time then drops an unclamped policy's grasp to ~0. Training under the clamp
    # makes the learned grasp hardware-feasible. Default False keeps existing runs
    # byte-identical. See [[cc5-collision-penalty-table-trap]].
    floor_clamp: bool = False
    floor_pen_m: float = 0.006
    # Train a GRASP-ONLY policy: a firm grasp held success_hold_steps is itself
    # the terminal success (lifted to the full reward budget), and the lift
    # potential is dropped entirely. Default False keeps every lift run byte-
    # identical. Why this exists: selecting a "best grasp" checkpoint out of the
    # LIFT reward (runs BA/BB) ships a crippled lift policy -- once it grasps, the
    # largest remaining gradient is tanh(25*height), so it keeps driving the arm
    # UP into the deploy collision guard (deploy-20260821-180420: action
    # [1,1,1,1,1,-1], guard trimmed 153/160 steps, grasp never completes). With no
    # terminal reward for a grasp, "grasp and hold still" -- the state we actually
    # want on hardware -- is not an attractor. grasp_only makes it the global
    # maximum, exactly as lift does for the lift task. Pair with floor_clamp so the
    # learned grasp lives inside the same guard deploy.py runs.
    grasp_only: bool = False
    # "privileged" reads the cube pose from the simulator. "aruco" runs the real
    # OpenCV pipeline (aruco_pose.py) on a rendered wrist frame once at reset and
    # latches the result for the episode -- the cube does not move until touched,
    # so one detection is physically sufficient and it sidesteps the gripper
    # occluding the cube during final approach.
    obs_source: str = "privileged"
    render_width: int = 640
    render_height: int = 480
    # Grasp predicate thresholds, from so101-nexus RobotConfig defaults
    # (so101-nexus/src/so101_nexus/config.py:320).
    grasp_force_threshold: float = 0.5              # N, per finger set
    grasp_opposing_normal_threshold: float = 0.3    # dot(n_fixed, n_moving) <= -this
    # Which load channels hardware can actually supply. MEASURED by
    # hwcheck_full.py, 2026-08-07 evening (hwcheck_full.json).
    #
    #   arm_base       no signal   vertical axis -- gravity exerts no torque
    #                              about it, and the error regressor gave 0.098
    #   arm_shoulder   R2 = 0.996  moving/load vs position error
    #   arm_bicep      R2 = 1.000  static/load vs position error
    #   arm_elbow      r2 = 0.475  MARGINAL, just under the bar -- left OUT
    #   arm_wrist      R2 = 1.000  static/load vs position error
    #   arm_gripper    separation 0.297 at ~zero variance
    #
    # THIS REPLACES THE EARLIER (0,0,0,0,0,1). That mask came from
    # measure_load.py, which regressed against STATIC holds -- and a geared
    # servo parked on target draws idle current whatever load it holds, so the
    # flatness it found measured the gearbox, not the sensor. Sampling while
    # MOVING or under position error, the gravity-loaded joints draw 15-54x
    # more current climbing than descending. The gripper phase reproduced
    # measure_load.py's own documented air value (+0.04692) to five decimals,
    # which cross-validates the new protocol against the old one.
    #
    # deploy.map_load supplies exactly these four; see the gain calibration
    # there. Any channel switched on here MUST have a mapping there, or sim
    # hands the policy a signal the robot answers with a zero.
    load_channels: tuple[float, ...] = (0., 1., 1., 0., 1., 1.)
    dr: DRConfig = field(default_factory=DRConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)


class SO101LiftEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, cfg: TaskConfig | None = None, render_mode=None,
                 camera: str = "wrist"):
        self.cfg = cfg or TaskConfig()
        self.render_mode = render_mode
        self.camera = camera

        self.model = mujoco.MjModel.from_xml_path(_SCENE)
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
        import aruco_pose as AP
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
        return np.concatenate([
            q, qd * 0.1, load, ee, cube, cube - ee,
            [self._grasp_frac(), np.sin(yaw), np.cos(yaw)],
        ]).astype(np.float32)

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
