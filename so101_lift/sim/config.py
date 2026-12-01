"""Task, reward and randomization settings."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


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
