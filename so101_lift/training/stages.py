"""Stage presets and domain-randomization ablations."""
from __future__ import annotations

from so101_lift.sim.config import DRConfig, TaskConfig

STAGES = ("easy", "mid", "full", "vision")


def make_cfg(stage: str) -> TaskConfig:
    cfg = TaskConfig()
    if stage == "easy":
        cfg.dr = DRConfig(enabled=False)
        # No smoothness penalty while the policy is still finding the task.
        # Measured: a purposeful approach earns +0.00143/step of `reaching` and
        # pays only -0.00036/step of penalty, but RANDOM exploration earns ~0
        # reaching while paying -0.00380/step. So from a random start the only
        # visible gradient is "reduce jerk", which is maximised by not moving,
        # and reaching is unreachable until motion is already coordinated. A
        # 300k-step run confirmed it: zero grasps, `reaching` negative
        # throughout, ent_coef collapsed 0.476 -> 0.005 around a frozen policy.
        # Smoothness is a transfer property; `mid` and `full` are where it
        # belongs. so101-nexus defaults both penalties to 0.0 for this reason.
        cfg.reward.action_delta_penalty = 0.0
    elif stage == "mid":
        # A gentler band than `full`, but note what is NOT reduced: the fit_*
        # scales are the measured plant, not randomization, and they apply at
        # every stage including `easy` (DRConfig applies them with enabled=False
        # too). Only the bands narrow here.
        #
        # backlash and delay were previously softened to (0.005, (0,1)). Both are
        # now measured -- per-joint backlash from backlash.json, delay (1,2) from
        # hwcheck_full's direct onset measurement (62-78 ms) -- and shrinking a
        # measured value is just training against a robot that does not exist,
        # so `mid` keeps the real ones and narrows only their spread.
        #
        # NOTE delay was (2,3) until 2026-08-07, taken from the sysid grid fit.
        # That fit estimates delay jointly with kp/kv/friction and absorbs their
        # error, so it read ~2x the directly measured onset. At (2,3) a fresh
        # 500k `easy` run never learned the task at all. See DRConfig.
        cfg.dr = DRConfig(
            enabled=True,
            link_mass_scale=(0.92, 1.08),
            actuator_kp_band=(0.88, 1.15), actuator_kv_band=(0.85, 1.15),
            joint_damping_scale=(0.8, 1.4),
            # arm_shoulder still gets a wider band than its neighbours even in
            # `mid`: its centre is the MJCF nominal, not a measurement (the fit
            # pinned the 0.25x grid floor and was not trusted). Going straight
            # from (0.85,1.15) here to (0.25,16.0) in `full` would be a step
            # change in the plant halfway through the curriculum.
            joint_friction_band=((0.85, 1.15), (0.50, 4.00), (0.85, 1.15),
                                 (0.85, 1.15), (0.85, 1.15), (0.85, 1.15)),
            cube_mass=(0.015, 0.028), cube_friction=(0.8, 1.2),
            table_friction=(0.7, 1.0), action_delay_steps=(1, 2),   # corrected; see DRConfig
            obs_joint_noise_rad=0.004, obs_cube_noise_m=0.002,
            backlash_scale=(0.8, 1.2),
            image_dr=False,          # `mid` is privileged-obs; nothing renders
        )
    elif stage == "vision":
        # Same physics as `full`, but the cube pose now comes from the real
        # OpenCV pipeline reading a rendered wrist frame. obs_cube_noise_m is
        # zeroed because the estimator supplies its own error -- measured at
        # 0.6mm median when it detects -- rather than a synthetic draw on top.
        cfg.obs_source = "aruco"
        cfg.dr.obs_cube_noise_m = 0.0
    return cfg


# DR components, individually revertible. score_policy.py --sweep scores these ZERO-SHOT
# on a frozen policy; --dr-ablate applies the same mutation for a whole training
# run. Those answer different questions and they do NOT have the same answer:
# zero-shot, action delay was the entire cost of `mid` and everything else was
# noise -- yet three `mid` training runs (M, N, T) collapsed anyway with the
# delay discontinuity removed. `mid`'s DR does not destroy a fixed policy; it
# destroys one that is still learning. Keep the two scripts' mutations identical
# so the two questions stay comparable.
DR_ABLATIONS: dict[str, callable] = {
    "none":          lambda d: None,
    "all_off":       lambda d: setattr(d, "enabled", False),
    "delay":         lambda d: setattr(d, "action_delay_steps", (0, 0)),
    "obs_joint":     lambda d: setattr(d, "obs_joint_noise_rad", 0.0012),
    "obs_cube":      lambda d: setattr(d, "obs_cube_noise_m", 0.0),
    "friction":      lambda d: setattr(d, "joint_friction_band", ((0.85, 1.15),) * 6),
    "backlash":      lambda d: setattr(d, "backlash_scale", (1.0, 1.0)),
    "kpkv":          lambda d: (setattr(d, "actuator_kp_band", (1.0, 1.0)),
                                setattr(d, "actuator_kv_band", (1.0, 1.0))),
    "damping":       lambda d: setattr(d, "joint_damping_scale", (1.0, 1.0)),
    "link_mass":     lambda d: setattr(d, "link_mass_scale", (1.0, 1.0)),
    "cube":          lambda d: (setattr(d, "cube_mass", (0.020, 0.020)),
                                setattr(d, "cube_friction", (1.0, 1.0))),
    "table":         lambda d: setattr(d, "table_friction", (1.0, 1.0)),
}
