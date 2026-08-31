"""SAC training for SO101Lift-v0.

Curriculum: with full domain randomization from step 0 the policy usually never
sees a successful grasp and the lift term never fires. Ramp DR, then swap the
privileged cube pose for the real ArUco pipeline last -- learning to grasp and
learning to cope with a noisy estimate at the same time tends to yield neither.

    python train_sac.py --stage easy   --steps 300000
    python train_sac.py --stage mid    --steps 800000  --init runs/easy/final.zip
    python train_sac.py --stage full   --steps 1500000 --init runs/mid/final.zip
    python train_sac.py --stage vision --steps 500000  --init runs/full/final.zip

Watch task/grasp_rate and task/lift_rate separately: they fail for different
reasons and one number hides which stage is stuck. Flat grasp rate is
approach/alignment; grasp rate climbing while lift rate does not is grip force
or the on_table gate. reward/* breaks the return into the same facets the reward
is built from -- that decomposition is what makes a farmed shaping term visible
instead of showing up as "it trains but does nothing useful".

NOTE the spawn annulus is NOT widened across stages. It is clamped to the region
the wrist camera can actually see (lift_env.TaskConfig.spawn_radius); widening it
would start the policy blind. Only DR is ramped.
"""
from __future__ import annotations

import argparse
import os
from collections import deque

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (BaseCallback, CheckpointCallback,
                                                EvalCallback)
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from lift_env import DRConfig, SO101LiftEnv, TaskConfig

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


# DR components, individually revertible. ablate_mid.py scores these ZERO-SHOT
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


class TaskLogger(BaseCallback):
    """Per-episode task rates and per-step reward decomposition."""

    def __init__(self, window: int = 200):
        super().__init__()
        self.succ = deque(maxlen=window)
        self.grasp = deque(maxlen=window)
        self.detect = deque(maxlen=window)
        # Terminal yaw error, in degrees. This is the diagnostic for the
        # lift_rate=2.5% failure: the policy was closing on the cube's 42 mm
        # diagonal rather than a 30 mm face. 45 deg means fully diagonal, 0 means
        # square on a face. If grasp_rate climbs while this sits near 45, the
        # alignment term is not doing its job and lift_rate will stay flat.
        self.yaw_err = deque(maxlen=window)
        self.comp: dict[str, deque] = {}

    def _on_step(self) -> bool:
        for i, done in enumerate(self.locals["dones"]):
            info = self.locals["infos"][i]
            for k, v in info.get("reward_components", {}).items():
                self.comp.setdefault(k, deque(maxlen=2000)).append(v)
            if done:
                self.succ.append(info.get("is_success", 0.0))
                self.grasp.append(info.get("grasped", 0.0))
                self.detect.append(info.get("detect_ok", 1.0))
                self.yaw_err.append(info.get("yaw_err_deg", np.nan))
        if len(self.succ) >= 20:
            self.logger.record("task/lift_rate", float(np.mean(self.succ)))
            self.logger.record("task/grasp_rate", float(np.mean(self.grasp)))
            self.logger.record("task/detect_rate", float(np.mean(self.detect)))
            self.logger.record("task/yaw_err_deg", float(np.nanmean(self.yaw_err)))
        for k, v in self.comp.items():
            if v:
                self.logger.record(f"reward/{k}", float(np.mean(v)))
        return True


class SaveVecNormalize(BaseCallback):
    """Snapshot VecNormalize stats periodically, not only at clean exit.

    EvalCallback writes best_model.zip continuously, but the matching obs/reward
    stats were saved once, in _run, AFTER model.learn returned. So any PPO run
    that was killed left a best_model trained on normalized obs with no way to
    reproduce the normalization -- deploy.py/diag_lift then feed it raw obs and
    it scores ~0. runs/Y_ppo_bigbatch (killed at 7.15M/10M) is exactly this: its
    best_model is unrecoverable because vecnormalize.pkl was never written.
    Saving on the checkpoint cadence keeps an interrupted run usable.
    """

    def __init__(self, venv, out: str, freq: int):
        super().__init__()
        self.venv = venv
        self.path = os.path.join(out, "vecnormalize.pkl")
        self.freq = max(1, freq)

    def _on_step(self) -> bool:
        if self.n_calls % self.freq == 0:
            self.venv.save(self.path)
        return True


class SaveBestVecNormalize(BaseCallback):
    """Snapshot VecNormalize stats PAIRED with best_model.zip.

    EvalCallback rewrites best_model.zip whenever the eval mean improves, but the
    only vecnormalize.pkl kept is SaveVecNormalize's periodic one / the one written
    at exit -- i.e. the stats at the END of the run. For a PPO run that PEAKS EARLY
    then DECAYS (warm starts do exactly this -- runs/BF peaked 0.60 @ 180k, ended
    ~0.1), those end-of-run stats are the WRONG normalization for the early
    best_model, and deploy.py/verify then feed the best policy mis-scaled obs and
    under-score it. Passed as EvalCallback(callback_on_new_best=...), this fires the
    instant best_model is (re)written, so best_vecnormalize.pkl always matches it.
    Loaders prefer best_vecnormalize.pkl when loading best_model."""

    def __init__(self, venv, out: str):
        super().__init__()
        self.venv = venv
        self.path = os.path.join(out, "best_vecnormalize.pkl")

    def _on_step(self) -> bool:
        self.venv.save(self.path)
        return True


class EntropyAnneal(BaseCallback):
    """Linear entropy decay to a NONZERO floor, then hold.

    nexus's third decisive finding. The floor is the whole point: a coefficient
    that decays to ~0 lets the policy settle into the reaching local optimum and
    never leave, which is exactly the 'grasp and park' behaviour §6 diagnosed
    from the reward side. Annealing completes at 50% of the run so the back half
    trains at a constant, still-nonzero coefficient.
    """

    def __init__(self, start: float, final: float, total: int, frac: float = 0.5,
                 end_step: int | None = None):
        super().__init__()
        self.start, self.final = start, final
        # Anneal horizon is decoupled from `total` when end_step is given: under
        # the floor_clamp the early reward is sparse, so a coefficient that stays
        # near `start` for 50% of a 5M run (2.5M steps) overwhelms the reward and
        # log_std runs away (std 1->11, grasp flat 0). A short horizon (~250k,
        # what the working smoke used) lets entropy drop before that happens.
        self.end_step = max(1, int(end_step if end_step is not None
                                   else total * frac))

    def _on_step(self) -> bool:
        f = min(1.0, self.num_timesteps / self.end_step)
        self.model.ent_coef = self.start + f * (self.final - self.start)
        if self.n_calls % 2000 == 0:
            self.logger.record("train/ent_coef_sched", self.model.ent_coef)
        return True


class LiftHeightAnneal(BaseCallback):
    """Curriculum: linearly raise the lift success bar from `start` to `final`
    over `end_step` steps, then hold. A grasp-only warm start already lifts a few
    mm before the grip slips; starting the bar there and raising it lets the
    policy lock in a stable grasp-and-hold at each height before the next. Pushed
    to every subproc env via env_method('set_lift_height'). Eval env stays at the
    final height so eval always measures the TRUE task."""

    def __init__(self, start: float, final: float, end_step: int):
        super().__init__()
        self.start, self.final = start, final
        self.end_step = max(1, int(end_step))
        self._last = None

    def _on_step(self) -> bool:
        f = min(1.0, self.num_timesteps / self.end_step)
        h = self.start + f * (self.final - self.start)
        # Push at most ~every 2000 steps (env_method is a cross-process round-trip).
        if self._last is None or abs(h - self._last) > 1e-4:
            self.training_env.env_method("set_lift_height", h)
            self._last = h
        if self.n_calls % 2000 == 0:
            self.logger.record("train/lift_height_sched", h)
        return True


class LiftHeightGated(BaseCallback):
    """SUCCESS-GATED lift-height curriculum (the CC9 §11 fix).

    The step-based LiftHeightAnneal above raises the bar on a clock, so it
    outruns a policy that has not yet mastered the current height -- exactly the
    failure BN hit (curriculum advanced on step count, the policy flailed and
    dropped the cube). This raises the bar only when the policy is actually
    SUCCEEDING at the current one.

    Tracks episode `is_success` (grasp AND cube above the CURRENT bar, held
    success_hold_steps) over a rolling window, same source as TaskLogger. When
    the window holds >= min_eps episodes and their success rate >= thresh, the
    bar steps up by `step` toward `final` and the window resets. Starting the bar
    low (~5mm, which a fresh policy reaches the instant it grasps) means early
    training is effectively "learn to grasp"; the bar then climbs as the grip
    proves stable at each height. Pushed to every subproc env via
    env_method('set_lift_height'); the eval env is left at `final` so best_model
    is always selected on the TRUE task.
    """

    def __init__(self, start: float, final: float, step: float = 0.0075,
                 thresh: float = 0.5, min_eps: int = 150):
        super().__init__()
        self.bar = float(start)
        self.final = float(final)
        self.step = float(step)
        self.thresh = float(thresh)
        self.min_eps = int(min_eps)
        self.window: deque = deque(maxlen=max(min_eps * 3, min_eps))
        self._pushed = False

    def _on_step(self) -> bool:
        if not self._pushed:                      # set the initial bar once
            self.training_env.env_method("set_lift_height", self.bar)
            self._pushed = True
        for i, done in enumerate(self.locals["dones"]):
            if done:
                self.window.append(self.locals["infos"][i].get("is_success", 0.0))
        if (self.bar < self.final - 1e-6 and len(self.window) >= self.min_eps
                and float(np.mean(self.window)) >= self.thresh):
            self.bar = min(self.final, self.bar + self.step)
            self.training_env.env_method("set_lift_height", self.bar)
            self.window.clear()
            print(f"[lift-gate] mastered -> bar raised to {self.bar:.4f} m "
                  f"at {self.num_timesteps} steps", flush=True)
        if self.n_calls % 2000 == 0:
            self.logger.record("train/lift_bar", self.bar)
            if self.window:
                self.logger.record("train/lift_bar_succ", float(np.mean(self.window)))
        return True


class AlignFloorAnneal(BaseCallback):
    """Linearly tighten RewardConfig.align_floor from `start` to `final` between
    `frac_start` and `frac_end` of the run.

    align_floor multiplies the reach potential, so a LOW value early starves the
    gradient that pulls the arm to the cube (the train_sac.py align-floor note:
    a policy will 'earn the alignment half by rotating the wrist while never
    approaching'). So this holds `start` (a safe 0.5, which BQ learned to grasp
    under) until the approach/grasp are established (~40% of the run), then
    tightens to `final` (~0.3) to square the grasp onto a face. Pushed to every
    subproc env via env_method('set_align_floor'); the eval env is pinned at
    `final` so best_model reflects the squared-up target."""

    def __init__(self, start: float, final: float, total: int,
                 frac_start: float = 0.4, frac_end: float = 0.8):
        super().__init__()
        self.start, self.final = float(start), float(final)
        self.s0 = max(1, int(total * frac_start))
        self.s1 = max(self.s0 + 1, int(total * frac_end))
        self._last = None

    def _on_step(self) -> bool:
        f = min(1.0, max(0.0, (self.num_timesteps - self.s0) / (self.s1 - self.s0)))
        val = self.start + f * (self.final - self.start)
        if self._last is None or abs(val - self._last) > 1e-4:
            self.training_env.env_method("set_align_floor", val)
            self._last = val
        if self.n_calls % 2000 == 0:
            self.logger.record("train/align_floor_sched", val)
        return True


def prefill(model, venv, n_steps: int):
    """Fill the replay buffer with the LOADED ACTOR's own rollouts.

    SB3's `learning_starts` does NOT do this. Verified in
    off_policy_algorithm._sample_action: while `num_timesteps < learning_starts`
    it takes `action_space.sample()` -- UNIFORM RANDOM actions -- and only then
    starts using the policy. So every warm-start here (M 10k, N 60k, T 60k) threw
    the loaded policy away for the whole warm-up and filled the buffer with
    flailing. The knob documented as "let the buffer hold new-plant data before
    the critic moves" was holding random new-plant data.

    For an actor-only transplant that is fatal: the point is to refit the critic
    on what the GOOD actor actually does. So collect that explicitly, then run
    with learning_starts=0.
    """
    obs = venv.reset()
    n_envs = venv.num_envs
    for _ in range(max(0, n_steps) // n_envs):
        actions, _ = model.predict(obs, deterministic=False)
        new_obs, rewards, dones, infos = venv.step(actions)
        # VecEnv auto-resets, so `new_obs` on a done step is already the NEXT
        # episode's first frame. Storing that as the transition's successor
        # teaches the critic that finishing teleports you to a fresh episode.
        real_next = new_obs.copy()
        for i, d in enumerate(dones):
            if d and infos[i].get("terminal_observation") is not None:
                real_next[i] = infos[i]["terminal_observation"]
        model.replay_buffer.add(obs, real_next, actions, rewards, dones, infos)
        obs = new_obs
    print(f"  prefilled replay buffer with {model.replay_buffer.size()} "
          f"on-policy transitions from the loaded actor", flush=True)


def _run(model, a, out, venv, eval_venv, extra=()):
    """Shared callback set + save. Identical for both algorithms so the two are
    measured the same way."""
    from stable_baselines3.common.vec_env import VecNormalize
    ckpt_freq = max(1, 50_000 // a.envs)
    # Pair the obs stats with best_model so a mid-run best is deployable with the
    # SAME normalization it was evaluated under (see SaveBestVecNormalize).
    on_best = (SaveBestVecNormalize(venv, out)
               if isinstance(venv, VecNormalize) else None)
    callbacks = [
        TaskLogger(),
        CheckpointCallback(ckpt_freq, out, name_prefix=a.algo),
        # 40 eval episodes, not 20: best_model selection was noisy enough that a
        # 20-ep spike (BF's 0.60) did not hold up on 60-ep verify. More episodes
        # per eval make the SELECTED checkpoint the genuinely best one.
        EvalCallback(eval_venv, best_model_save_path=out,
                     log_path=out, eval_freq=max(1, a.eval_freq // a.envs),
                     n_eval_episodes=40, deterministic=True, render=False,
                     callback_on_new_best=on_best),
        *extra,
    ]
    # Keep normalization stats recoverable if the run is killed (see class doc).
    if isinstance(venv, VecNormalize):
        callbacks.append(SaveVecNormalize(venv, out, ckpt_freq))
    model.learn(a.steps, callback=callbacks)
    model.save(os.path.join(out, "final"))
    # Without these stats the saved policy is unusable: it was trained on
    # normalized observations and deploy.py would feed it raw ones.
    if isinstance(venv, VecNormalize):
        venv.save(os.path.join(out, "vecnormalize.pkl"))
    venv.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="easy", choices=STAGES)
    p.add_argument("--steps", type=int, default=300_000)
    # Throughput here is bound by MuJoCo physics in the worker processes, NOT by
    # the GPU: the policy is a 512x512x256 MLP, which leaves an RTX PRO 6000 at
    # ~39% utilisation and 1.4 GB of 98 GB. Scale this with cores, not with the
    # card. 12 envs gave 349 fps on a 24-core box.
    p.add_argument("--envs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=512,
                   help="SAC minibatch. Raising this is the one knob that does "
                        "load the GPU, but it changes learning dynamics -- do "
                        "not combine it with an --envs change you want to read.")
    p.add_argument("--init", default=None, help="checkpoint to warm-start from")
    # "auto" tunes ent_coef against target_entropy = -action_dim = -6. Measured
    # across easy/easy2/easy3, that curve is IDENTICAL run to run -- 0.637 at
    # 11.5k, 0.064 at 19k, 0.0014 at 33k -- because SAC's entropy loss depends
    # only on the actor's log-prob, not on the reward. So it collapses on
    # schedule regardless of any reward or plant change, and by ~60k the policy
    # is effectively deterministic for the rest of the run. Pin this to a
    # constant (e.g. 0.05) to hold exploration open long enough for grasping to
    # be discovered.
    # 1.0 disables the face-alignment term entirely (align == 1 everywhere).
    # Lower = harsher penalty for a diagonal approach. NOTE it multiplies the
    # reach potential, so it also scales the reaching GRADIENT -- at 0.5 a
    # misaligned policy gets half the signal that pulls it toward the cube, and
    # `easy3` showed it will happily earn the alignment half by rotating the
    # wrist while never approaching. Treat values below ~0.8 with suspicion.
    p.add_argument("--align-floor", type=float, default=None,
                   help="override RewardConfig.align_floor (1.0 = off)")
    p.add_argument("--deploy-limits", action="store_true",
                   help="clamp training to so101_calib.deploy_joint_limits()")
    p.add_argument("--self-collision-penalty", type=float, default=None,
                   help="override RewardConfig.self_collision_penalty (e.g. 1.0)")
    p.add_argument("--cube-obs-noise", type=float, default=None,
                   help="per-episode cube-position error the policy observes "
                        "(metres std, e.g. 0.02). Robustness to real ArUco "
                        "localization error; applies at every stage.")
    p.add_argument("--joint-offset", type=float, default=None, metavar="RAD",
                   help="latched per-episode joint calibration offset, max abs rad "
                        "per arm joint (e.g. 0.12 ~ 7deg). Robustness to a "
                        "miscalibrated servo zero -- the arm_wrist -6.2deg deploy "
                        "residual BE could not tolerate. Applies at every stage.")
    p.add_argument("--grasp-only", action="store_true",
                   help="terminal success = a firm grasp held success_hold_steps "
                        "(lift term dropped). Trains a grasp policy directly "
                        "instead of cherry-picking a grasp checkpoint from the "
                        "lift reward. Pair with --floor-clamp.")
    p.add_argument("--floor-clamp", action="store_true",
                   help="clamp the commanded target every step to the deploy "
                        "guard (no self-collision, no table plunge), so the "
                        "learned grasp is hardware-feasible instead of relying on "
                        "sim contact to arrest below-table commands.")
    p.add_argument("--base-riser", type=float, default=0.0, metavar="M",
                   help="height (m) the arm base is mounted above the table (real "
                        "rig ~0.015). Lowers the sim table + cube spawn to match, "
                        "so the policy trains in-distribution for the raised base. "
                        "0 = flush (scene default). See TaskConfig.base_riser_m.")
    p.add_argument("--zero-load", action="store_true",
                   help="feed the load obs channel as zeros (matches deploy's "
                        "zero-load default; removes the sim2real load OOD).")
    p.add_argument("--max-delta", type=float, default=None, metavar="RAD",
                   help="per-step per-joint action scale (TaskConfig.max_delta_rad, "
                        "default 0.08). Set 0.03 to train at the deploy action scale "
                        "so there is no throttle mismatch.")
    p.add_argument("--spawn-radius", type=float, nargs=2, default=None,
                   metavar=("LO", "HI"), help="cube spawn annulus radius range (m). "
                        "Default (0.195, 0.255); widen modestly -- it is clamped to "
                        "what the wrist camera sees at home (see module note).")
    p.add_argument("--ent-coef", default="auto",
                   help='SAC entropy coefficient: "auto" (default) or a float '
                        'to pin it, e.g. 0.05')
    p.add_argument("--reset-ent", type=float, default=None, metavar="VALUE",
                   help="re-seed the entropy coefficient after --init. MOSTLY "
                        "USELESS with the default auto tuner -- use --ent-coef "
                        "to pin instead. See the note at the implementation.")
    # Both of these exist because of a MEASURED warm-start failure, 2026-08-07.
    # `mid` warm-started from K_liftfix_fresh (which scores 16/40 grasp, 6/40
    # lift ZERO-SHOT under mid's own DR) fell to 0.020/0.000 and stayed there for
    # 178k steps -- far below its own starting point. The critic is the problem:
    # Q was fitted to `easy`'s dynamics, `mid` changes them, and the defaults
    # apply gradient_steps=envs=12 updates per env step against those wrong
    # values after only learning_starts=10k (~830 steps per worker) of new-plant
    # data. Both knobs slow that down; raise learning_starts and lower
    # gradient_steps whenever --init crosses a plant change.
    p.add_argument("--gradient-steps", type=int, default=None,
                   help="SAC updates per env step (default: --envs). Lower this "
                        "when warm-starting across a plant change.")
    p.add_argument("--learning-starts", type=int, default=10_000,
                   help="env steps collected before the first gradient update. "
                        "Raise when warm-starting across a plant change so the "
                        "buffer holds new-plant data before the critic moves.")
    # Delay curriculum. Action delay is PLANT, not randomization (it sits above
    # the `if not d.enabled: return` gate in _randomize), so it is present in
    # every stage including `easy`. But a fresh run cannot acquire latency
    # tolerance from scratch: at (2,3) a 500k `easy` run reached 0.005 grasp /
    # 0.000 lift, and at the corrected (1,2) it reached 0.010 / 0.010 by 305k
    # where the zero-delay run was at 0.480 / 0.425. Use this to step the delay
    # up across warm starts -- (0,0) -> (1,1) -> (1,2) -- with the same reward
    # and everything else fixed, so only the plant moves.
    p.add_argument("--action-delay", type=int, nargs=2, default=None,
                   metavar=("LO", "HI"),
                   help="override cfg.dr.action_delay_steps, in 20 Hz control "
                        "steps. Applied to the eval env too. Measured value is "
                        "(1, 2) = 50-100 ms; (0, 0) is a robot that does not "
                        "exist and is for curriculum bootstrapping ONLY.")
    p.add_argument("--backlash-scale", type=float, nargs=2, default=None,
                   metavar=("LO", "HI"),
                   help="override cfg.dr.backlash_scale (randomised multiplier on "
                        "the MEASURED per-joint backlash). Applied to the eval env "
                        "too. The measured base slop is under-modelled vs hardware "
                        "(the ~1.5cm lateral grasp miss), so widen e.g. (0.8, 2.5) "
                        "to train decisive centring that overcomes the deadband.")
    p.add_argument("--dr-ablate", choices=sorted(DR_ABLATIONS), default="none",
                   help="revert one DR component to its measured/fixed value "
                        "for the whole run. Training env only -- eval is "
                        "already DR-off, so mutating it would change nothing "
                        "and would make the arms incomparable.")
    # ---------------------------------------------------------------- algorithm
    # SAC was never actually chosen here -- this file has been train_sac.py from
    # the start and no rationale was ever written down. It is defensible: MuJoCo
    # on CPU caps us near 750 env-steps/s while gradient steps are nearly free,
    # so replaying each transition ~12x is the right trade, and a replay buffer
    # keeps rare successes alive under a near-sparse reward.
    #
    # But it owns the failure we are stuck on. Warm-starting into `mid` collapses
    # every time (M, N, T), and the training-time DR sweep showed EVERY arm
    # decays -- including `all_off`, which has randomization switched off
    # entirely. No DR component causes it. What remains is the off-policy
    # mechanism itself: the buffer and critic still encode the OLD plant, the
    # critic bootstraps confident wrong Q-values, and the actor optimises against
    # them. PPO has no buffer and no bootstrapped critic, so it cannot fail this
    # way -- which makes a PPO run a direct test of that hypothesis, not just a
    # second opinion.
    #
    # Defaults below follow so101-nexus/examples/ppo_warp.py, which reaches 0.97
    # success on the same arm and task across 4 seeds. Two caveats on borrowing
    # from it: (a) it runs GPU-batched Warp at 1024 envs for 30M steps, ~60x our
    # sample budget, so expect to need far more than SAC's 500k; (b) its Warp
    # envs have NO physics DR and NO action delay, so its 0.97 is a zero-latency
    # number and is not comparable to anything measured here.
    p.add_argument("--algo", choices=("sac", "ppo"), default="sac")
    p.add_argument("--n-steps", type=int, default=512,
                   help="PPO rollout length per env. batch = n_steps * envs.")
    p.add_argument("--n-epochs", type=int, default=10,
                   help="PPO passes per rollout (nexus: 10 -- the larger update "
                        "budget is what turns early grasp discoveries into "
                        "stable lift policies)")
    p.add_argument("--n-minibatches", type=int, default=32,
                   help="PPO minibatches per epoch (nexus: 32)")
    # nexus's third decisive finding: a strong entropy warm-start with a NONZERO
    # floor. The floor is the point -- it keeps exploration alive late so the
    # policy can escape the reaching local optimum. Note this cuts against §8's
    # "exploration was never the bottleneck", which was measured under SAC's auto
    # tuner (it collapses to ~0.0003 by 60k regardless of reward). That finding
    # may simply not transfer to PPO.
    p.add_argument("--ent-start", type=float, default=0.03,
                   help="PPO entropy coef at step 0")
    p.add_argument("--ent-final", type=float, default=0.005,
                   help="PPO entropy coef floor, held for the rest of the run")
    p.add_argument("--ent-anneal-steps", type=int, default=None,
                   help="steps over which ent-start->ent-final anneals "
                        "(default: 50%% of --steps). Set small (~250000) under "
                        "--floor-clamp so entropy drops before log_std runs away.")
    p.add_argument("--reset-log-std", type=float, default=None, metavar="LOGSTD",
                   help="after --init, overwrite the policy log_std (PPO). The "
                        "grasp-only source is ~2.3 (std ~10 = random bang-bang); "
                        "reset low (e.g. -1.5 -> std 0.22) so warm-start exploration "
                        "is directed and grasp-preserving, which the lift needs.")
    p.add_argument("--lift-height-start", type=float, default=None, metavar="M",
                   help="lift-height CURRICULUM: start the success bar here and "
                        "anneal to TaskConfig.lift_height (0.08). ~0.005 works "
                        "(the grasp-only warm start already lifts a few mm before "
                        "the grip slips). None = off (fixed lift_height).")
    p.add_argument("--lift-height-anneal-steps", type=int, default=None,
                   metavar="N", help="steps over which the lift-height curriculum "
                                     "ramps (default: 60%% of --steps).")
    # SUCCESS-GATED lift curriculum (CC9 §11): raise the bar on mastery, not on a
    # clock. Prefer this over --lift-height-anneal-steps for a from-scratch lift.
    p.add_argument("--lift-gated", action="store_true",
                   help="success-gated lift-height curriculum: start the bar at "
                        "--lift-height-start and raise it by --lift-gate-step only "
                        "when the rolling success over >=--lift-gate-min-eps "
                        "episodes clears --lift-gate-thresh, up to "
                        "TaskConfig.lift_height. Overrides the step-based anneal.")
    p.add_argument("--lift-gate-thresh", type=float, default=0.5,
                   help="rolling success rate that promotes the lift bar")
    p.add_argument("--lift-gate-step", type=float, default=0.0075, metavar="M",
                   help="metres the lift bar rises per promotion")
    p.add_argument("--lift-gate-min-eps", type=int, default=150,
                   help="episodes required in the window before a promotion")
    p.add_argument("--align-anneal", type=float, nargs=2, default=None,
                   metavar=("START", "FINAL"),
                   help="tighten RewardConfig.align_floor from START to FINAL over "
                        "the run (e.g. 0.5 0.3) to square the grasp onto a cube "
                        "FACE and remove the deploy --align-before-close stopgap. "
                        "Eval env is pinned at FINAL.")
    p.add_argument("--align-anneal-frac", type=float, nargs=2, default=(0.4, 0.8),
                   metavar=("FSTART", "FEND"),
                   help="fractions of --steps over which --align-anneal ramps "
                        "(default 0.4 0.8: hold START until the grasp is "
                        "established, then tighten).")
    p.add_argument("--no-vecnormalize", action="store_true",
                   help="disable obs/reward normalization for PPO. On by "
                        "default because PPO is far more sensitive to input "
                        "scale than SAC; the stats are saved next to the model "
                        "and deploy.py MUST load them or the policy sees "
                        "differently-scaled observations than it trained on.")
    # There has never been a --seed here, which is why essentially every verdict
    # in this project rests on a single run -- the §7 failure mode, structurally
    # baked into the tooling. nexus quotes 0.97/0.985/0.965/0.97 across 4 seeds;
    # we have been comparing single runs differing by less than that spread.
    p.add_argument("--seed", type=int, default=None)
    # THE fix for the `mid` collapse, if the diagnosis is right. M/N/T all warm-
    # started the WHOLE agent -- actor, critic and (implicitly) a critic fitted to
    # `easy`'s dynamics. The training-time DR sweep ruled out every randomization
    # component: even `all_off`, with DR disabled entirely and a NARROWER backlash
    # band than `easy`, decayed 0.30 -> 0.155. What is left is off-policy
    # staleness -- a critic confidently predicting the old plant's returns, with
    # the actor optimising against those wrong values.
    #
    # --init-actor-only keeps the trained ACTOR and throws the critic away, so the
    # critic refits from scratch on new-plant data. Pair it with a large
    # --learning-starts: the good actor fills the buffer with real trajectories
    # BEFORE the fresh (random) critic starts moving the actor, otherwise the
    # first gradients are garbage and destroy exactly what we imported.
    p.add_argument("--init-actor-only", action="store_true",
                   help="with --init: load the actor, reinitialise the critic")
    # `easy` sets action_delta_penalty=0.0; `mid` and `full` leave it at 0.002.
    # So the REWARD CHANGES at the easy->mid boundary, which is exactly the case
    # CC2 §13 measured as harmful and forbade warm-starting across. Observed in
    # runs/Z_mid_actoronly: -0.00379/step = -0.61 per 160-step episode, against a
    # total shaped budget of 1.0. A policy that learned to grasp with zero
    # smoothness cost is handed a bill worth 61% of everything the task pays.
    # This was invisible to sweep_mid_dr.sh because EVERY arm was stage=mid and
    # every arm carried it, including the `all_off` control.
    p.add_argument("--action-delta-penalty", type=float, default=None,
                   help="override RewardConfig.action_delta_penalty. Set 0.0 to "
                        "make `mid`'s reward identical to `easy`'s.")
    p.add_argument("--prefill", type=int, default=0,
                   help="env steps of the LOADED actor's own rollouts to put in "
                        "the replay buffer before learning. Use INSTEAD of "
                        "--learning-starts on a warm start: learning_starts "
                        "takes uniform RANDOM actions (see prefill()).")
    # PPO only. VecNormalize(norm_reward=True) divides rewards by a running std
    # of the RETURN, which is dominated by the dense telescoping shaping. The
    # completion bonus is a single large spike on one step of one episode in
    # however many, so return-normalization can scale precisely the signal that
    # distinguishes lifting (+0.942) from holding (+0.190) down toward the noise.
    # SAC never had this because it does not normalize rewards at all -- which
    # makes it a live candidate for why PPO grasps beautifully and never lifts.
    p.add_argument("--no-norm-reward", action="store_true",
                   help="keep obs normalization but leave rewards RAW")
    p.add_argument("--out", default=None)
    p.add_argument("--eval-freq", type=int, default=20_000,
                   help="env steps between deterministic evaluations")
    p.add_argument("--lr", type=float, default=3e-4,
                   help="learning rate. Lower it (e.g. 1e-4) for a GENTLE "
                        "fine-tune from a warm start: the mid/DR collapse is "
                        "driven by aggressive updates against a critic that the "
                        "changed plant has made wrong, and a smaller step is the "
                        "direct lever on that -- untried before 2026-08-19.")
    # Every eval in this project graded on the NOMINAL plant (DR off), so a policy
    # trained WITH DR was always scored on S1's home turf and best_model captured
    # nominal peak, not robustness. With --eval-dr the held-out eval keeps the
    # stage's DR on, so best_model is selected for DR robustness. See CC4 §3.
    p.add_argument("--eval-dr", action="store_true",
                   help="keep the stage's DR ON in the eval env (default: off). "
                        "Selects best_model for robustness, not nominal peak.")
    a = p.parse_args()

    out = a.out or f"runs/{a.stage}"
    os.makedirs(out, exist_ok=True)
    cfg = make_cfg(a.stage)
    if a.align_floor is not None:
        cfg.reward.align_floor = a.align_floor
    if a.align_anneal is not None:
        cfg.reward.align_floor = a.align_anneal[0]   # AlignFloorAnneal tightens it
    if a.action_delay is not None:
        cfg.dr.action_delay_steps = tuple(a.action_delay)
    if a.backlash_scale is not None:
        cfg.dr.backlash_scale = tuple(a.backlash_scale)
    if a.action_delta_penalty is not None:
        cfg.reward.action_delta_penalty = a.action_delta_penalty
    if a.deploy_limits:
        cfg.use_deploy_limits = True
    if a.self_collision_penalty is not None:
        cfg.reward.self_collision_penalty = a.self_collision_penalty
    if a.cube_obs_noise is not None:
        cfg.cube_obs_noise_m = a.cube_obs_noise
    if a.joint_offset is not None:
        cfg.dr.joint_offset_rad = a.joint_offset
    if a.floor_clamp:
        cfg.floor_clamp = True
    if a.grasp_only:
        cfg.grasp_only = True
    if a.base_riser:
        cfg.base_riser_m = a.base_riser
    if a.zero_load:
        cfg.zero_load = True
    if a.max_delta is not None:
        cfg.max_delta_rad = a.max_delta
    if a.spawn_radius is not None:
        cfg.spawn_radius = tuple(a.spawn_radius)
    DR_ABLATIONS[a.dr_ablate](cfg.dr)
    print(f"[cfg] stage={a.stage} dr_ablate={a.dr_ablate} "
          f"delay={cfg.dr.action_delay_steps} align_floor={cfg.reward.align_floor} "
          f"deploy_limits={cfg.use_deploy_limits} "
          f"self_collision_penalty={cfg.reward.self_collision_penalty} "
          f"cube_obs_noise_m={cfg.cube_obs_noise_m} "
          f"floor_clamp={cfg.floor_clamp} grasp_only={cfg.grasp_only} "
          f"base_riser_m={cfg.base_riser_m} "
          f"zero_load={cfg.zero_load} max_delta_rad={cfg.max_delta_rad} "
          f"spawn_radius={cfg.spawn_radius} "
          f"joint_offset_rad={cfg.dr.joint_offset_rad} "
          f"backlash_scale={cfg.dr.backlash_scale} "
          f"action_delta_penalty={cfg.reward.action_delta_penalty}",
          flush=True)

    venv = VecMonitor(SubprocVecEnv([lambda: SO101LiftEnv(cfg) for _ in range(a.envs)]),
                      os.path.join(out, "monitor"))
    # Held out from training: fixed seeds, no DR, so the number moves only when
    # the policy does.
    eval_cfg = make_cfg(a.stage)
    if a.align_floor is not None:
        eval_cfg.reward.align_floor = a.align_floor
    if a.align_anneal is not None:
        eval_cfg.reward.align_floor = a.align_anneal[1]  # eval on the tight target
    if a.action_delta_penalty is not None:
        eval_cfg.reward.action_delta_penalty = a.action_delta_penalty
    if a.deploy_limits:
        eval_cfg.use_deploy_limits = True
    if a.self_collision_penalty is not None:
        eval_cfg.reward.self_collision_penalty = a.self_collision_penalty
    if a.cube_obs_noise is not None:
        eval_cfg.cube_obs_noise_m = a.cube_obs_noise
    if a.joint_offset is not None:
        eval_cfg.dr.joint_offset_rad = a.joint_offset
    if a.floor_clamp:
        eval_cfg.floor_clamp = True
    if a.grasp_only:
        eval_cfg.grasp_only = True
    if a.base_riser:
        eval_cfg.base_riser_m = a.base_riser
    if a.zero_load:
        eval_cfg.zero_load = True
    if a.max_delta is not None:
        eval_cfg.max_delta_rad = a.max_delta
    if a.spawn_radius is not None:
        eval_cfg.spawn_radius = tuple(a.spawn_radius)
    if not a.eval_dr:
        eval_cfg.dr = DRConfig(enabled=False)
    # Must come AFTER the DRConfig() rebuild above, which would otherwise reset
    # the delay to the (1,2) default and score the policy on a plant it is not
    # being trained on.
    if a.action_delay is not None:
        eval_cfg.dr.action_delay_steps = tuple(a.action_delay)
    if a.backlash_scale is not None and a.eval_dr:
        eval_cfg.dr.backlash_scale = tuple(a.backlash_scale)
    print(f"[eval] DR {'ON (robustness selection)' if a.eval_dr else 'off (nominal)'}",
          flush=True)
    eval_venv = VecMonitor(SubprocVecEnv([lambda: SO101LiftEnv(eval_cfg) for _ in range(4)]))

    if a.algo == "ppo":
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize
        if not a.no_vecnormalize:
            # PPO is much more sensitive to input scale than SAC, and nexus
            # normalizes both obs and returns. eval_venv must NOT update its own
            # statistics or normalize reward -- it is the held-out number, and
            # EvalCallback syncs the training env's stats onto it each eval.
            venv = VecNormalize(venv, norm_obs=True,
                                norm_reward=not a.no_norm_reward,
                                clip_obs=10.0, gamma=0.98)
            eval_venv = VecNormalize(eval_venv, norm_obs=True, norm_reward=False,
                                     clip_obs=10.0, gamma=0.98, training=False)
        rollout = a.n_steps * a.envs
        if rollout % a.n_minibatches:
            raise SystemExit(f"n_steps*envs ({rollout}) must divide by "
                             f"n_minibatches ({a.n_minibatches})")
        model = PPO(
            policy="MlpPolicy", env=venv, verbose=1,
            learning_rate=a.lr, n_steps=a.n_steps,
            batch_size=rollout // a.n_minibatches, n_epochs=a.n_epochs,
            gamma=0.98, gae_lambda=0.95, clip_range=0.2, max_grad_norm=0.5,
            ent_coef=a.ent_start, seed=a.seed,
            # nexus runs with no target-KL early stop: the point of the large
            # update budget is to let big updates through.
            target_kl=None,
            policy_kwargs=dict(net_arch=dict(pi=[512, 512, 256],
                                             vf=[512, 512, 256])),
            tensorboard_log=os.path.join(out, "tb"),
        )
        if a.init:
            # PPO->PPO warm start. The old blanket refusal here was about SAC
            # checkpoints (off-policy critic + buffer PPO cannot use); a PPO
            # checkpoint is a straight actor+critic transplant. Used to seed a
            # constrained grasp_only run from a STRONG grasper (V_ppo_easy24, 0.845
            # grasp) instead of relearning grasping from scratch. Also carry the
            # source obs-normalization stats, or the loaded policy sees wrongly
            # scaled inputs until the fresh venv re-accumulates them.
            from stable_baselines3.common.vec_env import VecNormalize
            try:
                model.set_parameters(a.init, exact_match=True, device="cpu")
            except Exception as e:
                raise SystemExit(f"--init {a.init}: not a compatible PPO checkpoint "
                                 f"(same net_arch required). {e}")
            src_vn = os.path.join(os.path.dirname(a.init), "vecnormalize.pkl")
            if isinstance(venv, VecNormalize) and os.path.exists(src_vn):
                import pickle
                with open(src_vn, "rb") as f:
                    vn0 = pickle.load(f)
                venv.obs_rms = vn0.obs_rms
                print(f"[ppo] warm-start {a.init} + obs stats {src_vn}", flush=True)
            else:
                print(f"[ppo] warm-start {a.init} (no source vecnormalize.pkl found)",
                      flush=True)
            if a.reset_log_std is not None:
                # The grasp-only source sits at log_std ~2.3 (std ~10): with actions
                # clipped to [-1,1] that is near-random bang-bang exploration, which
                # instantly drops a gripped cube so a LIFT is never sustained in
                # rollouts. Reset log_std low for directed, grasp-preserving local
                # exploration around the good grasp mean (the lift needs it).
                import torch
                with torch.no_grad():
                    model.policy.log_std.fill_(float(a.reset_log_std))
                print(f"[ppo] reset log_std -> {a.reset_log_std} "
                      f"(std {np.exp(a.reset_log_std):.3f})", flush=True)
        anneal = a.ent_anneal_steps if a.ent_anneal_steps is not None else int(a.steps * 0.5)
        print(f"[ppo] rollout={rollout} minibatch={rollout // a.n_minibatches} "
              f"epochs={a.n_epochs} ent {a.ent_start}->{a.ent_final} over {anneal} "
              f"vecnorm={not a.no_vecnormalize}", flush=True)
        ppo_extra = [EntropyAnneal(a.ent_start, a.ent_final, a.steps,
                                   end_step=a.ent_anneal_steps)]
        if a.lift_gated:
            start = a.lift_height_start if a.lift_height_start is not None else 0.005
            ppo_extra.append(LiftHeightGated(
                start, cfg.lift_height, step=a.lift_gate_step,
                thresh=a.lift_gate_thresh, min_eps=a.lift_gate_min_eps))
            print(f"[ppo] SUCCESS-GATED lift curriculum {start}->{cfg.lift_height} "
                  f"(+{a.lift_gate_step}/promote at succ>={a.lift_gate_thresh} over "
                  f">={a.lift_gate_min_eps} eps)", flush=True)
        elif a.lift_height_start is not None:
            end = a.lift_height_anneal_steps or int(a.steps * 0.6)
            ppo_extra.append(LiftHeightAnneal(a.lift_height_start,
                                              cfg.lift_height, end))
            print(f"[ppo] lift-height curriculum {a.lift_height_start}->"
                  f"{cfg.lift_height} over {end} steps", flush=True)
        if a.align_anneal is not None:
            fs, fe = a.align_anneal_frac
            ppo_extra.append(AlignFloorAnneal(a.align_anneal[0], a.align_anneal[1],
                                              a.steps, frac_start=fs, frac_end=fe))
            print(f"[ppo] align_floor anneal {a.align_anneal[0]}->{a.align_anneal[1]} "
                  f"over steps {int(a.steps*fs)}..{int(a.steps*fe)} "
                  f"(eval pinned at {a.align_anneal[1]})", flush=True)
        _run(model, a, out, venv, eval_venv, extra=ppo_extra)
        return

    kw = dict(
        policy="MlpPolicy", env=venv, verbose=1,
        learning_rate=a.lr, buffer_size=1_000_000,
        batch_size=a.batch_size, tau=0.005, gamma=0.98,
        train_freq=(1, "step"),
        gradient_steps=(a.gradient_steps if a.gradient_steps is not None
                        else a.envs),
        learning_starts=a.learning_starts,
        ent_coef=(a.ent_coef if a.ent_coef == "auto" else float(a.ent_coef)),
        policy_kwargs=dict(net_arch=[512, 512, 256]), seed=a.seed,
        tensorboard_log=os.path.join(out, "tb"),
    )
    if a.init and a.init_actor_only:
        # Fresh agent (random critic, empty buffer), then transplant ONLY the
        # actor. Built this way round deliberately: constructing fresh and
        # copying in is auditable, whereas loading everything and trying to
        # re-randomise the critic in place has to get critic, critic_target and
        # both optimizers right or it silently keeps the stale values.
        model = SAC(**kw)
        donor = SAC.load(a.init, device=model.device)
        model.actor.load_state_dict(donor.actor.state_dict())
        del donor
        print(f"  ACTOR loaded from {a.init}; critic reinitialised from scratch")
        if a.prefill:
            prefill(model, venv, a.prefill)
    elif a.init:
        # `policy_kwargs` must NOT be passed here. SB3 compares it against what
        # the checkpoint stored and raises if they differ by so much as a
        # defaulted key -- the stored dict carries `use_sde: False` that we never
        # wrote. The architecture comes from the checkpoint anyway, so passing it
        # is redundant as well as fatal. (This is why --init had never run.)
        #
        # `ent_coef` must not be passed as a FLOAT here either, for a different
        # reason. A checkpoint trained under "auto" stores an `ent_coef_optimizer`
        # in its parameter dict. Constructing with a float makes SB3 set that
        # attribute to None, while set_parameters(exact_match=True) still tries to
        # restore into it -- `AttributeError: 'NoneType' object has no attribute
        # 'load_state_dict'`. So always LOAD as "auto", then pin afterwards.
        load_kw = {k: v for k, v in kw.items()
                   if k not in ("policy", "env", "policy_kwargs")}
        pin_ent = None
        if load_kw.get("ent_coef") != "auto":
            pin_ent = float(load_kw["ent_coef"])
            load_kw["ent_coef"] = "auto"
        model = SAC.load(a.init, env=venv, **load_kw)
        if pin_ent is not None:
            # SAC.train() reads `ent_coef_tensor` only when BOTH ent_coef_optimizer
            # and log_ent_coef are None; otherwise it recomputes from log_ent_coef
            # and keeps tuning. All three must be set or the pin silently does
            # nothing and `auto` re-collapses the coefficient exactly as before.
            import torch as th
            model.ent_coef_optimizer = None
            model.log_ent_coef = None
            model.ent_coef_tensor = th.tensor(pin_ent, device=model.device)
            print(f"  entropy coefficient PINNED at {pin_ent} (auto tuning off)")
        if a.reset_ent is not None:
            # SAC.load restores log_ent_coef with the weights. `runs/easy2`
            # finished at ent_coef 0.000385 -- collapsed -- so warm-starting
            # from it produced a policy with no exploration noise at all:
            # ep_rew_mean frozen at -0.303 and grasp_rate DROPPING 0.02 -> 0.01
            # over 46k steps.
            #
            # MEASURED 2026-08-07: this does NOT survive contact with `auto`.
            # Re-seeded to 0.05 on a warm start from F_align085, the tuner drove
            # it back to 0.00059 within 25k steps -- because SAC's entropy loss
            # chases target_entropy = -action_dim from the actor's log-prob
            # alone, and a near-deterministic actor is far from that target, so
            # the gradient crushes the coefficient regardless of what it was set
            # to. Re-seeding under `auto` buys ~20k steps of exploration and
            # nothing more. To actually hold exploration open, PIN it with
            # --ent-coef; that path turns the tuner off entirely.
            #
            # The optimizer must be rebuilt too: Adam's moment estimates are for
            # the old parameter and would fight the new value for thousands of
            # steps.
            import torch as th
            with th.no_grad():
                model.log_ent_coef.fill_(float(np.log(a.reset_ent)))
            model.ent_coef_optimizer = th.optim.Adam(
                [model.log_ent_coef], lr=model.lr_schedule(1))
            print(f"  entropy coefficient re-seeded to {a.reset_ent}")
    else:
        model = SAC(**kw)

    sac_extra = []
    if a.lift_gated:
        start = a.lift_height_start if a.lift_height_start is not None else 0.005
        sac_extra.append(LiftHeightGated(
            start, cfg.lift_height, step=a.lift_gate_step,
            thresh=a.lift_gate_thresh, min_eps=a.lift_gate_min_eps))
        print(f"[sac] SUCCESS-GATED lift curriculum {start}->{cfg.lift_height}",
              flush=True)
    elif a.lift_height_start is not None:
        end = a.lift_height_anneal_steps or int(a.steps * 0.6)
        sac_extra.append(LiftHeightAnneal(a.lift_height_start, cfg.lift_height, end))
        print(f"[sac] lift-height curriculum {a.lift_height_start}->"
              f"{cfg.lift_height} over {end} steps", flush=True)
    if a.align_anneal is not None:
        fs, fe = a.align_anneal_frac
        sac_extra.append(AlignFloorAnneal(a.align_anneal[0], a.align_anneal[1],
                                          a.steps, frac_start=fs, frac_end=fe))
        print(f"[sac] align_floor anneal {a.align_anneal[0]}->{a.align_anneal[1]}",
              flush=True)
    _run(model, a, out, venv, eval_venv, extra=sac_extra)
    eval_venv.close()


if __name__ == "__main__":
    main()
