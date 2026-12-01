"""Training metrics, checkpoint statistics and curricula."""
from __future__ import annotations

import os
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import (
    BaseCallback,
)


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
