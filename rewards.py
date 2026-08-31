"""Reward and grasp primitives, vendored from so101-nexus.

Source of truth is `so101-nexus/src/so101_nexus/rewards.py` and `grasp.py`, which
ship with the sibling `MuJoCoPickLift-v1` environment -- the same task this env
implements. `so101_nexus` is not installed in `.venv`, so these are copied rather
than imported. They are scalar-only here (the nexus originals duck-type across
NumPy and torch for a batched Warp backend we do not have).

Why these shapes and not something simpler -- the failure each one closes:

  * `potential_shaping` is the gamma=1 case of Ng, Harada & Russell (ICML 1999).
    Summed over an episode it telescopes to Phi(final) - Phi(initial), so it is
    bounded regardless of episode length. A raw Phi(s') term instead pays out
    every single step, which is how a policy learns to park in a high-potential
    state and never finish. Every sub-goal that is a strict subset of success's
    completion surface -- reaching, grasping, lifting -- must go through this.

  * `reach_progress` uses tanh, not exp. `exp(-12d)` is ~0.05 at the outer spawn
    radius of 0.25 m, i.e. no usable gradient where episodes actually begin.
    `1 - tanh(5d)` is ~0.15 there.

  * `opposing_normals_ok` is what separates a pinch from a straddle. Bilateral
    contact alone does not: a cube too wide for the jaw is touched by both
    finger sets from the same side while it rests on the table, which reads as
    grasped but bears no load.
"""
from __future__ import annotations

import math

import numpy as np

_EPS = 1e-9


def reach_progress(distance: float, *, scale: float) -> float:
    """Tanh progress in [0, 1]: 1 at distance 0, decaying toward 0."""
    return 1.0 - math.tanh(scale * max(0.0, distance))


def lift_progress(height: float, *, scale: float, grasped: float) -> float:
    """Tanh lift progress in [0, 1], zero unless grasped."""
    return math.tanh(scale * max(0.0, height)) * float(grasped)


def potential_shaping(potential: float, prev_potential: float) -> float:
    """Potential-based shaping delta, Phi(s') - Phi(s)."""
    return potential - prev_potential


def opposing_normals_ok(gripper_normal, jaw_normal, *, threshold: float) -> bool:
    """Whether the two finger sets push the object from opposing sides.

    Both normals must point *into* the object. A pinch has them anti-parallel
    (dot near -1); two fingers on the same face are parallel (dot near +1). The
    test is `dot <= -threshold`, so -1.0 accepts any bilateral contact and 1.0
    demands exact anti-parallelism. A zero vector (no contact) normalises to zero
    and gives a dot of 0, so it is rejected for any positive threshold -- callers
    must still reject an empty side themselves.
    """
    a = np.asarray(gripper_normal, float)
    b = np.asarray(jaw_normal, float)
    a = a / max(float(np.linalg.norm(a)), _EPS)
    b = b / max(float(np.linalg.norm(b)), _EPS)
    return bool(float(a @ b) <= -threshold)
