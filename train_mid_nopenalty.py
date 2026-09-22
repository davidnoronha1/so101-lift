#!/usr/bin/env python3
"""`mid`, but with easy's action_delta_penalty (0.0) instead of mid's default.

WHY: make_cfg("easy") sets cfg.reward.action_delta_penalty = 0.0; make_cfg("mid")
leaves it at the 0.002 default. So the REWARD CHANGES between the two stages --
which is exactly the condition CC2 §13 measured as making warm-starting harmful.
At the observed -0.00379/step over a 160-step episode that penalty costs -0.61,
against a TOTAL task reward budget of 1.0. A policy trained with zero smoothness
cost is warm-started into a reward where 61% of the budget is a new penalty on
the motion it just learned.

This is almost certainly why M, N and T all decayed -- and why the training-time
DR sweep could not find it: EVERY arm was stage=mid, so every arm carried the
penalty, including `all_off`. A sweep over DR components cannot see a term that
is not a DR component.

Smoothness IS a transfer property and belongs in mid/full eventually (see the
note in make_cfg("easy")). It has to be RAMPED, not switched on under a warm
start. This script is the controlled test of that diagnosis.
"""
import sys
import train_sac

_orig = train_sac.make_cfg


def make_cfg(stage):
    cfg = _orig(stage)
    cfg.reward.action_delta_penalty = 0.0
    return cfg


train_sac.make_cfg = make_cfg
if __name__ == "__main__":
    sys.argv[0] = "train_sac.py"
    train_sac.main()
