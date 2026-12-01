"""The policy input layout shared by simulation and hardware."""
import numpy as np


def policy_observation(q, qd, load, ee, cube, yaw, grasp_frac):
    """Pack 30 float32 values in the order expected by the trained checkpoints."""
    return np.concatenate([
        q, qd * 0.1, load, ee, cube, cube - ee,
        [grasp_frac, np.sin(yaw), np.cos(yaw)],
    ]).astype(np.float32)
