"""Pose construction, inversion and the paper SE(2) projection."""

import numpy as np
from scipy.spatial.transform import Rotation as R


def rotation_to_yaw(rotation, degrees=False):
    r = R.from_matrix(rotation)
    return r.as_euler("zyx", degrees=degrees)[0]


def rt2se3(r, t):
    T = np.eye(4)
    T[:3, :3] = r
    T[:3, 3] = t
    return T


def se32se2(se3):
    """
    :param se3: 4x4 matrix
    :return: se2: 4x4 matrix
    """
    yaw = rotation_to_yaw(se3[:3, :3], degrees=True)
    se2 = np.eye(4)
    se2[:3, :3] = R.from_euler("z", yaw, degrees=True).as_matrix()
    se2[:2, 3] = se3[:2, 3]
    return se2


def se3_inv(se3):
    """
    :param se3: 4x4 matrix
    :return: se3_inv: 4x4 matrix
    """
    r = se3[:3, :3]
    t = se3[:3, 3]
    r_inv = r.T
    t_inv = -r_inv @ t
    se3_inv = rt2se3(r_inv, t_inv)
    return se3_inv
