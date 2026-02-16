"""Quaternion math utilities for attitude representation.

Quaternions are stored as [w, x, y, z] where w is the scalar part.
"""

import numpy as np
from numpy.typing import NDArray


def normalize(q: NDArray) -> NDArray:
    """Return unit quaternion."""
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def multiply(q1: NDArray, q2: NDArray) -> NDArray:
    """Hamilton product of two quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def conjugate(q: NDArray) -> NDArray:
    """Return quaternion conjugate (inverse for unit quaternions)."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def to_rotation_matrix(q: NDArray) -> NDArray:
    """Convert unit quaternion to 3x3 rotation matrix (body->inertial)."""
    q = normalize(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def from_euler(roll: float, pitch: float, yaw: float) -> NDArray:
    """Create quaternion from Euler angles (ZYX convention, radians)."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def to_euler(q: NDArray) -> NDArray:
    """Convert quaternion to Euler angles [roll, pitch, yaw] in radians."""
    q = normalize(q)
    w, x, y, z = q

    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw])


def rotate_vector(q: NDArray, v: NDArray) -> NDArray:
    """Rotate vector v by quaternion q (body->inertial)."""
    R = to_rotation_matrix(q)
    return R @ v


def angular_velocity_to_qdot(q: NDArray, omega: NDArray) -> NDArray:
    """Convert angular velocity (body frame) to quaternion derivative.

    dq/dt = 0.5 * q * omega_quat
    where omega_quat = [0, wx, wy, wz]
    """
    omega_q = np.array([0.0, omega[0], omega[1], omega[2]])
    return 0.5 * multiply(q, omega_q)
