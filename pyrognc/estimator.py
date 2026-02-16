"""Extended Kalman Filter for state estimation from noisy sensors."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pyrognc import quaternion as quat
from pyrognc.state import RocketState
from pyrognc.sensors import SensorReadings


class EKF:
    """Extended Kalman Filter for 6-DOF rocket state estimation.

    State vector (12 elements, orientation stored as Euler for EKF linearization):
        [x, y, z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz]

    Note: The EKF internally uses Euler angles for covariance propagation but
    converts to/from quaternions at the interface boundary.
    """

    STATE_DIM = 12

    def __init__(self, config: dict):
        ekf_cfg = config["ekf"]

        # Process noise
        q_pos = ekf_cfg["process_noise_position"]
        q_vel = ekf_cfg["process_noise_velocity"]
        q_ori = ekf_cfg["process_noise_orientation"]
        q_omg = ekf_cfg["process_noise_angular_velocity"]

        self.Q = np.diag([
            q_pos, q_pos, q_pos,
            q_vel, q_vel, q_vel,
            q_ori, q_ori, q_ori,
            q_omg, q_omg, q_omg,
        ])

        # Initial covariance
        p0 = ekf_cfg["initial_covariance"]
        self.P = np.eye(self.STATE_DIM) * p0

        # Internal state
        self.x = np.zeros(self.STATE_DIM)
        self._initialized = False

    def initialize(self, state: RocketState) -> None:
        """Set initial state estimate."""
        euler = quat.to_euler(state.orientation)
        self.x = np.concatenate([
            state.position,
            state.velocity,
            euler,
            state.angular_velocity,
        ])
        self._initialized = True

    def predict(self, dt: float) -> None:
        """Prediction step: propagate state with simple kinematic model."""
        if not self._initialized:
            return

        # Simple kinematic prediction (constant velocity / angular velocity)
        # Position += velocity * dt
        self.x[0:3] += self.x[3:6] * dt
        # Orientation += angular velocity * dt
        self.x[6:9] += self.x[9:12] * dt
        # Wrap angles
        self.x[6:9] = np.arctan2(np.sin(self.x[6:9]), np.cos(self.x[6:9]))

        # State transition Jacobian (linearized)
        F = np.eye(self.STATE_DIM)
        F[0, 3] = dt  # dx/dvx
        F[1, 4] = dt  # dy/dvy
        F[2, 5] = dt  # dz/dvz
        F[6, 9] = dt   # droll/dwx
        F[7, 10] = dt  # dpitch/dwy
        F[8, 11] = dt  # dyaw/dwz

        self.P = F @ self.P @ F.T + self.Q * dt

    def update(self, readings: SensorReadings) -> None:
        """Measurement update step."""
        if not self._initialized:
            return

        # Process each available sensor measurement
        if readings.gps is not None:
            self._update_gps(readings.gps.position, readings.gps.velocity)

        if readings.altimeter is not None:
            self._update_altimeter(readings.altimeter)

        if readings.imu is not None:
            self._update_gyro(readings.imu.angular_velocity)

    def _kalman_update(self, H: NDArray, z: NDArray, z_pred: NDArray, R: NDArray) -> None:
        """Generic Kalman update."""
        y = z - z_pred  # innovation
        S = H @ self.P @ H.T + R  # innovation covariance
        K = self.P @ H.T @ np.linalg.inv(S)  # Kalman gain
        self.x = self.x + K @ y
        I = np.eye(self.STATE_DIM)
        # Joseph form for numerical stability
        IKH = I - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

    def _update_gps(self, pos: NDArray, vel: NDArray) -> None:
        """Update with GPS position and velocity."""
        # Measurement: [x, y, z, vx, vy, vz]
        H = np.zeros((6, self.STATE_DIM))
        H[0, 0] = 1  # x
        H[1, 1] = 1  # y
        H[2, 2] = 1  # z
        H[3, 3] = 1  # vx
        H[4, 4] = 1  # vy
        H[5, 5] = 1  # vz

        z = np.concatenate([pos, vel])
        z_pred = np.concatenate([self.x[0:3], self.x[3:6]])

        R = np.diag([6.25, 6.25, 6.25, 0.01, 0.01, 0.01])  # GPS noise covariance
        self._kalman_update(H, z, z_pred, R)

    def _update_altimeter(self, altitude: float) -> None:
        """Update with altimeter reading."""
        H = np.zeros((1, self.STATE_DIM))
        H[0, 2] = 1  # z

        z = np.array([altitude])
        z_pred = np.array([self.x[2]])
        R = np.array([[0.25]])  # altimeter noise variance

        self._kalman_update(H, z, z_pred, R)

    def _update_gyro(self, gyro: NDArray) -> None:
        """Update with gyroscope reading."""
        H = np.zeros((3, self.STATE_DIM))
        H[0, 9] = 1   # wx
        H[1, 10] = 1  # wy
        H[2, 11] = 1  # wz

        z = gyro
        z_pred = self.x[9:12]
        R = np.diag([0.001, 0.001, 0.001])

        self._kalman_update(H, z, z_pred, R)

    def get_state_estimate(self, fuel_estimate: float = 0.0) -> RocketState:
        """Convert internal EKF state to RocketState."""
        orientation = quat.from_euler(self.x[6], self.x[7], self.x[8])
        return RocketState(
            position=self.x[0:3].copy(),
            velocity=self.x[3:6].copy(),
            orientation=orientation,
            angular_velocity=self.x[9:12].copy(),
            fuel_mass=fuel_estimate,
        )
