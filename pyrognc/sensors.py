"""Simulated sensor models with realistic noise and biases."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field

from pyrognc import quaternion as quat
from pyrognc.state import RocketState
from pyrognc.environment import Environment


@dataclass
class IMUReading:
    acceleration: NDArray  # body frame [m/s^2]
    angular_velocity: NDArray  # body frame [rad/s]


@dataclass
class GPSReading:
    position: NDArray  # inertial frame [m]
    velocity: NDArray  # inertial frame [m/s]


@dataclass
class SensorReadings:
    """Container for all sensor outputs at a given time."""
    imu: IMUReading | None = None
    altimeter: float | None = None
    gps: GPSReading | None = None
    fuel_gauge: float | None = None


class SensorSuite:
    """Generates noisy sensor readings from the true state."""

    def __init__(self, config: dict, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng()
        sc = config["sensors"]

        # IMU
        imu = sc["imu"]
        self.accel_noise_std: float = imu["accel_noise_std"]
        self.gyro_noise_std: float = imu["gyro_noise_std"]
        self.accel_bias: NDArray = np.array(imu["accel_bias"])
        self.gyro_bias: NDArray = np.array(imu["gyro_bias"])
        self.imu_dt: float = 1.0 / imu["update_rate"]

        # Altimeter
        alt = sc["altimeter"]
        self.alt_noise_std: float = alt["noise_std"]
        self.alt_dt: float = 1.0 / alt["update_rate"]

        # GPS
        gps = sc["gps"]
        self.gps_pos_noise_std: float = gps["position_noise_std"]
        self.gps_vel_noise_std: float = gps["velocity_noise_std"]
        self.gps_dt: float = 1.0 / gps["update_rate"]
        self.gps_delay: float = gps["delay"]

        # Fuel gauge
        fg = sc["fuel_gauge"]
        self.fuel_noise_std: float = fg["noise_std"]
        self.fuel_dt: float = 1.0 / fg["update_rate"]

        # Timing trackers
        self._last_imu_t: float = -1.0
        self._last_alt_t: float = -1.0
        self._last_gps_t: float = -1.0
        self._last_fuel_t: float = -1.0

        # GPS delay buffer
        self._gps_buffer: list[tuple[float, NDArray, NDArray]] = []

    def update(
        self,
        state: RocketState,
        env: Environment,
        time: float,
    ) -> SensorReadings:
        """Generate sensor readings based on update rates."""
        readings = SensorReadings()

        # IMU (highest rate)
        if time - self._last_imu_t >= self.imu_dt:
            readings.imu = self._read_imu(state, env)
            self._last_imu_t = time

        # Altimeter
        if time - self._last_alt_t >= self.alt_dt:
            readings.altimeter = self._read_altimeter(state)
            self._last_alt_t = time

        # GPS (with delay)
        if time - self._last_gps_t >= self.gps_dt:
            self._gps_buffer.append((
                time,
                state.position.copy(),
                state.velocity.copy(),
            ))
            self._last_gps_t = time

        # Check for delayed GPS readings
        if self._gps_buffer and time - self._gps_buffer[0][0] >= self.gps_delay:
            _, pos, vel = self._gps_buffer.pop(0)
            readings.gps = GPSReading(
                position=pos + self.rng.normal(0, self.gps_pos_noise_std, 3),
                velocity=vel + self.rng.normal(0, self.gps_vel_noise_std, 3),
            )

        # Fuel gauge
        if time - self._last_fuel_t >= self.fuel_dt:
            readings.fuel_gauge = self._read_fuel_gauge(state)
            self._last_fuel_t = time

        return readings

    def _read_imu(self, state: RocketState, env: Environment) -> IMUReading:
        """IMU measures specific force and angular velocity in body frame."""
        # True specific force = (total_accel - gravity) in inertial, rotated to body
        # For simplicity, we give acceleration (non-gravitational) in body frame
        # In a real IMU, accelerometer measures specific force (thrust + drag)/m
        R_inv = quat.to_rotation_matrix(quat.conjugate(state.orientation))

        # Gravity in body frame
        g_inertial = np.array([0.0, 0.0, -env.gravity])
        g_body = R_inv @ g_inertial

        # IMU reads specific force = acceleration - gravity (what accelerometer measures)
        # We approximate by adding gravity reading (accelerometer on ground reads +g upward)
        accel_reading = -g_body  # standing still, IMU reads [0, 0, +g]

        # Add noise and bias
        accel_reading += self.accel_bias + self.rng.normal(0, self.accel_noise_std, 3)
        gyro_reading = (
            state.angular_velocity
            + self.gyro_bias
            + self.rng.normal(0, self.gyro_noise_std, 3)
        )

        return IMUReading(acceleration=accel_reading, angular_velocity=gyro_reading)

    def _read_altimeter(self, state: RocketState) -> float:
        """Radar altimeter measures distance to ground."""
        true_alt = max(state.altitude, 0.0)
        return true_alt + self.rng.normal(0, self.alt_noise_std)

    def _read_fuel_gauge(self, state: RocketState) -> float:
        """Fuel mass sensor."""
        return max(state.fuel_mass + self.rng.normal(0, self.fuel_noise_std), 0.0)
