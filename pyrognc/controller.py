"""PID-based flight control system for rocket landing."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pyrognc import quaternion as quat
from pyrognc.state import RocketState
from pyrognc.rocket import EngineCommand


class PIDController:
    """Single-axis PID controller with anti-windup."""

    def __init__(self, kp: float, ki: float, kd: float, output_limit: float = float("inf")):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit

        self._integral: float = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = None

    def update(self, error: float, dt: float) -> float:
        if dt <= 0:
            return 0.0

        # Proportional
        p = self.kp * error

        # Integral with anti-windup clamping
        self._integral += error * dt
        max_integral = self.output_limit / max(self.ki, 1e-6)
        self._integral = np.clip(self._integral, -max_integral, max_integral)
        i = self.ki * self._integral

        # Derivative
        if self._prev_error is not None:
            d = self.kd * (error - self._prev_error) / dt
        else:
            d = 0.0
        self._prev_error = error

        output = p + i + d
        return float(np.clip(output, -self.output_limit, self.output_limit))


class LandingController:
    """Cascaded PID controller for powered rocket landing.

    Control architecture:
        Outer loop: Position -> desired velocity -> desired attitude
        Inner loop: Attitude error -> gimbal commands
        Altitude loop: Vertical velocity error -> throttle
    """

    def __init__(self, config: dict, rocket_config: dict):
        pc = config["controller"]["pid"]
        ec = rocket_config["engine"]

        self.max_thrust = ec["max_thrust"]
        self.min_throttle = ec["min_throttle"]
        self.gimbal_max = np.radians(ec["gimbal_max"])
        self.dry_mass = rocket_config["rocket"]["dry_mass"]
        self.gravity = config.get("environment", {}).get("gravity", 9.80665)

        # Landing criteria
        lc = config["controller"]["landing"]
        self.max_landing_vvel = lc["max_vertical_velocity"]
        self.max_landing_hvel = lc["max_horizontal_velocity"]
        self.max_landing_tilt = lc["max_tilt_angle"]

        # Altitude / vertical velocity controller -> throttle
        self.altitude_pid = PIDController(
            pc["altitude_kp"], pc["altitude_ki"], pc["altitude_kd"],
            output_limit=1.0,
        )

        # Pitch controller -> gimbal_y
        self.pitch_pid = PIDController(
            pc["pitch_kp"], pc["pitch_ki"], pc["pitch_kd"],
            output_limit=self.gimbal_max,
        )

        # Yaw controller -> gimbal_z
        self.yaw_pid = PIDController(
            pc["yaw_kp"], pc["yaw_ki"], pc["yaw_kd"],
            output_limit=self.gimbal_max,
        )

        # Roll damping
        self.roll_pid = PIDController(
            pc["roll_kp"], pc["roll_ki"], pc["roll_kd"],
            output_limit=self.gimbal_max * 0.5,
        )

        # Lateral position -> desired tilt angle
        self.lateral_x_pid = PIDController(
            pc["lateral_kp"], pc["lateral_ki"], pc["lateral_kd"],
            output_limit=np.radians(30),  # max commanded tilt
        )
        self.lateral_y_pid = PIDController(
            pc["lateral_kp"], pc["lateral_ki"], pc["lateral_kd"],
            output_limit=np.radians(30),
        )

        self.target: NDArray = np.zeros(3)

    def set_target(self, position: NDArray) -> None:
        self.target = np.asarray(position, dtype=float)

    def compute_command(
        self,
        state: RocketState,
        dt: float,
        phase: str = "terminal",
    ) -> EngineCommand:
        """Compute engine command from current state and flight phase."""
        cmd = EngineCommand()

        if phase == "coast":
            # Engine off during coast
            cmd.throttle = 0.0
            return cmd

        # --- Vertical control (throttle) ---
        # Desired vertical velocity: proportional to altitude, targeting soft landing
        altitude = state.altitude
        if altitude > 500:
            desired_vz = -min(altitude * 0.2, 80.0)  # descend at up to 80 m/s
        elif altitude > 50:
            desired_vz = -min(altitude * 0.15, 40.0)
        else:
            desired_vz = -max(altitude * 0.3, self.max_landing_vvel * 0.5)

        vz_error = desired_vz - state.vertical_speed
        throttle_correction = self.altitude_pid.update(vz_error, dt)

        # Gravity compensation (hover throttle)
        total_mass = self.dry_mass + state.fuel_mass
        hover_throttle = total_mass * self.gravity / self.max_thrust

        cmd.throttle = np.clip(
            hover_throttle + throttle_correction,
            0.0, 1.0,
        )

        # --- Lateral control (desired tilt) ---
        pos_error_x = self.target[0] - state.position[0]
        pos_error_y = self.target[1] - state.position[1]

        # Outer loop: position error -> desired velocity
        desired_vx = self.lateral_x_pid.update(pos_error_x, dt)
        desired_vy = self.lateral_y_pid.update(pos_error_y, dt)

        # Compute desired pitch and yaw from velocity error
        vx_error = desired_vx - state.velocity[0]
        vy_error = desired_vy - state.velocity[1]

        # Map velocity error to desired tilt (small angle: a ≈ g*tan(theta))
        desired_pitch = np.clip(
            np.arctan2(vx_error, max(self.gravity, 1.0)),
            -np.radians(25), np.radians(25),
        )
        desired_yaw_tilt = np.clip(
            np.arctan2(vy_error, max(self.gravity, 1.0)),
            -np.radians(25), np.radians(25),
        )

        # --- Attitude control (gimbal) ---
        euler = quat.to_euler(state.orientation)
        roll, pitch, yaw = euler

        pitch_error = desired_pitch - pitch
        yaw_error = desired_yaw_tilt - yaw
        roll_error = 0.0 - roll  # target zero roll

        # Wrap angle errors
        pitch_error = np.arctan2(np.sin(pitch_error), np.cos(pitch_error))
        yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
        roll_error = np.arctan2(np.sin(roll_error), np.cos(roll_error))

        cmd.gimbal_y = self.pitch_pid.update(pitch_error, dt)
        cmd.gimbal_z = self.yaw_pid.update(yaw_error, dt)

        # Add roll damping through differential gimbal
        roll_correction = self.roll_pid.update(roll_error, dt)
        cmd.gimbal_y += roll_correction * 0.3
        cmd.gimbal_z += roll_correction * 0.3

        return cmd

    def reset(self) -> None:
        """Reset all PID integrators."""
        for pid in [
            self.altitude_pid, self.pitch_pid, self.yaw_pid,
            self.roll_pid, self.lateral_x_pid, self.lateral_y_pid,
        ]:
            pid.reset()
