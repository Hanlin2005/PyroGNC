"""Flight phase management and suicide burn guidance."""

from __future__ import annotations

from enum import Enum, auto

import numpy as np
from numpy.typing import NDArray

from pyrognc.state import RocketState


class FlightPhase(Enum):
    COAST = auto()
    ENTRY_BURN = auto()
    FREEFALL = auto()
    SUICIDE_BURN = auto()
    TERMINAL = auto()
    LANDED = auto()
    CRASHED = auto()


class GuidanceComputer:
    """Flight phase management and burn timing computation."""

    def __init__(self, config: dict):
        ec = config["engine"]
        rc = config["rocket"]
        env = config.get("environment", {})

        self.max_thrust: float = ec["max_thrust"]
        self.min_throttle: float = ec["min_throttle"]
        self.dry_mass: float = rc["dry_mass"]
        self.gravity: float = env.get("gravity", 9.80665)
        self.target: NDArray = np.array(
            config.get("simulation", {}).get("target_position", [0.0, 0.0, 0.0])
        )

        # Landing criteria
        lc = config.get("controller", {}).get("landing", {})
        self.max_landing_vvel: float = lc.get("max_vertical_velocity", 2.0)
        self.max_landing_hvel: float = lc.get("max_horizontal_velocity", 0.5)
        self.max_landing_tilt: float = lc.get("max_tilt_angle", 5.0)

        # Phase thresholds
        self.entry_burn_speed: float = 300.0  # m/s - trigger entry burn above this
        self.entry_burn_target_speed: float = 150.0  # m/s - exit entry burn below this
        self.terminal_altitude: float = 50.0  # m - switch to terminal guidance
        self.leg_deploy_altitude: float = 10.0  # m

        self._phase = FlightPhase.COAST
        self._suicide_burn_altitude: float = 0.0
        self._entry_burn_done = False

    @property
    def phase(self) -> FlightPhase:
        return self._phase

    def update(self, state: RocketState) -> FlightPhase:
        """Determine current flight phase based on state."""
        alt = state.altitude
        speed = state.speed
        vz = state.vertical_speed

        # Check landing / crash conditions
        if alt <= 0.1 and self._phase not in (FlightPhase.LANDED, FlightPhase.CRASHED):
            if (
                abs(vz) < self.max_landing_vvel * 2
                and state.horizontal_speed < self.max_landing_hvel * 3
                and state.tilt_angle < self.max_landing_tilt * 2
            ):
                self._phase = FlightPhase.LANDED
                return self._phase
            else:
                self._phase = FlightPhase.CRASHED
                return self._phase

        if self._phase in (FlightPhase.LANDED, FlightPhase.CRASHED):
            return self._phase

        # Phase transitions
        if self._phase == FlightPhase.COAST:
            if speed > self.entry_burn_speed and not self._entry_burn_done:
                self._phase = FlightPhase.ENTRY_BURN
            elif self._should_start_suicide_burn(state):
                self._phase = FlightPhase.SUICIDE_BURN
            elif alt < self.terminal_altitude:
                self._phase = FlightPhase.TERMINAL

        elif self._phase == FlightPhase.ENTRY_BURN:
            if speed < self.entry_burn_target_speed:
                self._entry_burn_done = True
                self._phase = FlightPhase.FREEFALL

        elif self._phase == FlightPhase.FREEFALL:
            if self._should_start_suicide_burn(state):
                self._phase = FlightPhase.SUICIDE_BURN

        elif self._phase == FlightPhase.SUICIDE_BURN:
            if alt < self.terminal_altitude and abs(vz) < 20:
                self._phase = FlightPhase.TERMINAL

        elif self._phase == FlightPhase.TERMINAL:
            pass  # Terminal guidance until landing

        return self._phase

    def _should_start_suicide_burn(self, state: RocketState) -> bool:
        """Compute whether to initiate the suicide burn (hoverslam timing).

        Uses the equation: h_burn = v^2 / (2 * (T_max/m - g))
        with a safety margin.
        """
        if state.vertical_speed >= 0:
            return False  # ascending, no burn needed

        alt = state.altitude
        vz = abs(state.vertical_speed)
        total_mass = self.dry_mass + state.fuel_mass

        # Maximum deceleration from thrust
        a_max = self.max_thrust / total_mass - self.gravity

        if a_max <= 0:
            # Can't even hover, burn immediately
            return alt < 5000

        # Altitude needed to stop from current velocity
        # v^2 = 2 * a * h => h = v^2 / (2*a)
        h_burn = vz ** 2 / (2 * a_max)

        # Safety margin (1.15 = 15% extra altitude)
        safety_factor = 1.15

        # Also account for horizontal velocity correction
        h_lateral = state.horizontal_speed ** 2 / (2 * a_max) * 0.3

        return alt <= (h_burn + h_lateral) * safety_factor

    def compute_suicide_burn_throttle(self, state: RocketState) -> float:
        """Compute optimal throttle for suicide burn (gravity turn)."""
        alt = state.altitude
        vz = abs(state.vertical_speed)
        total_mass = self.dry_mass + state.fuel_mass

        if alt < 1.0:
            return 0.0

        # Desired deceleration to reach zero velocity at ground
        # v^2 = 2*a*h => a = v^2/(2*h)
        desired_decel = vz ** 2 / (2 * max(alt, 0.1)) + self.gravity

        # Convert to throttle
        desired_thrust = desired_decel * total_mass
        throttle = desired_thrust / self.max_thrust

        return float(np.clip(throttle, self.min_throttle, 1.0))

    def landing_quality(self, state: RocketState) -> dict:
        """Evaluate landing quality metrics."""
        pos_error = np.linalg.norm(state.position[:2] - self.target[:2])
        return {
            "position_error_m": float(pos_error),
            "vertical_speed_mps": float(abs(state.vertical_speed)),
            "horizontal_speed_mps": float(state.horizontal_speed),
            "tilt_angle_deg": float(state.tilt_angle),
            "fuel_remaining_kg": float(state.fuel_mass),
            "success": (
                pos_error < 10.0
                and abs(state.vertical_speed) < self.max_landing_vvel
                and state.horizontal_speed < self.max_landing_hvel
                and state.tilt_angle < self.max_landing_tilt
            ),
        }
