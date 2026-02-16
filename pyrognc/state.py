"""State vector representation for the 6-DOF rocket simulation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field

from pyrognc import quaternion as quat


# State vector layout (13 elements):
#   [0:3]   position (x, y, z) in inertial frame [m]
#   [3:6]   velocity (vx, vy, vz) in inertial frame [m/s]
#   [6:10]  orientation quaternion (w, x, y, z)
#   [10:13] angular velocity (wx, wy, wz) in body frame [rad/s]
STATE_SIZE = 13

# Additional scalar tracked outside the ODE state vector
# fuel_mass is integrated separately to avoid quaternion normalization issues


@dataclass
class RocketState:
    """High-level rocket state with named access."""
    position: NDArray = field(default_factory=lambda: np.zeros(3))
    velocity: NDArray = field(default_factory=lambda: np.zeros(3))
    orientation: NDArray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    angular_velocity: NDArray = field(default_factory=lambda: np.zeros(3))
    fuel_mass: float = 0.0

    def to_array(self) -> NDArray:
        """Pack into flat state vector (13 elements)."""
        return np.concatenate([
            self.position,
            self.velocity,
            self.orientation,
            self.angular_velocity,
        ])

    @classmethod
    def from_array(cls, y: NDArray, fuel_mass: float = 0.0) -> RocketState:
        """Unpack from flat state vector."""
        return cls(
            position=y[0:3].copy(),
            velocity=y[3:6].copy(),
            orientation=quat.normalize(y[6:10].copy()),
            angular_velocity=y[10:13].copy(),
            fuel_mass=fuel_mass,
        )

    @property
    def altitude(self) -> float:
        return self.position[2]

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))

    @property
    def vertical_speed(self) -> float:
        return self.velocity[2]

    @property
    def horizontal_speed(self) -> float:
        return float(np.linalg.norm(self.velocity[:2]))

    @property
    def euler_angles(self) -> NDArray:
        """Return [roll, pitch, yaw] in degrees."""
        return np.degrees(quat.to_euler(self.orientation))

    @property
    def tilt_angle(self) -> float:
        """Angle between rocket's z-axis and world up (degrees)."""
        body_up = quat.rotate_vector(self.orientation, np.array([0.0, 0.0, 1.0]))
        cos_angle = np.clip(np.dot(body_up, np.array([0.0, 0.0, 1.0])), -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))

    def copy(self) -> RocketState:
        return RocketState(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            orientation=self.orientation.copy(),
            angular_velocity=self.angular_velocity.copy(),
            fuel_mass=self.fuel_mass,
        )
