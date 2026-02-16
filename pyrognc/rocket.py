"""Rocket model: mass properties, engine, aerodynamics, and force/moment computation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass

from pyrognc import quaternion as quat
from pyrognc.environment import Environment


@dataclass
class EngineCommand:
    """Commanded engine state."""
    throttle: float = 0.0           # 0 to 1
    gimbal_y: float = 0.0           # pitch gimbal angle [rad]
    gimbal_z: float = 0.0           # yaw gimbal angle [rad]


class Rocket:
    """Rigid body rocket with a single gimballed engine."""

    def __init__(self, config: dict):
        rc = config["rocket"]
        ec = config["engine"]

        # Mass
        self.dry_mass: float = rc["dry_mass"]
        self.initial_fuel: float = rc["fuel_mass"]

        # Geometry
        self.height: float = rc["height"]
        self.diameter: float = rc["diameter"]
        self.radius: float = self.diameter / 2
        self.reference_area: float = np.pi * self.radius ** 2
        self.drag_coefficient: float = rc["drag_coefficient"]

        # Engine
        self.max_thrust: float = ec["max_thrust"]
        self.min_throttle: float = ec["min_throttle"]
        self.max_throttle: float = ec["max_throttle"]
        self.specific_impulse: float = ec["specific_impulse"]
        self.gimbal_max: float = np.radians(ec["gimbal_max"])
        self.nozzle_offset: float = ec["nozzle_offset"]  # distance from CoM along body -z

        # Derived
        self.exhaust_velocity: float = self.specific_impulse * 9.80665  # Ve = Isp * g0

        # Inertia (compute from geometry if not provided)
        self._base_inertia = self._compute_inertia(rc)

    def _compute_inertia(self, rc: dict) -> NDArray:
        """Compute or load moment of inertia tensor (diagonal, body frame)."""
        ixx = rc.get("inertia_xx", 0.0)
        iyy = rc.get("inertia_yy", 0.0)
        izz = rc.get("inertia_zz", 0.0)

        if ixx == 0.0 or iyy == 0.0 or izz == 0.0:
            # Approximate as uniform solid cylinder
            total_mass = self.dry_mass + self.initial_fuel
            r = self.radius
            h = self.height
            # Ixx = Iyy = (1/12)*m*(3r^2 + h^2), Izz = (1/2)*m*r^2
            ixx = iyy = (1 / 12) * total_mass * (3 * r * r + h * h)
            izz = 0.5 * total_mass * r * r

        return np.array([ixx, iyy, izz])

    def total_mass(self, fuel_mass: float) -> float:
        return self.dry_mass + fuel_mass

    def inertia(self, fuel_mass: float) -> NDArray:
        """Moment of inertia scaled by current mass fraction."""
        mass_fraction = self.total_mass(fuel_mass) / (self.dry_mass + self.initial_fuel)
        return self._base_inertia * mass_fraction

    def mass_flow_rate(self, throttle: float) -> float:
        """Propellant mass flow rate [kg/s] for given throttle."""
        thrust = self.max_thrust * throttle
        return thrust / self.exhaust_velocity

    def compute_forces_and_moments(
        self,
        position: NDArray,
        velocity: NDArray,
        orientation: NDArray,
        angular_velocity: NDArray,
        fuel_mass: float,
        command: EngineCommand,
        env: Environment,
        time: float,
    ) -> tuple[NDArray, NDArray, float]:
        """Compute all forces and moments acting on the rocket.

        Returns:
            forces: Net force in inertial frame [N]
            moments: Net moment in body frame [N*m]
            fuel_rate: Mass flow rate [kg/s] (negative = consumption)
        """
        total_m = self.total_mass(fuel_mass)

        # --- Gravity (inertial frame) ---
        F_gravity = env.gravity_force(total_m)

        # --- Engine thrust ---
        throttle = np.clip(command.throttle, 0.0, self.max_throttle)
        if throttle > 0 and fuel_mass > 0:
            # Apply minimum throttle constraint
            throttle = max(throttle, self.min_throttle) if throttle > 0.01 else 0.0
            thrust_magnitude = self.max_thrust * throttle

            # Gimbal angles (clamped)
            gy = np.clip(command.gimbal_y, -self.gimbal_max, self.gimbal_max)
            gz = np.clip(command.gimbal_z, -self.gimbal_max, self.gimbal_max)

            # Thrust direction in body frame (nominally +z, deflected by gimbal)
            thrust_body = thrust_magnitude * np.array([
                np.sin(gz),                    # lateral from yaw gimbal
                -np.sin(gy),                   # lateral from pitch gimbal
                np.cos(gy) * np.cos(gz),       # axial
            ])

            # Rotate to inertial frame
            F_thrust = quat.rotate_vector(orientation, thrust_body)

            # Moment from thrust offset (body frame)
            # Moment arm: from CoM to nozzle (along body -z axis)
            r_nozzle = np.array([0.0, 0.0, self.nozzle_offset])
            M_thrust = np.cross(r_nozzle, thrust_body)

            fuel_rate = -self.mass_flow_rate(throttle)
        else:
            F_thrust = np.zeros(3)
            M_thrust = np.zeros(3)
            fuel_rate = 0.0

        # --- Aerodynamic drag (inertial frame) ---
        altitude = position[2]
        wind = env.wind_velocity(altitude, time)
        v_rel = velocity - wind  # velocity relative to air
        v_rel_mag = np.linalg.norm(v_rel)

        if v_rel_mag > 0.1:
            rho = env.air_density(altitude)
            drag_magnitude = 0.5 * rho * v_rel_mag ** 2 * self.drag_coefficient * self.reference_area
            F_drag = -drag_magnitude * (v_rel / v_rel_mag)
        else:
            F_drag = np.zeros(3)

        # --- Aerodynamic moment (simplified) ---
        # Restoring moment proportional to angle of attack
        if v_rel_mag > 1.0:
            # Body z-axis in inertial frame
            body_z = quat.rotate_vector(orientation, np.array([0.0, 0.0, 1.0]))
            v_hat = v_rel / v_rel_mag
            # Cross product gives restoring moment direction
            aero_torque = np.cross(body_z, -v_hat)
            # Scale by dynamic pressure and geometry
            rho = env.air_density(altitude)
            q_dyn = 0.5 * rho * v_rel_mag ** 2
            cp_offset = self.height * 0.1  # center of pressure offset
            M_aero_inertial = q_dyn * self.reference_area * cp_offset * aero_torque
            # Transform to body frame
            R_inv = quat.to_rotation_matrix(quat.conjugate(orientation))
            M_aero = R_inv @ M_aero_inertial
        else:
            M_aero = np.zeros(3)

        # --- Sum forces and moments ---
        F_total = F_gravity + F_thrust + F_drag
        M_total = M_thrust + M_aero

        return F_total, M_total, fuel_rate
