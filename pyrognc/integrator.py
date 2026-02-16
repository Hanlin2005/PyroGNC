"""Numerical integration for 6-DOF rigid body dynamics."""

import numpy as np
from numpy.typing import NDArray

from pyrognc import quaternion as quat
from pyrognc.state import RocketState, STATE_SIZE
from pyrognc.rocket import Rocket, EngineCommand
from pyrognc.environment import Environment


def state_derivative(
    y: NDArray,
    fuel_mass: float,
    rocket: Rocket,
    command: EngineCommand,
    env: Environment,
    time: float,
) -> tuple[NDArray, float]:
    """Compute dy/dt for the 13-element state vector.

    Returns:
        dydt: state derivative (13 elements)
        fuel_rate: mass flow rate [kg/s]
    """
    pos = y[0:3]
    vel = y[3:6]
    q = quat.normalize(y[6:10])
    omega = y[10:13]

    total_mass = rocket.total_mass(fuel_mass)
    I_body = rocket.inertia(fuel_mass)

    # Forces and moments
    F_total, M_total, fuel_rate = rocket.compute_forces_and_moments(
        pos, vel, q, omega, fuel_mass, command, env, time,
    )

    # Translational: F = m*a
    accel = F_total / total_mass

    # Rotational: M = I*alpha + omega x (I*omega)  (Euler's equation)
    I_omega = I_body * omega  # diagonal inertia * omega
    alpha = (M_total - np.cross(omega, I_omega)) / I_body

    # Quaternion derivative
    qdot = quat.angular_velocity_to_qdot(q, omega)

    dydt = np.zeros(STATE_SIZE)
    dydt[0:3] = vel
    dydt[3:6] = accel
    dydt[6:10] = qdot
    dydt[10:13] = alpha

    return dydt, fuel_rate


def rk4_step(
    y: NDArray,
    fuel_mass: float,
    dt: float,
    rocket: Rocket,
    command: EngineCommand,
    env: Environment,
    time: float,
) -> tuple[NDArray, float]:
    """Single RK4 integration step.

    Returns:
        y_new: updated state vector
        fuel_new: updated fuel mass
    """
    k1, fr1 = state_derivative(y, fuel_mass, rocket, command, env, time)
    fm2 = max(fuel_mass + fr1 * dt / 2, 0.0)
    k2, fr2 = state_derivative(y + 0.5 * dt * k1, fm2, rocket, command, env, time + 0.5 * dt)
    fm3 = max(fuel_mass + fr2 * dt / 2, 0.0)
    k3, fr3 = state_derivative(y + 0.5 * dt * k2, fm3, rocket, command, env, time + 0.5 * dt)
    fm4 = max(fuel_mass + fr3 * dt, 0.0)
    k4, fr4 = state_derivative(y + dt * k3, fm4, rocket, command, env, time + dt)

    y_new = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # Normalize quaternion after integration
    y_new[6:10] = quat.normalize(y_new[6:10])

    # Integrate fuel mass
    avg_fuel_rate = (fr1 + 2 * fr2 + 2 * fr3 + fr4) / 6.0
    fuel_new = max(fuel_mass + avg_fuel_rate * dt, 0.0)

    return y_new, fuel_new
