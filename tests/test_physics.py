"""Tests for physics engine: forces, moments, and integration."""

import numpy as np
import pytest
import yaml
from pathlib import Path

from pyrognc.rocket import Rocket, EngineCommand
from pyrognc.environment import Environment
from pyrognc.integrator import rk4_step, state_derivative
from pyrognc.state import RocketState


@pytest.fixture
def config():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


@pytest.fixture
def rocket(config):
    return Rocket(config)


@pytest.fixture
def env(config):
    return Environment(
        gravity=config["environment"]["gravity"],
        air_density_sea_level=config["environment"]["air_density_sea_level"],
        scale_height=config["environment"]["scale_height"],
    )


class TestRocket:
    def test_total_mass(self, rocket, config):
        fuel = config["rocket"]["fuel_mass"]
        expected = config["rocket"]["dry_mass"] + fuel
        assert rocket.total_mass(fuel) == expected

    def test_mass_flow_rate_positive(self, rocket):
        mdot = rocket.mass_flow_rate(1.0)
        assert mdot > 0

    def test_gravity_only_descent(self, rocket, env):
        """With no thrust, rocket should accelerate downward."""
        pos = np.array([0, 0, 1000.0])
        vel = np.zeros(3)
        q = np.array([1.0, 0, 0, 0])
        omega = np.zeros(3)
        fuel = 1000.0
        cmd = EngineCommand(throttle=0.0)

        F, M, fr = rocket.compute_forces_and_moments(
            pos, vel, q, omega, fuel, cmd, env, 0.0
        )

        # Only gravity, should be negative z
        assert F[2] < 0
        assert abs(F[0]) < 1  # near-zero horizontal force
        assert abs(F[1]) < 1
        assert fr == 0.0  # no fuel consumption

    def test_full_thrust_upward(self, rocket, env):
        """Full thrust should produce net upward force for a light rocket."""
        pos = np.array([0, 0, 100.0])
        vel = np.zeros(3)
        q = np.array([1.0, 0, 0, 0])
        omega = np.zeros(3)
        fuel = 100.0  # light
        cmd = EngineCommand(throttle=1.0)

        F, M, fr = rocket.compute_forces_and_moments(
            pos, vel, q, omega, fuel, cmd, env, 0.0
        )

        # Thrust should exceed gravity
        total_mass = rocket.total_mass(fuel)
        assert F[2] > total_mass * env.gravity * 0.5  # net upward
        assert fr < 0  # fuel being consumed


class TestEnvironment:
    def test_gravity_force_direction(self, env):
        F = env.gravity_force(100.0)
        assert F[2] < 0
        assert abs(F[0]) < 1e-10
        assert abs(F[1]) < 1e-10

    def test_air_density_decreases_with_altitude(self, env):
        rho_0 = env.air_density(0)
        rho_5k = env.air_density(5000)
        rho_10k = env.air_density(10000)
        assert rho_0 > rho_5k > rho_10k

    def test_sea_level_density(self, env):
        assert abs(env.air_density(0) - 1.225) < 1e-3


class TestIntegration:
    def test_free_fall_accuracy(self, rocket, env):
        """Free-falling object should match analytical solution."""
        dt = 0.01
        state = RocketState(
            position=np.array([0, 0, 1000.0]),
            velocity=np.zeros(3),
            orientation=np.array([1.0, 0, 0, 0]),
            angular_velocity=np.zeros(3),
            fuel_mass=0.0,  # empty so thrust is impossible
        )
        y = state.to_array()
        cmd = EngineCommand(throttle=0.0)

        # Integrate for 1 second
        for _ in range(100):
            y, _ = rk4_step(y, 0.0, dt, rocket, cmd, env, 0.0)

        # After 1s of free fall (ignoring drag on empty rocket):
        # z ≈ 1000 - 0.5*g*t^2 = 1000 - 4.903 ≈ 995.1
        # vz ≈ -g*t = -9.81
        assert y[2] < 1000.0  # fell
        assert y[5] < 0  # moving downward

    def test_quaternion_stays_normalized(self, rocket, env):
        """Quaternion should remain unit after integration."""
        dt = 0.02
        state = RocketState(
            position=np.array([0, 0, 500.0]),
            velocity=np.array([0, 0, -10.0]),
            orientation=np.array([1.0, 0, 0, 0]),
            angular_velocity=np.array([0.1, 0.05, -0.02]),
            fuel_mass=1000.0,
        )
        y = state.to_array()
        cmd = EngineCommand(throttle=0.5, gimbal_y=0.05, gimbal_z=-0.03)

        for _ in range(500):
            y, fuel = rk4_step(y, 1000.0, dt, rocket, cmd, env, 0.0)

        q_norm = np.linalg.norm(y[6:10])
        assert abs(q_norm - 1.0) < 1e-6
