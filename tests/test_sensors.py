"""Tests for sensor models."""

import numpy as np
import pytest
import yaml
from pathlib import Path

from pyrognc.sensors import SensorSuite
from pyrognc.state import RocketState
from pyrognc.environment import Environment


@pytest.fixture
def config():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


@pytest.fixture
def env(config):
    return Environment(gravity=config["environment"]["gravity"])


class TestSensorSuite:
    def test_imu_produces_readings(self, config, env):
        sensors = SensorSuite(config, rng=np.random.default_rng(42))
        state = RocketState(
            position=np.array([0, 0, 1000.0]),
            velocity=np.zeros(3),
            orientation=np.array([1.0, 0, 0, 0]),
            angular_velocity=np.zeros(3),
            fuel_mass=2000.0,
        )
        readings = sensors.update(state, env, time=0.0)
        assert readings.imu is not None
        assert len(readings.imu.acceleration) == 3
        assert len(readings.imu.angular_velocity) == 3

    def test_altimeter_noise(self, config, env):
        sensors = SensorSuite(config, rng=np.random.default_rng(42))
        state = RocketState(
            position=np.array([0, 0, 500.0]),
            fuel_mass=1000.0,
        )
        readings = sensors.update(state, env, time=0.0)
        assert readings.altimeter is not None
        # Should be close to true altitude but not exact
        assert abs(readings.altimeter - 500.0) < 10.0

    def test_gps_delayed(self, config, env):
        sensors = SensorSuite(config, rng=np.random.default_rng(42))
        state = RocketState(
            position=np.array([100, 200, 1000.0]),
            velocity=np.array([10, 5, -20]),
            fuel_mass=2000.0,
        )
        # First reading - GPS not yet available (delayed)
        r1 = sensors.update(state, env, time=0.0)
        assert r1.gps is None  # delayed

        # After delay period
        r2 = sensors.update(state, env, time=0.15)
        assert r2.gps is not None
        assert len(r2.gps.position) == 3

    def test_sensor_rates(self, config, env):
        """Sensors should only fire at their configured rates."""
        sensors = SensorSuite(config, rng=np.random.default_rng(42))
        state = RocketState(
            position=np.array([0, 0, 1000.0]),
            fuel_mass=2000.0,
        )
        # At t=0, IMU fires (100 Hz = every 0.01s)
        r1 = sensors.update(state, env, time=0.0)
        assert r1.imu is not None

        # At t=0.005, IMU should not fire again
        r2 = sensors.update(state, env, time=0.005)
        assert r2.imu is None

        # At t=0.01, IMU fires again
        r3 = sensors.update(state, env, time=0.01)
        assert r3.imu is not None
