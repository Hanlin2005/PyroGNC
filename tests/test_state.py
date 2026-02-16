"""Tests for state vector representation."""

import numpy as np
import pytest

from pyrognc.state import RocketState


class TestRocketState:
    def test_roundtrip_array(self):
        state = RocketState(
            position=np.array([1.0, 2.0, 3.0]),
            velocity=np.array([4.0, 5.0, 6.0]),
            orientation=np.array([1.0, 0.0, 0.0, 0.0]),
            angular_velocity=np.array([0.1, 0.2, 0.3]),
            fuel_mass=100.0,
        )
        y = state.to_array()
        assert len(y) == 13

        restored = RocketState.from_array(y, fuel_mass=100.0)
        np.testing.assert_allclose(restored.position, state.position)
        np.testing.assert_allclose(restored.velocity, state.velocity)
        np.testing.assert_allclose(restored.angular_velocity, state.angular_velocity)
        assert restored.fuel_mass == state.fuel_mass

    def test_altitude(self):
        state = RocketState(position=np.array([0, 0, 500.0]))
        assert state.altitude == 500.0

    def test_speed(self):
        state = RocketState(velocity=np.array([3.0, 4.0, 0.0]))
        assert abs(state.speed - 5.0) < 1e-10

    def test_tilt_angle_upright(self):
        state = RocketState(orientation=np.array([1.0, 0.0, 0.0, 0.0]))
        assert abs(state.tilt_angle) < 0.01

    def test_copy_independence(self):
        state = RocketState(position=np.array([1.0, 2.0, 3.0]))
        copy = state.copy()
        copy.position[0] = 999.0
        assert state.position[0] == 1.0
