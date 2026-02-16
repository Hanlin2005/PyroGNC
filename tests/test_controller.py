"""Tests for the PID controller."""

import numpy as np
import pytest

from pyrognc.controller import PIDController, LandingController
from pyrognc.state import RocketState


class TestPIDController:
    def test_proportional_only(self):
        pid = PIDController(kp=2.0, ki=0.0, kd=0.0)
        output = pid.update(error=5.0, dt=0.01)
        assert abs(output - 10.0) < 1e-10

    def test_output_limit(self):
        pid = PIDController(kp=100.0, ki=0.0, kd=0.0, output_limit=5.0)
        output = pid.update(error=10.0, dt=0.01)
        assert abs(output) <= 5.0

    def test_integral_accumulates(self):
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0)
        for _ in range(10):
            output = pid.update(error=1.0, dt=0.1)
        # Integral should be about 1.0*0.1*10 = 1.0
        assert abs(output - 1.0) < 1e-6

    def test_derivative_responds_to_change(self):
        pid = PIDController(kp=0.0, ki=0.0, kd=1.0)
        pid.update(error=0.0, dt=0.01)
        output = pid.update(error=1.0, dt=0.01)
        # d/dt of error jump from 0->1 in 0.01s = 100
        assert abs(output - 100.0) < 1e-6

    def test_reset_clears_state(self):
        pid = PIDController(kp=1.0, ki=1.0, kd=1.0)
        pid.update(5.0, 0.1)
        pid.update(3.0, 0.1)
        pid.reset()
        # After reset, derivative should not use old error
        output = pid.update(1.0, 0.1)
        # kp*1 + ki*1*0.1 + kd*0 (no previous error)
        assert abs(output - 1.1) < 1e-6


class TestLandingController:
    @pytest.fixture
    def controller(self):
        import yaml
        from pathlib import Path
        config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)
        ctrl = LandingController(config, config)
        ctrl.set_target(np.zeros(3))
        return ctrl

    def test_produces_valid_command(self, controller):
        state = RocketState(
            position=np.array([100, 50, 500]),
            velocity=np.array([-10, -5, -30]),
            orientation=np.array([1.0, 0, 0, 0]),
            angular_velocity=np.zeros(3),
            fuel_mass=2000.0,
        )
        cmd = controller.compute_command(state, dt=0.02)
        assert 0 <= cmd.throttle <= 1.0
        assert abs(cmd.gimbal_y) <= controller.gimbal_max + 1e-6
        assert abs(cmd.gimbal_z) <= controller.gimbal_max + 1e-6
