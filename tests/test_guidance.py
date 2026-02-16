"""Tests for guidance and flight phase logic."""

import numpy as np
import pytest
import yaml
from pathlib import Path

from pyrognc.guidance import GuidanceComputer, FlightPhase
from pyrognc.state import RocketState


@pytest.fixture
def config():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


@pytest.fixture
def guidance(config):
    return GuidanceComputer(config)


class TestFlightPhases:
    def test_initial_phase_is_coast(self, guidance):
        assert guidance.phase == FlightPhase.COAST

    def test_detects_landing(self, guidance):
        state = RocketState(
            position=np.array([0, 0, 0.05]),
            velocity=np.array([0, 0, -0.5]),
            orientation=np.array([1.0, 0, 0, 0]),
            fuel_mass=500.0,
        )
        phase = guidance.update(state)
        assert phase == FlightPhase.LANDED

    def test_detects_crash(self, guidance):
        state = RocketState(
            position=np.array([0, 0, 0.05]),
            velocity=np.array([0, 0, -50.0]),
            orientation=np.array([1.0, 0, 0, 0]),
            fuel_mass=500.0,
        )
        phase = guidance.update(state)
        assert phase == FlightPhase.CRASHED


class TestSuicideBurn:
    def test_no_burn_when_ascending(self, guidance):
        state = RocketState(
            position=np.array([0, 0, 1000.0]),
            velocity=np.array([0, 0, 50.0]),  # ascending
            fuel_mass=2000.0,
        )
        result = guidance._should_start_suicide_burn(state)
        assert result is False

    def test_burn_near_ground_with_high_velocity(self, guidance):
        state = RocketState(
            position=np.array([0, 0, 100.0]),
            velocity=np.array([0, 0, -80.0]),
            fuel_mass=2000.0,
        )
        result = guidance._should_start_suicide_burn(state)
        assert result == True


class TestLandingQuality:
    def test_perfect_landing(self, guidance):
        state = RocketState(
            position=np.array([0, 0, 0.0]),
            velocity=np.array([0, 0, -0.5]),
            orientation=np.array([1.0, 0, 0, 0]),
            fuel_mass=500.0,
        )
        quality = guidance.landing_quality(state)
        assert quality["success"] is True
        assert quality["position_error_m"] < 1.0

    def test_failed_landing_high_velocity(self, guidance):
        state = RocketState(
            position=np.array([0, 0, 0.0]),
            velocity=np.array([0, 0, -20.0]),
            orientation=np.array([1.0, 0, 0, 0]),
            fuel_mass=500.0,
        )
        quality = guidance.landing_quality(state)
        assert quality["success"] == False
