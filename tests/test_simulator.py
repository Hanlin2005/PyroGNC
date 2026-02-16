"""Integration tests for the full simulator."""

import numpy as np
import pytest
import yaml
from pathlib import Path

from pyrognc.simulator import Simulator
from pyrognc.guidance import FlightPhase


@pytest.fixture
def config():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


class TestSimulator:
    def test_creates_from_config(self, config):
        sim = Simulator(config)
        assert sim.state.altitude > 0
        assert sim.state.fuel_mass > 0

    def test_single_step(self, config):
        sim = Simulator(config)
        phase = sim.step()
        assert isinstance(phase, FlightPhase)
        assert sim.time > 0

    def test_reset_restores_initial(self, config):
        sim = Simulator(config)
        initial_pos = sim.state.position.copy()

        # Run a few steps
        for _ in range(10):
            sim.step()
        assert not np.allclose(sim.state.position, initial_pos)

        # Reset
        sim.reset()
        np.testing.assert_allclose(sim.state.position, initial_pos)
        assert sim.time == 0.0

    def test_simulation_terminates(self, config):
        """A simple vertical descent should terminate (land or crash)."""
        config["initial_conditions"]["position"] = [0, 0, 500.0]
        config["initial_conditions"]["velocity"] = [0, 0, -20.0]
        config["simulation"]["max_time"] = 120.0

        sim = Simulator(config)
        result = sim.run(verbose=False)

        assert result["phase"] in ("LANDED", "CRASHED")
        assert result["time_s"] < 120.0

    def test_data_logging(self, config):
        config["initial_conditions"]["position"] = [0, 0, 300.0]
        config["initial_conditions"]["velocity"] = [0, 0, -10.0]
        config["simulation"]["max_time"] = 60.0

        sim = Simulator(config)
        sim.run(verbose=False)

        df = sim.logger.to_dataframe()
        assert len(df) > 10
        assert "time" in df.columns
        assert "altitude" in df.columns
        assert "throttle" in df.columns
        assert "phase" in df.columns
