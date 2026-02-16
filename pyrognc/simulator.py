"""Main simulation loop tying together physics, sensors, estimation, and control."""

from __future__ import annotations

import numpy as np
import yaml
from pathlib import Path

from pyrognc.state import RocketState
from pyrognc.rocket import Rocket, EngineCommand
from pyrognc.environment import Environment
from pyrognc.integrator import rk4_step
from pyrognc.sensors import SensorSuite
from pyrognc.estimator import EKF
from pyrognc.controller import LandingController
from pyrognc.guidance import GuidanceComputer, FlightPhase
from pyrognc.datalog import DataLogger


class Simulator:
    """6-DOF rocket landing simulation."""

    def __init__(self, config: dict | str | Path):
        if isinstance(config, (str, Path)):
            with open(config) as f:
                config = yaml.safe_load(f)
        self.config = config

        # Build subsystems
        self.rocket = Rocket(config)
        self.env = Environment(
            gravity=config["environment"]["gravity"],
            air_density_sea_level=config["environment"]["air_density_sea_level"],
            scale_height=config["environment"]["scale_height"],
        )
        self.sensors = SensorSuite(config)
        self.ekf = EKF(config)
        self.controller = LandingController(config, config)
        self.guidance = GuidanceComputer(config)
        self.logger = DataLogger()

        # Simulation parameters
        sim = config["simulation"]
        self.dt: float = sim["dt"]
        self.max_time: float = sim["max_time"]

        # Target
        target = np.array(sim["target_position"], dtype=float)
        self.controller.set_target(target)
        self.guidance.target = target

        # Initial state
        ic = config["initial_conditions"]
        self.initial_state = RocketState(
            position=np.array(ic["position"], dtype=float),
            velocity=np.array(ic["velocity"], dtype=float),
            orientation=np.array(ic["orientation"], dtype=float),
            angular_velocity=np.array(ic["angular_velocity"], dtype=float),
            fuel_mass=config["rocket"]["fuel_mass"],
        )

        # Runtime state
        self.state: RocketState = self.initial_state.copy()
        self.estimated_state: RocketState | None = None
        self.time: float = 0.0
        self.command = EngineCommand()

    def set_wind(
        self,
        constant: np.ndarray | None = None,
        gust_amplitude: float = 0.0,
        gust_frequency: float = 0.1,
    ) -> None:
        self.env.set_wind(constant, gust_amplitude, gust_frequency)

    def reset(self) -> None:
        """Reset simulation to initial conditions."""
        self.state = self.initial_state.copy()
        self.estimated_state = None
        self.time = 0.0
        self.command = EngineCommand()
        self.logger.clear()
        self.controller.reset()
        self.guidance = GuidanceComputer(self.config)
        self.sensors = SensorSuite(self.config)
        self.ekf = EKF(self.config)

    def step(self) -> FlightPhase:
        """Advance simulation by one timestep.

        Returns the current flight phase.
        """
        # 1. Sensor readings from true state
        readings = self.sensors.update(self.state, self.env, self.time)

        # 2. State estimation
        if self.estimated_state is None:
            self.ekf.initialize(self.state)
            self.estimated_state = self.state.copy()
        else:
            self.ekf.predict(self.dt)
            self.ekf.update(readings)
            fuel_est = readings.fuel_gauge if readings.fuel_gauge is not None else self.state.fuel_mass
            self.estimated_state = self.ekf.get_state_estimate(fuel_est)

        # 3. Guidance (phase determination)
        phase = self.guidance.update(self.state)

        # 4. Control
        if phase == FlightPhase.COAST:
            self.command = EngineCommand(throttle=0.0)

        elif phase == FlightPhase.ENTRY_BURN:
            # Retrograde burn: point engine against velocity
            self.command = self.controller.compute_command(
                self.estimated_state, self.dt, phase="terminal"
            )
            # Override throttle to maximum for entry burn
            self.command.throttle = 1.0

        elif phase == FlightPhase.FREEFALL:
            self.command = EngineCommand(throttle=0.0)

        elif phase == FlightPhase.SUICIDE_BURN:
            throttle = self.guidance.compute_suicide_burn_throttle(self.estimated_state)
            self.command = self.controller.compute_command(
                self.estimated_state, self.dt, phase="terminal"
            )
            self.command.throttle = throttle

        elif phase == FlightPhase.TERMINAL:
            self.command = self.controller.compute_command(
                self.estimated_state, self.dt, phase="terminal"
            )

        elif phase in (FlightPhase.LANDED, FlightPhase.CRASHED):
            self.command = EngineCommand(throttle=0.0)

        # 5. Log data
        self.logger.log(self.time, self.state, self.estimated_state, self.command, phase)

        # 6. Integrate physics (only if still flying)
        if phase not in (FlightPhase.LANDED, FlightPhase.CRASHED):
            y = self.state.to_array()
            y_new, fuel_new = rk4_step(
                y, self.state.fuel_mass, self.dt,
                self.rocket, self.command, self.env, self.time,
            )

            # Ground clamp
            if y_new[2] < 0:
                y_new[2] = 0.0
                if y_new[5] < 0:
                    y_new[5] = 0.0

            self.state = RocketState.from_array(y_new, fuel_new)

        self.time += self.dt
        return phase

    def run(self, verbose: bool = True) -> dict:
        """Run simulation to completion.

        Returns landing quality metrics.
        """
        self.reset()
        step_count = 0
        max_steps = int(self.max_time / self.dt)

        while step_count < max_steps:
            phase = self.step()
            step_count += 1

            if verbose and step_count % 500 == 0:
                s = self.state
                print(
                    f"t={self.time:6.1f}s | alt={s.altitude:8.1f}m | "
                    f"vz={s.vertical_speed:7.1f}m/s | speed={s.speed:7.1f}m/s | "
                    f"fuel={s.fuel_mass:7.1f}kg | phase={phase.name}"
                )

            if phase in (FlightPhase.LANDED, FlightPhase.CRASHED):
                break

        result = self.guidance.landing_quality(self.state)
        result["time_s"] = self.time
        result["phase"] = self.guidance.phase.name

        if verbose:
            print("\n=== Landing Result ===")
            for k, v in result.items():
                print(f"  {k}: {v}")

        return result
