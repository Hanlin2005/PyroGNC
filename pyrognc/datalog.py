"""Data logging for telemetry recording and post-flight analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyrognc.state import RocketState
from pyrognc.rocket import EngineCommand
from pyrognc.guidance import FlightPhase


class DataLogger:
    """Records simulation data at each timestep for analysis and plotting."""

    def __init__(self):
        self._records: list[dict] = []

    def log(
        self,
        time: float,
        true_state: RocketState,
        estimated_state: RocketState | None,
        command: EngineCommand,
        phase: FlightPhase,
    ) -> None:
        euler = true_state.euler_angles
        record = {
            "time": time,
            # True state
            "x": true_state.position[0],
            "y": true_state.position[1],
            "z": true_state.position[2],
            "vx": true_state.velocity[0],
            "vy": true_state.velocity[1],
            "vz": true_state.velocity[2],
            "roll": euler[0],
            "pitch": euler[1],
            "yaw": euler[2],
            "wx": true_state.angular_velocity[0],
            "wy": true_state.angular_velocity[1],
            "wz": true_state.angular_velocity[2],
            "fuel_mass": true_state.fuel_mass,
            "speed": true_state.speed,
            "altitude": true_state.altitude,
            "tilt_angle": true_state.tilt_angle,
            # Commands
            "throttle": command.throttle,
            "gimbal_y": np.degrees(command.gimbal_y),
            "gimbal_z": np.degrees(command.gimbal_z),
            # Phase
            "phase": phase.name,
        }

        if estimated_state is not None:
            est_euler = estimated_state.euler_angles
            record.update({
                "est_x": estimated_state.position[0],
                "est_y": estimated_state.position[1],
                "est_z": estimated_state.position[2],
                "est_vx": estimated_state.velocity[0],
                "est_vy": estimated_state.velocity[1],
                "est_vz": estimated_state.velocity[2],
                "est_roll": est_euler[0],
                "est_pitch": est_euler[1],
                "est_yaw": est_euler[2],
            })

        self._records.append(record)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._records)

    def clear(self) -> None:
        self._records.clear()
