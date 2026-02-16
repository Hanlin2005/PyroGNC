#!/usr/bin/env python3
"""Run a single landing simulation with the default configuration."""

import sys
from pathlib import Path

# Allow running from the examples directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend

from pyrognc.simulator import Simulator
from pyrognc.visualization import plot_trajectory_3d, plot_telemetry, plot_estimation_error
import numpy as np


def main():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    sim = Simulator(config)
    sim.set_wind(constant=np.array([5.0, 2.0, 0.0]), gust_amplitude=3.0)

    print("Starting 6-DOF rocket landing simulation...")
    print(f"  Initial position: {sim.state.position}")
    print(f"  Initial velocity: {sim.state.velocity}")
    print(f"  Fuel: {sim.state.fuel_mass:.0f} kg")
    print()

    result = sim.run(verbose=True)

    # Generate plots
    df = sim.logger.to_dataframe()

    target = np.array(config["simulation"]["target_position"])
    fig1 = plot_trajectory_3d(df, target=target)
    fig1.savefig("trajectory_3d.png", dpi=150, bbox_inches="tight")
    print("\nSaved trajectory_3d.png")

    fig2 = plot_telemetry(df)
    fig2.savefig("telemetry.png", dpi=150, bbox_inches="tight")
    print("Saved telemetry.png")

    fig3 = plot_estimation_error(df)
    fig3.savefig("estimation_error.png", dpi=150, bbox_inches="tight")
    print("Saved estimation_error.png")

    # Save data
    df.to_csv("flight_data.csv", index=False)
    print("Saved flight_data.csv")


if __name__ == "__main__":
    main()
