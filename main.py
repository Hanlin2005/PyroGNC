#!/usr/bin/env python3
"""PyroGNC - 6-DOF Rocket Landing Simulator.

Run a single landing simulation with the default configuration and
display results.
"""

import sys
from pathlib import Path

import yaml
import numpy as np

from pyrognc.simulator import Simulator
from pyrognc.visualization import plot_trajectory_3d, plot_telemetry, plot_estimation_error


def main():
    config_path = Path(__file__).parent / "configs" / "default.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    print("PyroGNC - 6-DOF Rocket Landing Simulator")
    print("=" * 45)

    sim = Simulator(config)

    # Optional: add wind disturbance
    if "--wind" in sys.argv:
        sim.set_wind(
            constant=np.array([10.0, 5.0, 0.0]),
            gust_amplitude=8.0,
            gust_frequency=0.12,
        )
        print("Wind enabled: 10 m/s constant + 8 m/s gusts")

    result = sim.run(verbose=True)

    # Generate plots if matplotlib display is available
    if "--plot" in sys.argv:
        df = sim.logger.to_dataframe()
        target = np.array(config["simulation"]["target_position"])

        plot_trajectory_3d(df, target)
        plot_telemetry(df)
        plot_estimation_error(df)

        import matplotlib.pyplot as plt
        plt.show()

    return 0 if result.get("success") else 1


if __name__ == "__main__":
    sys.exit(main())
