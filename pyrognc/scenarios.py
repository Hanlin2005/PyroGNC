"""Predefined test scenarios and batch simulation runner."""

from __future__ import annotations

import copy
import numpy as np
from typing import Any

from pyrognc.simulator import Simulator


# Scenario definitions: each overrides specific config values
SCENARIOS: dict[str, dict[str, Any]] = {
    "nominal_vertical": {
        "description": "Vertical descent from 5km, minimal horizontal velocity",
        "initial_conditions": {
            "position": [0.0, 0.0, 5000.0],
            "velocity": [0.0, 0.0, -80.0],
            "orientation": [1.0, 0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
        },
    },
    "high_velocity": {
        "description": "Landing from high horizontal and vertical velocity",
        "initial_conditions": {
            "position": [2000.0, 1000.0, 8000.0],
            "velocity": [-150.0, -80.0, -200.0],
            "orientation": [1.0, 0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
        },
        "rocket": {"fuel_mass": 5000.0},
    },
    "windy": {
        "description": "Nominal descent with constant wind and gusts",
        "initial_conditions": {
            "position": [300.0, 100.0, 3000.0],
            "velocity": [-30.0, -10.0, -60.0],
            "orientation": [1.0, 0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
        },
        "wind": {
            "constant": [15.0, 8.0, 0.0],
            "gust_amplitude": 10.0,
            "gust_frequency": 0.15,
        },
    },
    "low_fuel": {
        "description": "Very limited fuel margin",
        "initial_conditions": {
            "position": [200.0, 50.0, 2000.0],
            "velocity": [-20.0, -5.0, -50.0],
            "orientation": [1.0, 0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
        },
        "rocket": {"fuel_mass": 1500.0},
    },
    "off_axis": {
        "description": "Initial tilt with angular velocity perturbation",
        "initial_conditions": {
            "position": [400.0, 200.0, 4000.0],
            "velocity": [-40.0, -15.0, -70.0],
            "orientation": [0.9962, 0.05, 0.06, 0.02],
            "angular_velocity": [0.02, -0.03, 0.01],
        },
    },
}


def deep_update(base: dict, overrides: dict) -> dict:
    """Recursively merge overrides into base config."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def run_scenario(
    base_config: dict,
    scenario_name: str,
    verbose: bool = True,
) -> dict:
    """Run a single predefined scenario."""
    if scenario_name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_name}. Available: {list(SCENARIOS.keys())}")

    scenario = SCENARIOS[scenario_name]
    config = deep_update(base_config, scenario)

    if verbose:
        print(f"\n{'='*60}")
        print(f"Scenario: {scenario_name}")
        print(f"  {scenario.get('description', '')}")
        print(f"{'='*60}")

    sim = Simulator(config)

    # Apply wind if specified
    wind = scenario.get("wind")
    if wind:
        sim.set_wind(
            constant=np.array(wind.get("constant", [0, 0, 0])),
            gust_amplitude=wind.get("gust_amplitude", 0),
            gust_frequency=wind.get("gust_frequency", 0.1),
        )

    result = sim.run(verbose=verbose)
    result["scenario"] = scenario_name
    return result


def run_batch(
    base_config: dict,
    scenario_names: list[str] | None = None,
    num_trials: int = 1,
    verbose: bool = False,
) -> list[dict]:
    """Run multiple scenarios, optionally with repeated trials."""
    if scenario_names is None:
        scenario_names = list(SCENARIOS.keys())

    results = []
    for name in scenario_names:
        for trial in range(num_trials):
            result = run_scenario(base_config, name, verbose=verbose)
            result["trial"] = trial
            results.append(result)

    return results


def print_batch_summary(results: list[dict]) -> None:
    """Print summary statistics for batch runs."""
    import pandas as pd

    df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("BATCH SIMULATION SUMMARY")
    print("=" * 70)

    for scenario, group in df.groupby("scenario"):
        n = len(group)
        success_rate = group["success"].mean() * 100
        print(f"\n  {scenario} ({n} trials):")
        print(f"    Success rate:     {success_rate:5.1f}%")
        print(f"    Avg pos error:    {group['position_error_m'].mean():6.2f} m")
        print(f"    Avg landing Vz:   {group['vertical_speed_mps'].mean():6.2f} m/s")
        print(f"    Avg landing Vh:   {group['horizontal_speed_mps'].mean():6.2f} m/s")
        print(f"    Avg tilt:         {group['tilt_angle_deg'].mean():6.2f} deg")
        print(f"    Avg fuel left:    {group['fuel_remaining_kg'].mean():6.1f} kg")
        print(f"    Avg time:         {group['time_s'].mean():6.1f} s")

    total_success = df["success"].mean() * 100
    print(f"\n  Overall success rate: {total_success:.1f}%")
    print("=" * 70)
