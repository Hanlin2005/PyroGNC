#!/usr/bin/env python3
"""Run all predefined test scenarios."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from pyrognc.scenarios import run_batch, print_batch_summary, SCENARIOS


def main():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    print("Available scenarios:")
    for name, scenario in SCENARIOS.items():
        print(f"  {name}: {scenario.get('description', '')}")
    print()

    results = run_batch(config, num_trials=3, verbose=False)
    print_batch_summary(results)


if __name__ == "__main__":
    main()
