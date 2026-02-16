# PyroGNC

A 6-DOF (six degrees of freedom) rocket landing simulator implementing guidance, navigation, and control (GNC) for autonomous powered descent and precision landing.

## Features

- **6-DOF Rigid Body Dynamics** — Full translational and rotational physics with quaternion attitude representation and RK4 integration
- **Realistic Engine Model** — Single gimballed engine with throttle limits, gimbal constraints, and fuel consumption via Tsiolkovsky rocket equation
- **Environmental Modeling** — Exponential atmosphere, altitude-dependent wind with gusts, aerodynamic drag and restoring moments
- **Sensor Simulation** — IMU (accelerometer + gyroscope), radar altimeter, GPS (with delay), and fuel gauge, all with configurable noise and biases
- **Extended Kalman Filter** — Fuses noisy sensor data to produce clean state estimates for the controller
- **Cascaded PID Control** — Altitude hold, attitude stabilization, and lateral position correction with anti-windup
- **Flight Phase Management** — Automated phase transitions: coast, entry burn, freefall, suicide burn (hoverslam), terminal guidance, and landing detection
- **Suicide Burn Optimization** — Computes optimal ignition timing based on current state for fuel-efficient landing
- **Telemetry & Visualization** — 3D trajectory plots, 9-panel telemetry dashboard with phase shading, and state estimation error analysis
- **Scenario Testing** — Predefined test scenarios (nominal, high-velocity, windy, low-fuel, off-axis) with batch execution and statistics

## Project Structure

```
PyroGNC/
├── main.py                     # Entry point for single simulation
├── pyproject.toml              # Project metadata
├── requirements.txt            # Python dependencies
├── configs/
│   └── default.yaml            # Rocket, engine, environment, controller parameters
├── pyrognc/
│   ├── __init__.py
│   ├── quaternion.py           # Quaternion math (rotation, conversion, derivatives)
│   ├── state.py                # 13-element state vector representation
│   ├── environment.py          # Gravity, atmosphere, and wind models
│   ├── rocket.py               # Rocket model with force/moment computation
│   ├── integrator.py           # RK4 numerical integration
│   ├── sensors.py              # Noisy sensor simulation (IMU, GPS, altimeter)
│   ├── estimator.py            # Extended Kalman Filter
│   ├── controller.py           # Cascaded PID landing controller
│   ├── guidance.py             # Flight phase logic and suicide burn timing
│   ├── datalog.py              # Telemetry data recording
│   ├── simulator.py            # Main simulation loop
│   ├── visualization.py        # Matplotlib plotting
│   └── scenarios.py            # Test scenarios and batch runner
├── examples/
│   └── run_scenarios.py        # Batch scenario testing script
└── tests/
    ├── test_quaternion.py
    ├── test_state.py
    ├── test_controller.py
    ├── test_sensors.py
    └── test_simulator.py
```

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

### Run a Landing Simulation

```bash
python main.py
```

Add `--wind` for wind disturbances, or `--plot` to display telemetry plots:

```bash
python main.py --wind --plot
```

### Run Test Scenarios

```bash
python examples/run_scenarios.py
```

### Run Unit Tests

```bash
pytest
```

## Configuration

All parameters are defined in `configs/default.yaml`:

| Section | Key Parameters |
|---------|---------------|
| `rocket` | dry_mass, fuel_mass, height, diameter, drag_coefficient |
| `engine` | max_thrust, min_throttle, specific_impulse, gimbal_max |
| `environment` | gravity, air_density, scale_height |
| `controller.pid` | P/I/D gains for altitude, attitude, and lateral axes |
| `sensors` | noise standard deviations, update rates, biases |
| `ekf` | process noise and initial covariance |

## Control Architecture

```
Position Error --> Lateral PID --> Desired Velocity
                                        |
Velocity Error <------------------------+
       |
       v
  Desired Tilt --> Attitude PID --> Gimbal Commands
                                        |
Altitude Error --> Altitude PID --> Throttle Command
                                        |
                   +--------------------+
                   v
            Engine Command --> Physics Engine --> State Update
                                                      |
                                                      v
                                               Sensor Readings
                                                      |
                                                      v
                                                    EKF --> State Estimate
```

## Flight Phases

1. **Coast** — Engine off, ballistic trajectory
2. **Entry Burn** — Full-throttle deceleration from high speed
3. **Freefall** — Unpowered descent after entry burn
4. **Suicide Burn** — Optimal-timing deceleration burn (hoverslam)
5. **Terminal Guidance** — Precision control for final approach
6. **Landed/Crashed** — Terminal state based on impact conditions

## Technical Details

- **State Vector**: 13 elements — position (3), velocity (3), quaternion (4), angular velocity (3), plus fuel mass
- **Integration**: 4th-order Runge-Kutta at configurable timestep (default 20ms)
- **Attitude**: Hamilton quaternions (w, x, y, z) with normalization after each step
- **Inertia**: Approximated as solid cylinder, scaled by mass fraction during fuel burn
- **Sensors**: Rate-limited with configurable noise, bias, and (for GPS) delay
