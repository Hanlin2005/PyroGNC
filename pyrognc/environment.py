"""Environmental models: gravity, atmosphere, and wind."""

import numpy as np
from numpy.typing import NDArray


class Environment:
    """Models gravity, atmospheric density, and wind disturbances."""

    def __init__(
        self,
        gravity: float = 9.80665,
        air_density_sea_level: float = 1.225,
        scale_height: float = 8500.0,
    ):
        self.gravity = gravity
        self.rho0 = air_density_sea_level
        self.scale_height = scale_height

        # Wind model parameters
        self._wind_constant: NDArray = np.zeros(3)
        self._wind_gust_amplitude: float = 0.0
        self._wind_gust_frequency: float = 0.1

    def gravity_force(self, mass: float) -> NDArray:
        """Gravitational force in inertial frame (z-up)."""
        return np.array([0.0, 0.0, -mass * self.gravity])

    def air_density(self, altitude: float) -> float:
        """Exponential atmosphere model."""
        if altitude < 0:
            altitude = 0.0
        return self.rho0 * np.exp(-altitude / self.scale_height)

    def wind_velocity(self, altitude: float, time: float) -> NDArray:
        """Wind velocity in inertial frame [m/s]."""
        gust = self._wind_gust_amplitude * np.array([
            np.sin(2 * np.pi * self._wind_gust_frequency * time),
            np.cos(2 * np.pi * self._wind_gust_frequency * time * 0.7),
            0.0,
        ])
        # Wind increases with altitude (simple log profile)
        altitude_factor = np.log1p(max(altitude, 0.0) / 10.0) / np.log1p(100.0)
        return self._wind_constant * altitude_factor + gust

    def set_wind(
        self,
        constant: NDArray | None = None,
        gust_amplitude: float = 0.0,
        gust_frequency: float = 0.1,
    ) -> None:
        """Configure wind model."""
        if constant is not None:
            self._wind_constant = np.asarray(constant, dtype=float)
        self._wind_gust_amplitude = gust_amplitude
        self._wind_gust_frequency = gust_frequency
