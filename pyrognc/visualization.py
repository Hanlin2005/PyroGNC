"""Matplotlib-based visualization for post-flight analysis and telemetry."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd


def plot_trajectory_3d(df: pd.DataFrame, target: np.ndarray | None = None) -> plt.Figure:
    """3D trajectory plot."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(df["x"], df["y"], df["z"], "b-", linewidth=1.5, label="Trajectory")
    ax.scatter(*df[["x", "y", "z"]].iloc[0], c="green", s=100, marker="^", label="Start")
    ax.scatter(*df[["x", "y", "z"]].iloc[-1], c="red", s=100, marker="v", label="End")

    if target is not None:
        ax.scatter(*target, c="orange", s=200, marker="x", linewidths=3, label="Target")

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Altitude [m]")
    ax.set_title("Rocket Trajectory")
    ax.legend()

    return fig


def plot_telemetry(df: pd.DataFrame) -> plt.Figure:
    """Multi-panel telemetry dashboard."""
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    t = df["time"]

    # Altitude
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, df["z"], "b-", linewidth=1)
    if "est_z" in df.columns:
        ax1.plot(t, df["est_z"], "r--", linewidth=0.8, alpha=0.7, label="EKF")
        ax1.legend(fontsize=8)
    ax1.set_ylabel("Altitude [m]")
    ax1.set_title("Altitude")
    ax1.grid(True, alpha=0.3)

    # Vertical velocity
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, df["vz"], "b-", linewidth=1)
    ax2.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax2.set_ylabel("Vz [m/s]")
    ax2.set_title("Vertical Velocity")
    ax2.grid(True, alpha=0.3)

    # Horizontal velocity
    ax3 = fig.add_subplot(gs[0, 2])
    h_speed = np.sqrt(df["vx"] ** 2 + df["vy"] ** 2)
    ax3.plot(t, h_speed, "b-", linewidth=1)
    ax3.set_ylabel("Speed [m/s]")
    ax3.set_title("Horizontal Speed")
    ax3.grid(True, alpha=0.3)

    # Position XY
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(df["x"], df["y"], "b-", linewidth=1)
    ax4.scatter(df["x"].iloc[0], df["y"].iloc[0], c="green", s=60, marker="^", zorder=5)
    ax4.scatter(df["x"].iloc[-1], df["y"].iloc[-1], c="red", s=60, marker="v", zorder=5)
    ax4.set_xlabel("X [m]")
    ax4.set_ylabel("Y [m]")
    ax4.set_title("Ground Track")
    ax4.set_aspect("equal")
    ax4.grid(True, alpha=0.3)

    # Attitude (Euler angles)
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(t, df["roll"], label="Roll", linewidth=0.8)
    ax5.plot(t, df["pitch"], label="Pitch", linewidth=0.8)
    ax5.plot(t, df["yaw"], label="Yaw", linewidth=0.8)
    ax5.set_ylabel("Angle [deg]")
    ax5.set_title("Attitude")
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)

    # Tilt angle
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.plot(t, df["tilt_angle"], "r-", linewidth=1)
    ax6.axhline(5, color="k", linewidth=0.5, linestyle="--", label="Max landing tilt")
    ax6.set_ylabel("Tilt [deg]")
    ax6.set_title("Tilt Angle")
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)

    # Throttle
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.plot(t, df["throttle"] * 100, "r-", linewidth=1)
    ax7.set_ylabel("Throttle [%]")
    ax7.set_xlabel("Time [s]")
    ax7.set_title("Throttle")
    ax7.set_ylim(-5, 105)
    ax7.grid(True, alpha=0.3)

    # Gimbal angles
    ax8 = fig.add_subplot(gs[2, 1])
    ax8.plot(t, df["gimbal_y"], label="Pitch gimbal", linewidth=0.8)
    ax8.plot(t, df["gimbal_z"], label="Yaw gimbal", linewidth=0.8)
    ax8.set_ylabel("Gimbal [deg]")
    ax8.set_xlabel("Time [s]")
    ax8.set_title("Gimbal Angles")
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)

    # Fuel mass
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.plot(t, df["fuel_mass"], "g-", linewidth=1)
    ax9.set_ylabel("Fuel [kg]")
    ax9.set_xlabel("Time [s]")
    ax9.set_title("Fuel Remaining")
    ax9.grid(True, alpha=0.3)

    # Color background by flight phase
    phase_colors = {
        "COAST": "#e0e0ff",
        "ENTRY_BURN": "#ffe0e0",
        "FREEFALL": "#f0f0f0",
        "SUICIDE_BURN": "#ffe0c0",
        "TERMINAL": "#e0ffe0",
        "LANDED": "#c0ffc0",
        "CRASHED": "#ffc0c0",
    }

    for ax in [ax1, ax2, ax3, ax5, ax6, ax7, ax8, ax9]:
        _shade_phases(ax, df, phase_colors)

    fig.suptitle("PyroGNC Telemetry Dashboard", fontsize=14, fontweight="bold")
    return fig


def _shade_phases(ax: plt.Axes, df: pd.DataFrame, colors: dict) -> None:
    """Shade background by flight phase."""
    phases = df["phase"].values
    times = df["time"].values
    ylim = ax.get_ylim()

    i = 0
    while i < len(phases):
        phase = phases[i]
        start = times[i]
        while i < len(phases) and phases[i] == phase:
            i += 1
        end = times[i - 1]
        color = colors.get(phase, "#ffffff")
        ax.axvspan(start, end, alpha=0.15, color=color)

    ax.set_ylim(ylim)


def plot_estimation_error(df: pd.DataFrame) -> plt.Figure:
    """Plot state estimation errors (true vs EKF)."""
    if "est_x" not in df.columns:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No estimation data", ha="center", va="center")
        return fig

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    t = df["time"]

    # Position errors
    axes[0, 0].plot(t, df["x"] - df["est_x"], label="X err", linewidth=0.8)
    axes[0, 0].plot(t, df["y"] - df["est_y"], label="Y err", linewidth=0.8)
    axes[0, 0].plot(t, df["z"] - df["est_z"], label="Z err", linewidth=0.8)
    axes[0, 0].set_ylabel("Position Error [m]")
    axes[0, 0].set_title("Position Estimation Error")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    # Velocity errors
    axes[0, 1].plot(t, df["vx"] - df["est_vx"], label="Vx err", linewidth=0.8)
    axes[0, 1].plot(t, df["vy"] - df["est_vy"], label="Vy err", linewidth=0.8)
    axes[0, 1].plot(t, df["vz"] - df["est_vz"], label="Vz err", linewidth=0.8)
    axes[0, 1].set_ylabel("Velocity Error [m/s]")
    axes[0, 1].set_title("Velocity Estimation Error")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    # Attitude errors
    axes[1, 0].plot(t, df["roll"] - df["est_roll"], label="Roll err", linewidth=0.8)
    axes[1, 0].plot(t, df["pitch"] - df["est_pitch"], label="Pitch err", linewidth=0.8)
    axes[1, 0].plot(t, df["yaw"] - df["est_yaw"], label="Yaw err", linewidth=0.8)
    axes[1, 0].set_ylabel("Attitude Error [deg]")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_title("Attitude Estimation Error")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    # Overall position error magnitude
    pos_err = np.sqrt(
        (df["x"] - df["est_x"]) ** 2
        + (df["y"] - df["est_y"]) ** 2
        + (df["z"] - df["est_z"]) ** 2
    )
    axes[1, 1].plot(t, pos_err, "r-", linewidth=1)
    axes[1, 1].set_ylabel("Position Error [m]")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_title("Total Position Error")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("State Estimation Errors", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig
