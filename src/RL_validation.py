"""Industry-standard baseline evaluation.

Runs the standard multi-zone autoclave cycle through the 1D environment and
reports the resulting cure and temperature metrics.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from Rl_Gym_compo import (  # noqa: E402
    CompositeCuringEnv,
    get_industry_standard_multizone,
    rollout_policy,
)


def evaluate_industry_standard():
    """Run and analyse the industry-standard cycle."""
    print("\n" + "=" * 80)
    print("INDUSTRY STANDARD BASELINE EVALUATION")
    print("=" * 80)
    print("\nCycle profile:")
    print("  0-2400s (40 min):   Ramp 2 °C/min to 80 °C")
    print("  2400-4200s (30 min): Hold 80 °C")
    print("  4200-6600s (40 min): Ramp 3 °C/min to 150 °C")
    print("  6600-13200s (110 min): Hold 150 °C")
    print("  >13200s: Cool at 2 °C/min")

    env = CompositeCuringEnv(
        thickness=0.015,
        nx=21,
        dt_step=10.0,
        max_time=14400,  # 4 hours
        H_reaction=500000.0,
        k0=8.5e4,
        Ea=67600.0,
        n_order=1.6,
    )

    print("\n" + "-" * 80)
    print("Running simulation...")
    print("-" * 80)

    history, total_reward, success = rollout_policy(
        env,
        get_industry_standard_multizone,
        max_steps=env.max_steps,
    )

    t = np.asarray(history["t"], dtype=float)
    t_surface = np.asarray(history["T_surface"], dtype=float)
    t_center = np.asarray(history["T_center"], dtype=float)
    t_tool_plate = np.asarray(history["T_tool_plate"], dtype=float)
    t_air_tool = np.asarray(history["T_air_tool"], dtype=float)
    alpha_center = np.asarray(history["alpha_center"], dtype=float)

    if len(t) == 0:
        raise RuntimeError("Baseline rollout produced no history.")

    cycle_time_min = t[-1] / 60.0
    t_center_max_c = np.max(t_center) - 273.15
    t_surface_max_c = np.max(t_surface) - 273.15
    thermal_lag = t_surface - t_center
    thermal_lag_max = np.max(thermal_lag)
    thermal_lag_min = np.min(thermal_lag)
    alpha_final_center = alpha_center[-1]

    idx_90 = np.where(alpha_center >= 0.90)[0]
    idx_95 = np.where(alpha_center >= 0.95)[0]
    time_to_90 = t[idx_90[0]] / 60.0 if len(idx_90) else None
    time_to_95 = t[idx_95[0]] / 60.0 if len(idx_95) else None

    temperature_limit_k = 453.15  # 180 °C
    exceeded_limit = bool(np.any(t_center > temperature_limit_k))

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"\n{'Rollout duration':.<40} {cycle_time_min:>12.1f} min")
    print(
        f"{' Time to 90% centre cure':.<40} "
        f"{time_to_90:>12.1f} min" if time_to_90 is not None else " Time to 90% centre cure: not reached"
    )
    print(
        f"{' Time to 95% centre cure':.<40} "
        f"{time_to_95:>12.1f} min" if time_to_95 is not None else " Time to 95% centre cure: not reached"
    )

    print(f"\n{'TEMPERATURE PROFILE':.<40}")
    print(f"{' Tool-side air (max)':.<40} {np.max(t_air_tool) - 273.15:>12.1f} °C")
    print(f"{' Tool plate (max)':.<40} {np.max(t_tool_plate) - 273.15:>12.1f} °C")
    print(f"{' Surface (max)':.<40} {t_surface_max_c:>12.1f} °C")
    print(f"{' Centre (max)':.<40} {t_center_max_c:>12.1f} °C")
    print(f"{' Thermal lag (peak)':.<40} {thermal_lag_max:>12.1f} K")
    print(f"{' Thermal lag (min)':.<40} {thermal_lag_min:>12.1f} K")

    print(f"\n{'CURE STATE':.<40}")
    print(f"{' Centre cure, final':.<40} {alpha_final_center:>12.3f}")
    print(f"{' Success (centre cure >= 0.95)':.<40} {'YES' if success else 'NO':>12}")

    print(f"\n{'SAFETY':.<40}")
    print(f"{' Centre exceeds 180 °C':.<40} {'YES' if exceeded_limit else 'NO':>12}")
    gradient = "GOOD" if thermal_lag_max < 20 else "MARGINAL" if thermal_lag_max < 30 else "POOR"
    print(f"{' Thermal-gradient control':.<40} {gradient:>12}")
    print(f"\n{'REWARD':.<40} {total_reward:>12.2f}")

    print("\n" + "=" * 80)
    print("ASSESSMENT")
    print("=" * 80)
    if success and not exceeded_limit:
        print("Industry-standard cycle: safe and effective in this model.")
        print(f"Safety margin: {180.0 - t_center_max_c:.1f} °C")
    elif success and exceeded_limit:
        print("Industry-standard cycle: reaches the cure target but exceeds the temperature limit.")
    else:
        print("Industry-standard cycle: does not reach 95% centre cure in the rollout window.")

    return {
        "cycle_time_min": cycle_time_min,
        "T_center_max": np.max(t_center),
        "T_surface_max": np.max(t_surface),
        "thermal_lag_max": thermal_lag_max,
        "alpha_final": alpha_final_center,
        "success": success,
        "exceeded_limit": exceeded_limit,
        "reward": total_reward,
        "history": history,
        "t": t,
        "T_center": t_center,
        "T_surface": t_surface,
        "T_tool_plate": t_tool_plate,
        "T_air_tool": t_air_tool,
        "alpha_center": alpha_center,
    }


def plot_baseline(results, output_path="baseline_industry_standard.png", show=False):
    """Save a four-panel baseline plot and optionally display it."""
    t_min = results["t"] / 60.0
    t_center_c = results["T_center"] - 273.15
    t_surface_c = results["T_surface"] - 273.15
    t_air_tool_c = results["T_air_tool"] - 273.15
    alpha = results["alpha_center"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.plot(t_min, t_air_tool_c, "k--", linewidth=2, label="Tool-side air setpoint", alpha=0.7)
    ax.plot(t_min, t_surface_c, "b-", linewidth=2, label="Surface")
    ax.plot(t_min, t_center_c, "r-", linewidth=2.5, label="Centre")
    ax.axhline(180, color="red", linestyle=":", alpha=0.5, label="180 °C limit")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Temperature [°C]")
    ax.set_title("Industry standard: temperature profile", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t_min, alpha, "g-", linewidth=2.5)
    ax.axhline(0.95, color="orange", linestyle="--", alpha=0.7, label="95% centre-cure target")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Centre degree of cure")
    ax.set_title("Centre cure progress", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(t_min, t_surface_c - t_center_c, "purple", linewidth=2)
    ax.axhline(10, color="orange", linestyle="--", alpha=0.5, label="10 K reference")
    ax.axhline(0, color="k", linestyle="-", alpha=0.2)
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Surface - centre temperature [K]")
    ax.set_title("Thermal gradient", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.axis("off")
    summary = "\n".join(
        [
            "BASELINE SUMMARY",
            "",
            f"Rollout duration: {results['cycle_time_min']:.1f} min",
            f"Final centre cure: {results['alpha_final']:.3f}",
            f"Success: {'YES' if results['success'] else 'NO'}",
            f"Maximum centre temperature: {results['T_center_max'] - 273.15:.1f} °C",
            f"Safety limit exceeded: {'YES' if results['exceeded_limit'] else 'NO'}",
            f"Peak thermal lag: {results['thermal_lag_max']:.1f} K",
        ]
    )
    ax.text(
        0.05,
        0.5,
        summary,
        fontsize=11,
        family="monospace",
        verticalalignment="center",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot: {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="baseline_industry_standard.png")
    parser.add_argument("--show", action="store_true", help="Also open the plot window")
    args = parser.parse_args()

    results = evaluate_industry_standard()
    plot_baseline(results, output_path=args.output, show=args.show)


if __name__ == "__main__":
    main()
