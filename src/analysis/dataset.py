"""Batch runner for BB84 Experiments E1-E6 across multiple random seeds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.bb84.engine import run_experiment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "experiment_config.json"
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "data" / "experiments"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_SEEDS: list[int] = list(range(101, 121))


def load_experiment_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load experiment suite configuration from JSON."""
    target = config_path or DEFAULT_CONFIG_PATH
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _classify_scenario(eve_enabled: bool, intercept_fraction: float, noise_level: float) -> str:
    """Assign ground-truth scenario class for supervised ML analysis."""
    if eve_enabled and intercept_fraction > 0.0:
        return "intercept_resend"
    if noise_level > 0.0:
        return "noisy_channel"
    return "ideal"


def _build_experiment_specs(
    noise_levels: list[float],
    intercept_fractions: list[float],
) -> list[dict[str, Any]]:
    """Build parameter specifications for Experiments E1 through E6."""
    specs: list[dict[str, Any]] = [
        {
            "experiment_id": "E1",
            "description": "Eve off, 0% noise (ideal)",
            "eve_enabled": False,
            "intercept_fraction": 0.0,
            "noise_level": 0.0,
        },
        {
            "experiment_id": "E2",
            "description": "Eve on, 25% intercept, 0% noise",
            "eve_enabled": True,
            "intercept_fraction": 0.25,
            "noise_level": 0.0,
        },
        {
            "experiment_id": "E3",
            "description": "Eve on, 50% intercept, 0% noise",
            "eve_enabled": True,
            "intercept_fraction": 0.50,
            "noise_level": 0.0,
        },
        {
            "experiment_id": "E4",
            "description": "Eve on, 100% intercept, 0% noise",
            "eve_enabled": True,
            "intercept_fraction": 1.00,
            "noise_level": 0.0,
        },
    ]

    for noise in noise_levels:
        specs.append(
            {
                "experiment_id": "E5",
                "description": f"Eve off, {noise * 100:.0f}% noise",
                "eve_enabled": False,
                "intercept_fraction": 0.0,
                "noise_level": float(noise),
            }
        )

    for intercept in intercept_fractions:
        for noise in noise_levels:
            specs.append(
                {
                    "experiment_id": "E6",
                    "description": (
                        f"Eve on ({intercept * 100:.0f}% intercept), "
                        f"{noise * 100:.0f}% noise"
                    ),
                    "eve_enabled": True,
                    "intercept_fraction": float(intercept),
                    "noise_level": float(noise),
                }
            )

    return specs


def generate_experiment_dataset(
    seeds: list[int] | None = None,
    n_bits: int = 1000,
    sample_fraction: float = 0.2,
    qber_threshold: float = 11.0,
    noise_levels: list[float] | None = None,
    intercept_fractions: list[float] | None = None,
) -> pd.DataFrame:
    """Run Experiments E1-E6 across all provided random seeds and return a DataFrame."""
    active_seeds = list(seeds) if seeds is not None else list(DEFAULT_SEEDS)
    active_noise = noise_levels if noise_levels is not None else [0.02, 0.06, 0.12]
    active_intercepts = (
        intercept_fractions if intercept_fractions is not None else [0.25, 0.5, 1.0]
    )

    specs = _build_experiment_specs(active_noise, active_intercepts)
    records: list[dict[str, Any]] = []

    for spec in specs:
        for seed in active_seeds:
            result = run_experiment(
                n_bits=n_bits,
                eve_enabled=spec["eve_enabled"],
                intercept_fraction=spec["intercept_fraction"],
                noise_level=spec["noise_level"],
                sample_fraction=sample_fraction,
                qber_threshold=qber_threshold,
                seed=seed,
            )
            row = result.to_dict()
            row["experiment_id"] = spec["experiment_id"]
            row["description"] = spec["description"]
            row["scenario_label"] = _classify_scenario(
                spec["eve_enabled"],
                spec["intercept_fraction"],
                spec["noise_level"],
            )
            records.append(row)

    return pd.DataFrame(records)


def summarize_experiments(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-experiment summary statistics (mean/std QBER and status counts)."""
    summary = (
        df.groupby(["experiment_id", "eve_enabled", "intercept_fraction", "noise_level"], as_index=False)
        .agg(
            runs=("seed", "count"),
            mean_qber=("qber_percent", "mean"),
            std_qber=("qber_percent", "std"),
            min_qber=("qber_percent", "min"),
            max_qber=("qber_percent", "max"),
            mean_sifted_ratio=("sifted_ratio", "mean"),
            accept_rate=("status", lambda s: float((s == "ACCEPT").mean() * 100.0)),
        )
        .sort_values(["experiment_id", "intercept_fraction", "noise_level"])
    )
    return summary.reset_index(drop=True)


def save_dataset_csv(
    df: pd.DataFrame,
    output_path: Path | None = None,
) -> Path:
    """Save the experiment DataFrame to CSV, creating parent directories if needed."""
    target = output_path or (DEFAULT_EXPERIMENTS_DIR / "bb84_experiments_e1_e6.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def save_qber_plot(df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Generate and save a mean QBER bar chart across Experiments E1-E6."""
    target = output_path or (DEFAULT_REPORTS_DIR / "qber_experiments_e1_e6.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    grouped = (
        df.groupby("experiment_id")["qber_percent"]
        .agg(["mean", "std"])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(
        grouped["experiment_id"],
        grouped["mean"],
        yerr=grouped["std"].fillna(0.0),
        capsize=4,
        color="#2563eb",
        alpha=0.85,
    )
    ax.axhline(11.0, color="#dc2626", linestyle="--", linewidth=1.5, label="11% QBER Threshold")
    ax.set_title("Mean QBER (%) Across BB84 Experiments E1-E6")
    ax.set_xlabel("Experiment")
    ax.set_ylabel("QBER (%)")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def main() -> None:
    """CLI entry point to run Experiments E1-E6 and export CSV + summary plot."""
    config = load_experiment_config()
    exp_cfg = config.get("experiments", {})
    suite = exp_cfg.get("suite", {})
    seeds = exp_cfg.get("seeds", DEFAULT_SEEDS)
    n_bits = int(exp_cfg.get("n_bits", 1000))
    sample_fraction = float(exp_cfg.get("sample_fraction", 0.2))
    qber_threshold = float(exp_cfg.get("qber_threshold", 11.0))
    noise_levels = suite.get("E5", {}).get("noise_levels", [0.02, 0.06, 0.12])
    intercept_fractions = suite.get("E6", {}).get("intercept_fractions", [0.25, 0.5, 1.0])

    df = generate_experiment_dataset(
        seeds=seeds,
        n_bits=n_bits,
        sample_fraction=sample_fraction,
        qber_threshold=qber_threshold,
        noise_levels=noise_levels,
        intercept_fractions=intercept_fractions,
    )
    csv_path = save_dataset_csv(df)
    plot_path = save_qber_plot(df)
    summary = summarize_experiments(df)

    print(f"Saved {len(df)} experiment rows to {csv_path}")
    print(f"Saved QBER summary plot to {plot_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
