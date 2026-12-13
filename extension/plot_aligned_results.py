#!/usr/bin/env python3
"""Plot results from eval_gate_pareto_aligned_test.csv or eval_gate_pareto_aligned_tiers_test.csv."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TIER_ORDER = [
    "all_users",
    "niche_top5",
    "niche_top10",
    "niche_top20",
    "balanced",
    "popular_top20",
    "popular_top10",
    "popular_top5",
]

METHOD_LABELS = {
    "unsteered": "Unsteered (α=0)",
    "global": "Global PopSteer",
    "gate": "Gate (w_cal=2.0)",
}

METHOD_COLORS = {
    "unsteered": "C0",
    "global": "C1",
    "gate": "C2",
}


def plot_overall(df: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        ("NDCG@10", "NDCG@10 (↑ better)"),
        ("Recall@10", "Recall@10 (↑ better)"),
        ("Mean_JSD", "Mean JSD (↓ better)"),
        ("PCE", "PCE (↓ better)"),
        ("Gini@10", "Gini@10 (↓ more even)"),
        ("Coverage@10", "Coverage@10 (↑ broader)"),
    ]
    methods = [m for m in ["unsteered", "global", "gate"] if m in df["method"].values]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    x = np.arange(len(methods))
    colors = [METHOD_COLORS.get(m, f"C{i}") for i, m in enumerate(methods)]

    for ax, (col, title) in zip(axes, metrics):
        vals = [float(df[df["method"] == m][col].iloc[0]) for m in methods]
        bars = ax.bar(x, vals, width=0.55, color=colors)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=12, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("PopSteer Test Evaluation: Unsteered vs. Global vs. Gate", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_by_tier(df: pd.DataFrame, out_path: Path) -> None:
    tiers = [t for t in TIER_ORDER if t in df["user_tier"].values]
    methods = [m for m in ["unsteered", "global", "gate"] if m in df["method"].values]
    panels = [
        ("NDCG@10", "NDCG@10 by User Tier (↑ better)"),
        ("Mean_JSD", "Mean JSD by User Tier (↓ better)"),
        ("PCE", "PCE by User Tier (↓ better)"),
        ("Gini@10", "Gini@10 by User Tier (↓ more even)"),
        ("Coverage@10", "Coverage@10 by User Tier (↑ broader)"),
        ("rec_popular_share@10", "Popular Item Share@10 by Tier"),
    ]
    available_panels = [(c, t) for c, t in panels if c in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    axes = axes.flatten()
    x = np.arange(len(tiers))
    width = 0.25

    for ax, (col, title) in zip(axes, available_panels):
        for i, m in enumerate(methods):
            sub = df[df["method"] == m].set_index("user_tier").reindex(tiers)
            vals = sub[col].to_numpy(dtype=float)
            offset = (i - (len(methods) - 1) / 2) * width
            ax.bar(
                x + offset,
                vals,
                width=width,
                color=METHOD_COLORS.get(m, f"C{i}"),
                label=METHOD_LABELS.get(m, m),
            )

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(tiers, rotation=25, ha="right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("PopSteer Test Evaluation by User Tier", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot aligned evaluation CSV results.")
    parser.add_argument("--csv_path", type=Path, required=True)
    parser.add_argument(
        "--out_path",
        type=Path,
        default=Path("dataset/ml-1m/results/aligned_eval_plot.png"),
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    if "user_tier" in df.columns:
        plot_by_tier(df, args.out_path)
    else:
        plot_overall(df, args.out_path)
    print(f"Saved plot -> {args.out_path}")


if __name__ == "__main__":
    main()