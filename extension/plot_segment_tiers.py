#!/usr/bin/env python3
"""Visualize nested 5/10/20% tier results with per-tier Gini Index & Item Coverage."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_ORDER = ["no_steering", "global_steering", "personalized_steering"]
METHOD_LABELS = {
    "no_steering": "No Steering",
    "global_steering": "Global Steering",
    "personalized_steering": "Personalized Gate",
}
METHOD_COLORS = {
    "no_steering": "#6c757d",
    "global_steering": "#2b6cb0",
    "personalized_steering": "#d97706",
}

TIER_ORDER = [
    "niche_top5",
    "niche_top10",
    "niche_top20",
    "balanced",
    "popular_top20",
    "popular_top10",
    "popular_top5",
]
TIER_LABELS = {
    "niche_top5": "Niche\nTop 5%",
    "niche_top10": "Niche\nTop 10%",
    "niche_top20": "Niche\nTop 20%",
    "balanced": "Balanced\n(Mid 60%)",
    "popular_top20": "Popular\nTop 20%",
    "popular_top10": "Popular\nTop 10%",
    "popular_top5": "Popular\nTop 5%",
}


def detect_top_k(df: pd.DataFrame) -> int:
    for col in df.columns:
        if col.startswith("NDCG@"):
            return int(col.split("@", 1)[1])
    return 10


def _grouped_tier_bars(
    ax,
    sub_df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    top_k: int,
    fmt: str = "{:.3f}",
) -> None:
    x = np.arange(len(TIER_ORDER))
    width = 0.25
    for i, method in enumerate(METHOD_ORDER):
        m_df = sub_df[sub_df["steering_type"] == method]
        vals = m_df[metric_col].to_numpy(dtype=float)
        bars = ax.bar(
            x + (i - 1) * width,
            vals,
            width,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + max(float(np.nanmax(vals)) * 0.015, 0.002),
                    fmt.format(v),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                )
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([TIER_LABELS[t] for t in TIER_ORDER], fontsize=8)
    ax.set_ylabel(ylabel)
    max_v = float(np.nanmax(sub_df[metric_col].to_numpy(dtype=float)))
    ax.set_ylim(0, max(max_v * 1.18, 0.01))
    ax.grid(axis="y", alpha=0.3)
    _ = top_k


def plot_all_tier_and_catalog_metrics(df: pd.DataFrame, out_path: Path, top_k: int) -> None:
    sub_df = df[df["user_tier"].isin(TIER_ORDER)].copy()
    sub_df["steering_type"] = pd.Categorical(
        sub_df["steering_type"], categories=METHOD_ORDER, ordered=True
    )
    sub_df["user_tier"] = pd.Categorical(
        sub_df["user_tier"], categories=TIER_ORDER, ordered=True
    )
    sub_df = sub_df.sort_values(["user_tier", "steering_type"])

    fig, axes = plt.subplots(2, 3, figsize=(22, 11))

    # 1. NDCG@K per user tier
    _grouped_tier_bars(
        axes[0, 0],
        sub_df,
        f"NDCG@{top_k}",
        f"Ranking Accuracy: NDCG@{top_k} by User Tier (↑)",
        f"NDCG@{top_k}",
        top_k,
        fmt="{:.3f}",
    )
    axes[0, 0].legend(frameon=True, fontsize=8)

    # 2. Mean_JSD per user tier
    _grouped_tier_bars(
        axes[0, 1],
        sub_df,
        "Mean_JSD",
        "User Calibration Error: Mean JSD by User Tier (↓)",
        "Mean JSD",
        top_k,
        fmt="{:.3f}",
    )

    # 3. Item Coverage@K per user tier
    cov_tier_col = f"Coverage@{top_k}"
    if cov_tier_col in sub_df.columns:
        _grouped_tier_bars(
            axes[0, 2],
            sub_df,
            cov_tier_col,
            f"Item Coverage@{top_k} by User Tier (↑)",
            f"Coverage@{top_k}",
            top_k,
            fmt="{:.3f}",
        )
    else:
        axes[0, 2].text(
            0.5,
            0.5,
            f"Re-run eval_segments_tiers.py to generate {cov_tier_col}",
            ha="center",
            va="center",
            transform=axes[0, 2].transAxes,
        )
        axes[0, 2].set_axis_off()

    # 4. Gini Index@K per user tier
    gini_tier_col = f"Gini@{top_k}"
    if gini_tier_col in sub_df.columns:
        _grouped_tier_bars(
            axes[1, 0],
            sub_df,
            gini_tier_col,
            f"Gini Index@{top_k} by User Tier (↓ = More Even)",
            f"Gini@{top_k}",
            top_k,
            fmt="{:.3f}",
        )
    else:
        axes[1, 0].text(
            0.5,
            0.5,
            f"Re-run eval_segments_tiers.py to generate {gini_tier_col}",
            ha="center",
            va="center",
            transform=axes[1, 0].transAxes,
        )
        axes[1, 0].set_axis_off()

    # 5. Recommended Item Band Composition (Stacked Bars per User Tier)
    ax = axes[1, 1]
    niche_col = f"rec_niche_share@{top_k}"
    mid_col = f"rec_balanced_mid_share@{top_k}"
    pop_col = f"rec_popular_share@{top_k}"

    group_centers = np.arange(len(TIER_ORDER)) * 1.35
    bar_w = 0.32
    offsets = [-bar_w, 0.0, bar_w]
    short_tags = ["No", "Glob", "Pers"]

    for i, method in enumerate(METHOD_ORDER):
        m_df = sub_df[sub_df["steering_type"] == method]
        n_vals = m_df[niche_col].to_numpy()
        m_vals = m_df[mid_col].to_numpy()
        p_vals = m_df[pop_col].to_numpy()
        pos = group_centers + offsets[i]

        ax.bar(
            pos,
            n_vals,
            bar_w * 0.9,
            color="#2a9d8f",
            label="Niche Items" if i == 0 else None,
        )
        ax.bar(
            pos,
            m_vals,
            bar_w * 0.9,
            bottom=n_vals,
            color="#e9c46a",
            label="Middle/Balanced Items" if i == 0 else None,
        )
        ax.bar(
            pos,
            p_vals,
            bar_w * 0.9,
            bottom=n_vals + m_vals,
            color="#e76f51",
            label="Popular Items" if i == 0 else None,
        )
        for p in pos:
            ax.text(
                p,
                1.015,
                short_tags[i],
                ha="center",
                va="bottom",
                fontsize=7,
                fontweight="bold",
            )

    ax.set_title(
        f"Recommended Top-{top_k} Item Band Mix (No / Glob / Pers)",
        fontweight="bold",
    )
    ax.set_xticks(group_centers)
    ax.set_xticklabels([TIER_LABELS[t] for t in TIER_ORDER], fontsize=8)
    ax.set_ylabel("Share of Recommended Top-K Items")
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    # 6. Accuracy vs. Calibration Trade-off across Tiers
    ax = axes[1, 2]
    for method in METHOD_ORDER:
        m_df = sub_df[sub_df["steering_type"] == method]
        ax.scatter(
            m_df["Mean_JSD"],
            m_df[f"NDCG@{top_k}"],
            color=METHOD_COLORS[method],
            s=75,
            alpha=0.9,
            label=METHOD_LABELS[method],
            zorder=3,
        )
    for tier in TIER_ORDER:
        t_df = sub_df[sub_df["user_tier"] == tier].sort_values("steering_type")
        ax.plot(
            t_df["Mean_JSD"],
            t_df[f"NDCG@{top_k}"],
            linestyle="--",
            color="#adb5bd",
            linewidth=1.0,
            zorder=2,
        )
        base_row = t_df[t_df["steering_type"] == "no_steering"].iloc[0]
        ax.annotate(
            tier,
            (base_row["Mean_JSD"], base_row[f"NDCG@{top_k}"]),
            textcoords="offset points",
            xytext=(5, 3),
            fontsize=7.5,
            color="#343a40",
        )

    ax.set_title("Accuracy vs. Calibration Trade-off (Top-Left = Best)", fontweight="bold")
    ax.set_xlabel("Mean JSD (Lower = Better Calibration)")
    ax.set_ylabel(f"NDCG@{top_k} (Higher = Better Accuracy)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=True, fontsize=8)

    fig.suptitle(
        "Per-Tier & Calibration Metrics Across Nested User Tiers (5%, 10%, 20%)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def print_tier_metrics_and_deltas(df: pd.DataFrame, top_k: int) -> None:
    cov_col = f"Coverage@{top_k}"
    gini_col = f"Gini@{top_k}"
    cols = ["steering_type", "user_tier", "n_eval", f"NDCG@{top_k}", "Mean_JSD"]
    if gini_col in df.columns:
        cols.append(gini_col)
    if cov_col in df.columns:
        cols.append(cov_col)

    print("\n=== Per-User-Tier Metrics Summary ===")
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    base = df[df["steering_type"] == "no_steering"].set_index("user_tier")
    rows = []
    for method in ["global_steering", "personalized_steering"]:
        m_df = df[df["steering_type"] == method].set_index("user_tier")
        for tier in ["all_users"] + TIER_ORDER:
            if tier not in m_df.index or tier not in base.index:
                continue
            row = {
                "steering_type": method,
                "user_tier": tier,
                f"d_NDCG@{top_k}": m_df.loc[tier, f"NDCG@{top_k}"] - base.loc[tier, f"NDCG@{top_k}"],
                "d_Mean_JSD": m_df.loc[tier, "Mean_JSD"] - base.loc[tier, "Mean_JSD"],
            }
            if gini_col in df.columns:
                row[f"d_Gini@{top_k}"] = m_df.loc[tier, gini_col] - base.loc[tier, gini_col]
            if cov_col in df.columns:
                row[f"d_Coverage@{top_k}"] = m_df.loc[tier, cov_col] - base.loc[tier, cov_col]
            rows.append(row)

    print("\n=== Delta vs. No Steering Per User Tier ===")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:+.5f}"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot per-user-tier Gini, Item Coverage, NDCG, JSD, and band mix."
    )
    parser.add_argument(
        "--csv_path",
        type=Path,
        default=Path("dataset/ml-1m/results/full_segment_tiers_eval_test.csv"),
    )
    parser.add_argument(
        "--out_path",
        type=Path,
        default=Path("dataset/ml-1m/results/segment_tiers_comparison.png"),
    )
    args = parser.parse_args()

    if not args.csv_path.exists():
        raise FileNotFoundError(f"Could not find {args.csv_path}")

    df = pd.read_csv(args.csv_path)
    top_k = detect_top_k(df)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)

    plot_all_tier_and_catalog_metrics(df, args.out_path, top_k=top_k)
    print_tier_metrics_and_deltas(df, top_k=top_k)
    print(f"\nSaved per-tier comparison figure -> {args.out_path}")


if __name__ == "__main__":
    main()