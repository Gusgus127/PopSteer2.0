#!/usr/bin/env python3
"""Segment users by popularity preference using training watch history.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_METRIC = "pop_mean_full"
NICHE_TIERS = (0.05, 0.10, 0.20)
POPULAR_TIERS = (0.05, 0.10, 0.20)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment users into nested 5%, 10%, and 20% niche/popular tiers using full training history."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="ml-1m",
        help="Dataset folder name under dataset/ (default: ml-1m).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory containing user_popularity_profiles.csv (default: dataset/<dataset>/results).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default=DEFAULT_METRIC,
        choices=[
            "pop_mean_full",
            "target_popular_share_full",
            "target_niche_share_full",
        ],
        help="Full-history user profile column used for ranking (default: pop_mean_full).",
    )
    parser.add_argument(
        "--min-hist",
        type=int,
        default=1,
        help="Minimum training history length (n_hist) required to label as niche/popular (default: 1).",
    )
    parser.add_argument(
        "--users-csv-name",
        type=str,
        default="user_segments_full_hist_tiers.csv",
        help="Output filename for per-user segment tiers (default: user_segments_full_hist_tiers.csv).",
    )
    parser.add_argument(
        "--summary-csv-name",
        type=str,
        default="user_segment_tiers_summary.csv",
        help="Output filename for segment tier summary (default: user_segment_tiers_summary.csv).",
    )
    return parser.parse_args()


def assign_nested_segments(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = df.copy()
    if args.metric not in out.columns:
        raise ValueError(
            f"Column '{args.metric}' not found in profiles. Available: {list(out.columns)}"
        )

    scores = out[args.metric].to_numpy(dtype=np.float64)
    valid_hist = out["n_hist"].to_numpy(dtype=np.int64) >= args.min_hist

    out["seg_metric_name"] = args.metric
    out["seg_metric_value"] = scores
    out["seg_percentile"] = pd.Series(scores, index=out.index).rank(method="average", pct=True)

    std = float(np.std(scores, ddof=0))
    out["seg_zscore"] = (scores - float(np.mean(scores))) / std if std > 0 else 0.0

    # Compute nested quantile cutoffs on full-history popularity score
    # Niche: lowest 5%, 10% (includes 5%), 20% (includes 5% & 10%)
    niche_cut_5 = float(np.quantile(scores, 0.05))
    niche_cut_10 = float(np.quantile(scores, 0.10))
    niche_cut_20 = float(np.quantile(scores, 0.20))

    # Popular: highest 5% (>= q95), 10% (>= q90, includes 5%), 20% (>= q80, includes 5% & 10%)
    pop_cut_5 = float(np.quantile(scores, 0.95))
    pop_cut_10 = float(np.quantile(scores, 0.90))
    pop_cut_20 = float(np.quantile(scores, 0.80))

    is_niche_5 = valid_hist & (scores <= niche_cut_5)
    is_niche_10 = valid_hist & (scores <= niche_cut_10)
    is_niche_20 = valid_hist & (scores <= niche_cut_20)

    is_pop_5 = valid_hist & (scores >= pop_cut_5)
    is_pop_10 = valid_hist & (scores >= pop_cut_10)
    is_pop_20 = valid_hist & (scores >= pop_cut_20)

    # Nested boolean columns (10% is a superset of 5%; 20% is a superset of 10%)
    out["is_niche_top5"] = is_niche_5
    out["is_niche_top10"] = is_niche_10
    out["is_niche_top20"] = is_niche_20

    out["is_popular_top5"] = is_pop_5
    out["is_popular_top10"] = is_pop_10
    out["is_popular_top20"] = is_pop_20

    # Standard 3-group classification at 20% tails (for backward compatibility)
    out["segment_20pct"] = np.select(
        [is_niche_20, is_pop_20],
        ["niche_heavy", "popular_heavy"],
        default="balanced",
    )

    # Mutually exclusive fine-grained ring labels
    out["segment_tier"] = np.select(
        [
            is_niche_5,
            is_niche_10 & (~is_niche_5),
            is_niche_20 & (~is_niche_10),
            is_pop_5,
            is_pop_10 & (~is_pop_5),
            is_pop_20 & (~is_pop_10),
        ],
        [
            "niche_top5",
            "niche_top10_only",
            "niche_top20_only",
            "popular_top5",
            "popular_top10_only",
            "popular_top20_only",
        ],
        default="balanced",
    )

    # Record exact thresholds used
    out["niche_cut_top5"] = niche_cut_5
    out["niche_cut_top10"] = niche_cut_10
    out["niche_cut_top20"] = niche_cut_20
    out["popular_cut_top5"] = pop_cut_5
    out["popular_cut_top10"] = pop_cut_10
    out["popular_cut_top20"] = pop_cut_20

    return out


def summarize_nested_tiers(df: pd.DataFrame) -> pd.DataFrame:
    total_users = len(df)
    groups: list[tuple[str, pd.Series, float]] = [
        ("niche_top5 (nested)", df["is_niche_top5"], float(df["niche_cut_top5"].iloc[0])),
        ("niche_top10 (nested, incl. 5%)", df["is_niche_top10"], float(df["niche_cut_top10"].iloc[0])),
        ("niche_top20 (nested, incl. 5%&10%)", df["is_niche_top20"], float(df["niche_cut_top20"].iloc[0])),
        ("balanced (middle 60%)", df["segment_20pct"] == "balanced", np.nan),
        ("popular_top20 (nested, incl. 5%&10%)", df["is_popular_top20"], float(df["popular_cut_top20"].iloc[0])),
        ("popular_top10 (nested, incl. 5%)", df["is_popular_top10"], float(df["popular_cut_top10"].iloc[0])),
        ("popular_top5 (nested)", df["is_popular_top5"], float(df["popular_cut_top5"].iloc[0])),
    ]

    summary_rows = []
    for label, mask, cutoff in groups:
        sub = df[mask]
        row = {
            "group": label,
            "n_users": int(len(sub)),
            "user_share": float(len(sub) / max(total_users, 1)),
            "cutoff_value": cutoff,
            "mean_n_hist": float(sub["n_hist"].mean()) if len(sub) else 0.0,
            "mean_pop_mean_full": float(sub["pop_mean_full"].mean()) if len(sub) else 0.0,
            "mean_pop_std_full": float(sub["pop_std_full"].mean()) if len(sub) and "pop_std_full" in sub.columns else 0.0,
        }
        for col in [
            "target_niche_share_full",
            "target_middle_share_full",
            "target_popular_share_full",
        ]:
            if col in sub.columns:
                row[f"mean_{col}"] = float(sub[col].mean()) if len(sub) else 0.0
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir or Path(f"dataset/{args.dataset}/results")
    profiles_path = results_dir / "user_popularity_profiles.csv"

    if not profiles_path.exists():
        raise FileNotFoundError(
            f"Missing {profiles_path}. Run user_popularity.py first to generate user profiles."
        )

    profiles = pd.read_csv(profiles_path)
    if "user_id" not in profiles.columns:
        raise ValueError(f"Expected 'user_id' column in {profiles_path}.")

    segmented = assign_nested_segments(profiles, args)
    summary = summarize_nested_tiers(segmented)

    out_users = results_dir / args.users_csv_name
    out_summary = results_dir / args.summary_csv_name
    segmented.to_csv(out_users, index=False)
    summary.to_csv(out_summary, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print(f"Saved full-history user segment tiers -> {out_users} ({len(segmented)} users)")
    print(f"Saved nested segment tier summary -> {out_summary}\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
