#!/usr/bin/env python3
"""Build training-only item popularity scores and per-user popularity profiles."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path("dataset/ml-1m/ml-1m.inter")
OUTPUT_DIR = Path("dataset/ml-1m/results")
CONTEXT_K = 50
NICHE_CUTOFF = 0.40
POPULAR_CUTOFF = 0.70
BANDS = ("niche", "middle", "popular")


def load_interactions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df.columns = [str(col).split(":", 1)[0] for col in df.columns]
    df["_input_order"] = np.arange(len(df))
    return df


def assign_band(percentiles: np.ndarray) -> np.ndarray:
    return np.select(
        [percentiles <= NICHE_CUTOFF, percentiles <= POPULAR_CUTOFF],
        ["niche", "middle"],
        default="popular",
    )


def summarize_history(history: pd.DataFrame, suffix: str) -> dict:
    values = history["pop_percentile"].to_numpy(dtype=float)
    bands = history["pop_band"].to_numpy()
    out = {
        f"pop_mean_{suffix}": float(values.mean()),
        f"pop_std_{suffix}": float(values.std(ddof=0)),
    }
    for band in BANDS:
        out[f"target_{band}_share_{suffix}"] = float(np.mean(bands == band))
    return out


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_interactions(DATA_PATH).sort_values(
        ["user_id", "timestamp", "_input_order"], kind="stable"
    )

    # Leave-one-out: last = test, second-to-last = valid, rest = train.
    df["from_end"] = df.groupby("user_id", sort=False).cumcount(ascending=False)
    train = df.loc[df["from_end"] >= 2].copy()

    # Item popularity from train only; rank across full catalog.
    catalog_items = pd.Index(df["item_id"].drop_duplicates(), name="item_id")
    counts = (
        train["item_id"]
        .value_counts()
        .reindex(catalog_items, fill_value=0)
        .astype("int64")
    )
    percentiles = counts.rank(method="average", pct=True)

    item_table = pd.DataFrame({
        "item_id": counts.index,
        "train_interactions": counts.to_numpy(),
        "pop_percentile": percentiles.to_numpy(),
    })
    item_table["pop_band"] = assign_band(item_table["pop_percentile"].to_numpy())
    item_table.to_csv(OUTPUT_DIR / "item_popularity.csv", index=False)

    pop_map = item_table.set_index("item_id")["pop_percentile"]
    train["pop_percentile"] = train["item_id"].map(pop_map)
    train["pop_band"] = assign_band(train["pop_percentile"].to_numpy())
    train["train_position"] = train.groupby("user_id", sort=False).cumcount()

    history_cols = [
        "user_id", "item_id", "timestamp",
        "train_position", "pop_percentile", "pop_band",
    ]
    train[history_cols].to_csv(OUTPUT_DIR / "train_history_popularity.csv", index=False)

    rows = []
    for user_id, history in train.groupby("user_id", sort=True):
        rows.append({
            "user_id": user_id,
            "n_hist": len(history),
            **summarize_history(history, "full"),
            **summarize_history(history.tail(CONTEXT_K), f"last{CONTEXT_K}"),
        })

    profiles = pd.DataFrame(rows).set_index("user_id").sort_index()
    for suffix in ("full", f"last{CONTEXT_K}"):
        share_cols = [f"target_{band}_share_{suffix}" for band in BANDS]
        assert np.allclose(profiles[share_cols].sum(axis=1), 1.0)

    profiles.to_csv(OUTPUT_DIR / "user_popularity_profiles.csv", index=True)
    print(f"Done: {len(item_table)} items, {len(profiles)} users -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()