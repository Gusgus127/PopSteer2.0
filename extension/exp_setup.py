#!/usr/bin/env python3
"""Validation-only tuning and fixed test evaluation for User-Adaptive PopSteer.

Stages:
  global: tune Global PopSteer on SELECT validation users; select by Mean_JSD
          subject to the fixed NDCG@K loss constraint.
  gate:   train on GATE-TRAIN users; select gate hyperparameters on SELECT users
          using the same Mean_JSD/NDCG rule.
  final:  evaluate the selected methods on the test split. Do this only after
          tuning is complete.
"""

import argparse
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender.sasrec import SASRec
from recbole.utils import get_model, init_seed

import steering_gate as s2


# ----------------------------- fixed protocol ------------------------------
DATASET = "ml-1m"
RESULTS_DIR = Path(f"./dataset/{DATASET}/results")
TOP_K = 10
TAU = 0.3
MAX_ALPHA = 3.0
MAX_NDCG_DROP = 0.10
EPOCHS = 150
VAL_TRAIN_FRAC = 0.8
SPLIT_SEED = 0
FINAL_SEEDS = (0, 1, 2)

NDCG = f"NDCG@{TOP_K}"
JSD = "Mean_JSD"

GLOBAL_GRID = {
    "d_min": [0.5, 1.0, 1.5],
    "alpha_pop": [0.0, 1.0, 2.0, 3.0, 4.0],
    "alpha_unpop": [0.0, 1.0, 2.0, 3.0, 4.0],
}
GATE_GRID = {
    "hidden_dim": [32, 64, 128],
    "lam_cal": [0.5, 1.0, 2.0],
    "lam_fair": [0.0, 0.05],
}
GATE_FIXED = {"lr": 3e-3}


@dataclass
class Context:
    model: torch.nn.Module
    sae: torch.nn.Module
    valid_data: object
    test_data: object
    item_bins: torch.Tensor
    item_pct: torch.Tensor
    user_p: torch.Tensor
    user_stats: torch.Tensor
    device: torch.device
    n_users: int
    vec_cache: dict = field(default_factory=dict)


def load_context(model_path: str, device_override: str | None = None) -> Context:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    config["dataset"] = DATASET
    config["data_path"] = f"dataset/{DATASET}"

    if device_override is not None:
        if device_override == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable in this job.")
        config["device"] = torch.device(device_override)
        if "use_gpu" in config:
            config["use_gpu"] = device_override == "cuda"

    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    device = torch.device(config["device"])
    model = get_model(config["model"])(config, train_data._dataset).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    item_bins, item_pct, user_p, user_stats = s2.load_popularity_tensors(
        dataset, RESULTS_DIR, device=device
    )
    ctx = Context(
        model=model,
        sae=model.sae_module_u,
        valid_data=valid_data,
        test_data=test_data,
        item_bins=item_bins,
        item_pct=item_pct,
        user_p=user_p,
        user_stats=user_stats,
        device=device,
        n_users=dataset.user_num,
    )
    check_alignment(ctx)
    return ctx


def check_alignment(ctx: Context) -> None:
    """Basic coverage check; this does not replace an exact token-ID audit."""
    item_row_sums = ctx.item_bins[1:].sum(dim=1)
    items_ok = int(torch.isclose(item_row_sums, torch.ones_like(item_row_sums)).sum())
    users_ok = int((ctx.user_stats[1:, 2] > 0).sum())
    n_items, n_users = ctx.item_bins.size(0) - 1, ctx.n_users - 1
    print(f"Alignment coverage: items {items_ok}/{n_items}, users {users_ok}/{n_users}")
    if items_ok != n_items or users_ok != n_users:
        raise ValueError("Step 1 files do not cover all RecBole users/items.")


def split_validation_users(ctx: Context, out_dir: Path):
    """Create one deterministic, disjoint GATE-TRAIN/SELECT user split."""
    rng = np.random.default_rng(SPLIT_SEED)
    ids = rng.permutation(np.arange(1, ctx.n_users))  # exclude padding user 0
    n_train = int(round(VAL_TRAIN_FRAC * len(ids)))
    train_ids = np.sort(ids[:n_train])
    select_ids = np.sort(ids[n_train:])

    np.save(out_dir / "split_gate_train_users.npy", train_ids)
    np.save(out_dir / "split_select_users.npy", select_ids)

    train_mask = torch.zeros(ctx.n_users, dtype=torch.bool, device=ctx.device)
    select_mask = torch.zeros(ctx.n_users, dtype=torch.bool, device=ctx.device)
    train_mask[train_ids] = True
    select_mask[select_ids] = True
    return train_mask, select_mask


def steering_vectors(ctx: Context, d_min: float):
    if d_min not in ctx.vec_cache:
        ctx.vec_cache[d_min] = s2.build_base_steering_vectors(
            DATASET, ctx.sae, d_min=d_min, device=ctx.device
        )
    return ctx.vec_cache[d_min]


def evaluate(ctx, mode, data, user_mask=None, d_min=1.0, gate=None, alphas=(0.0, 0.0)):
    pop_base, unpop_base = steering_vectors(ctx, d_min)
    result = s2.evaluate_method(
        mode=mode,
        model=ctx.model,
        eval_data=data,
        item_bins=ctx.item_bins,
        item_pct=ctx.item_pct,
        user_p=ctx.user_p,
        user_stats=ctx.user_stats,
        pop_base=pop_base,
        unpop_base=unpop_base,
        gate=gate,
        tau=TAU,
        global_alphas=alphas,
        top_k=TOP_K,
        device=ctx.device,
        user_mask=user_mask,
    )
    # The protocol uses its own descriptive labels in output tables.
    result.pop("method", None)
    return result


def select_best(df: pd.DataFrame, base_ndcg: float, metric: str) -> dict:
    """Minimize a validation metric subject to the preregistered NDCG limit."""
    threshold = (1.0 - MAX_NDCG_DROP) * base_ndcg
    eligible = df[df[NDCG] >= threshold]
    if eligible.empty:
        raise ValueError(
            f"No configuration retains NDCG@{TOP_K} within "
            f"{MAX_NDCG_DROP:.0%} of the unsteered baseline."
        )
    return eligible.sort_values(metric, ascending=True).iloc[0].to_dict()


def tune_global(ctx: Context, select_mask: torch.Tensor, out_dir: Path):
    base = evaluate(ctx, "unsteered", ctx.valid_data, select_mask)
    rows = []
    for d_min, alpha_pop, alpha_unpop in itertools.product(*GLOBAL_GRID.values()):
        if alpha_pop == 0.0 and alpha_unpop == 0.0:
            continue
        result = evaluate(
            ctx,
            "global",
            ctx.valid_data,
            select_mask,
            d_min=d_min,
            alphas=(alpha_pop, alpha_unpop),
        )
        rows.append(
            {
                "d_min": d_min,
                "alpha_pop": alpha_pop,
                "alpha_unpop": alpha_unpop,
                **result,
            }
        )
        print(
            f"global d_min={d_min} alpha_pop={alpha_pop} "
            f"alpha_unpop={alpha_unpop} {NDCG}={result[NDCG]:.4f} "
            f"{JSD}={result[JSD]:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tuning_global.csv", index=False)
    return df, base


def move_history_index(history_index, device):
    if history_index is None:
        return None
    return tuple(index.to(device) for index in history_index)


def mask_scores(scores: torch.Tensor, history_index):
    scores[:, 0] = -1e9
    if history_index is not None:
        rows, items = history_index
        scores[rows, items] = -1e9
    return scores


def train_gate(ctx: Context, hp: dict, train_mask: torch.Tensor, d_min: float, seed: int):
    """Fit only on GATE-TRAIN users' validation targets; backbone and SAE stay frozen."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    pop_base, unpop_base = steering_vectors(ctx, d_min)
    item_embs = ctx.model.item_embedding.weight
    gate = s2.SteeringGate(
        in_dim=12,
        hidden_dim=int(hp["hidden_dim"]),
        max_alpha=MAX_ALPHA,
    ).to(ctx.device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=float(hp["lr"]))

    r0 = c0 = f0 = None

    for epoch in range(EPOCHS):
        gate.train()
        total_loss = 0.0
        n_batches = 0

        for interaction, history_index, positive_u, positive_i in ctx.valid_data:
            interaction = interaction.to(ctx.device)
            history_index = move_history_index(history_index, ctx.device)
            uids = interaction[ctx.model.USER_ID]
            train_rows = train_mask[uids]
            positive_u = positive_u.to(ctx.device)
            positive_i = positive_i.to(ctx.device)
            train_targets = train_rows[positive_u]

            if not train_rows.any() or not train_targets.any():
                continue

            item_seq = interaction[ctx.model.ITEM_SEQ]
            item_seq_len = interaction[ctx.model.ITEM_SEQ_LEN]

            with torch.no_grad():
                x_u = SASRec.forward(ctx.model, item_seq, item_seq_len)
                x_0 = s2.steered_sae_forward(
                    ctx.sae, x_u, None, pop_base, unpop_base
                )
                scores_0 = mask_scores(x_0 @ item_embs.T, history_index)
                gate_in, p_u = s2.build_gate_inputs(
                    uids, scores_0, ctx.item_bins, ctx.user_p, ctx.user_stats, TAU
                )

            alphas = gate(gate_in)
            x_st = s2.steered_sae_forward(
                ctx.sae, x_u, alphas, pop_base, unpop_base
            )
            scores = mask_scores(x_st @ item_embs.T, history_index)

            # Ranking loss uses only GATE-TRAIN positive targets.
            rank_loss = F.cross_entropy(
                scores[positive_u[train_targets]], positive_i[train_targets]
            )

            # Calibration and fairness losses also use only GATE-TRAIN rows.
            pi_hat = F.softmax(scores[train_rows] / TAU, dim=-1)
            cal_loss = s2.jsd_loss(p_u[train_rows], pi_hat @ ctx.item_bins)
            pi_bar = pi_hat[:, 1:].mean(dim=0)
            fair_loss = (pi_bar * torch.log(pi_bar + 1e-8)).sum()

            if r0 is None:
                r0 = rank_loss.detach().abs().clamp_min(1e-8)
                c0 = cal_loss.detach().abs().clamp_min(1e-8)
                f0 = fair_loss.detach().abs().clamp_min(1e-8)

            loss = (
                rank_loss / r0
                + float(hp["lam_cal"]) * cal_loss / c0
                + float(hp["lam_fair"]) * fair_loss / f0
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            n_batches += 1

        print(
            f"gate seed={seed} epoch={epoch + 1:02d}/{EPOCHS} "
            f"train_loss={total_loss / max(n_batches, 1):.4f}"
        )

    return gate


def tune_gate(
    ctx: Context,
    train_mask: torch.Tensor,
    select_mask: torch.Tensor,
    d_min: float,
    base_ndcg: float,
    out_dir: Path,
):
    rows = []
    for values in itertools.product(*GATE_GRID.values()):
        hp = {**GATE_FIXED, **dict(zip(GATE_GRID, values))}
        gate = train_gate(ctx, hp, train_mask, d_min, seed=0)
        result = evaluate(
            ctx, "gate", ctx.valid_data, select_mask, d_min=d_min, gate=gate
        )
        rows.append({**hp, "d_min": d_min, **result})
        print(
            f"gate {hp} {NDCG}={result[NDCG]:.4f} "
            f"{JSD}={result[JSD]:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tuning_gate.csv", index=False)
    return select_best(df, base_ndcg, JSD)


def run_final(ctx: Context, selected: dict, train_mask: torch.Tensor, out_dir: Path):
    global_cfg = selected["global_jsd"]
    gate_cfg = selected["gate"]

    rows = []
    for label, mode in (("sasrec", "sasrec"), ("sasrec_sae", "unsteered")):
        result = evaluate(ctx, mode, ctx.test_data, None)
        rows.append({"method": label, **result})

    global_result = evaluate(
        ctx,
        "global",
        ctx.test_data,
        None,
        d_min=float(global_cfg["d_min"]),
        alphas=(float(global_cfg["alpha_pop"]), float(global_cfg["alpha_unpop"])),
    )
    rows.append({"method": "global_popsteer_jsd", **global_result})

    hp = {
        "lr": float(gate_cfg["lr"]),
        "hidden_dim": int(gate_cfg["hidden_dim"]),
        "lam_cal": float(gate_cfg["lam_cal"]),
        "lam_fair": float(gate_cfg["lam_fair"]),
    }
    for seed in FINAL_SEEDS:
        gate = train_gate(
            ctx, hp, train_mask, float(gate_cfg["d_min"]), seed=seed
        )
        # Save the exact models used for final evaluation and subgroup analysis.
        torch.save(gate.state_dict(), out_dir / f"gate_seed_{seed}.pt")
        result = evaluate(
            ctx,
            "gate",
            ctx.test_data,
            None,
            d_min=float(gate_cfg["d_min"]),
            gate=gate,
        )
        rows.append({"method": "user_adaptive_gate", "seed": seed, **result})

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "final_test_raw.csv", index=False)
    summary = (
        raw.drop(columns="seed", errors="ignore")
        .groupby("method", sort=False)
        .agg(["mean", "std"])
    )
    summary.to_csv(out_dir / "final_test_summary.csv")
    print("\n=== Final test results (gate: mean/std over seeds) ===")
    print(summary.round(4).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True, help="Trained SASRec+SAE checkpoint")
    parser.add_argument("--stage", choices=["global", "gate", "final", "all"], default="all")
    parser.add_argument("--out_dir", default=str(RESULTS_DIR / "protocol"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_path = out_dir / "selected_configs.json"
    selected = json.loads(selected_path.read_text()) if selected_path.exists() else {}

    def save_selected():
        selected_path.write_text(
            json.dumps(selected, indent=2, default=lambda value: value.item())
        )

    ctx = load_context(args.model_path, args.device)
    train_mask, select_mask = split_validation_users(ctx, out_dir)

    if args.stage in ("global", "all"):
        df, base = tune_global(ctx, select_mask, out_dir)
        selected["base_val_ndcg"] = float(base[NDCG])
        selected["base_val_metrics"] = {
            key: float(value) for key, value in base.items()
        }
        selected["global_jsd"] = select_best(df, base[NDCG], JSD)
        save_selected()
        print("Selected Global PopSteer by validation Mean_JSD:")
        print(json.dumps(selected["global_jsd"], indent=2, default=lambda value: value.item()))

    if args.stage in ("gate", "all"):
        if "global_jsd" not in selected or "base_val_ndcg" not in selected:
            raise RuntimeError("Run --stage global first in this out_dir.")
        d_min = float(selected["global_jsd"]["d_min"])
        selected["gate"] = tune_gate(
            ctx,
            train_mask,
            select_mask,
            d_min,
            float(selected["base_val_ndcg"]),
            out_dir,
        )
        save_selected()
        print("Selected gate by validation Mean_JSD:")
        print(json.dumps(selected["gate"], indent=2, default=lambda value: value.item()))

    if args.stage in ("final", "all"):
        if "global_jsd" not in selected or "gate" not in selected:
            raise RuntimeError("Run --stage global and --stage gate first in this out_dir.")
        run_final(ctx, selected, train_mask, out_dir)


if __name__ == "__main__":
    main()