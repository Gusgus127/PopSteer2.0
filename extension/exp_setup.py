#!/usr/bin/env python3
"""Validation-only tuning and final test protocol for User-Adaptive PopSteer.

Stages:
  --stage global: tune Global PopSteer on SELECT validation users.
  --stage gate  : train the gate on GATE-TRAIN users, select on SELECT users.
  --stage final : evaluate fixed choices on the test split once.
"""

import argparse
import inspect
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
TAU = 0.3                 # softmax temperature
MAX_ALPHA = 3.0           # gate output bound
MAX_NDCG_DROP = 0.10      # allowed relative NDCG@K loss vs. unsteered SASRec+SAE
EPOCHS = 15               # fixed; no checkpoint picking on training loss
VAL_TRAIN_FRAC = 0.8      # share of validation users used to train the gate
SPLIT_SEED = 0
FINAL_SEEDS = (0, 1, 2)   # seeds only change the gate's initialisation

NDCG = f"NDCG@{TOP_K}"
GINI = f"Gini@{TOP_K}"

#  search spaces 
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
GATE_FIXED = {"lr": 1e-3}


#  setup 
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


def load_context(model_path: str, device_override=None) -> Context:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    
    if device_override is not None:
        config["device"] = torch.device(device_override)
        config["use_gpu"] = (str(device_override).lower() != "cpu")

    config["dataset"] = DATASET
    config["data_path"] = f"dataset/{DATASET}"
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    device = config["device"]
    item_bins, item_pct, user_p, user_stats = s2.load_popularity_tensors(
        dataset, RESULTS_DIR, device=device
    )
    ctx = Context(
        model=model, sae=model.sae_module_u, valid_data=valid_data,
        test_data=test_data, item_bins=item_bins, item_pct=item_pct,
        user_p=user_p, user_stats=user_stats, device=device,
        n_users=dataset.user_num,
    )
    check_alignment(ctx)
    return ctx


def check_alignment(ctx: Context) -> None:
    """Step 1 CSVs must map onto every RecBole user/item (index 0 = padding)."""
    items_ok = int((ctx.item_bins[1:].sum(dim=1) > 0).sum())
    users_ok = int((ctx.user_stats[1:, 2] > 0).sum())
    n_items, n_users = ctx.item_bins.size(0) - 1, ctx.n_users - 1
    print(f"Alignment: items {items_ok}/{n_items}, users {users_ok}/{n_users}")
    if items_ok != n_items or users_ok != n_users:
        raise ValueError("Step 1 files do not cover all RecBole users/items.")


def split_validation_users(ctx: Context, out_dir: Path):
    """Seeded split of validation users into gate-train and select users."""
    rng = np.random.default_rng(SPLIT_SEED)
    ids = rng.permutation(np.arange(1, ctx.n_users))  # skip padding id 0
    n_train = int(round(VAL_TRAIN_FRAC * len(ids)))
    np.save(out_dir / "split_gate_train_users.npy", np.sort(ids[:n_train]))
    np.save(out_dir / "split_select_users.npy", np.sort(ids[n_train:]))

    train_mask = torch.zeros(ctx.n_users, dtype=torch.bool)
    select_mask = torch.zeros(ctx.n_users, dtype=torch.bool)
    train_mask[ids[:n_train]] = True
    select_mask[ids[n_train:]] = True
    return train_mask.to(ctx.device), select_mask.to(ctx.device)


def steering_vectors(ctx: Context, d_min: float):
    if d_min not in ctx.vec_cache:
        ctx.vec_cache[d_min] = s2.build_base_steering_vectors(
            DATASET, ctx.sae, d_min=d_min, device=ctx.device
        )
    return ctx.vec_cache[d_min]


def evaluate(ctx, mode, data, user_mask, d_min=1.0, gate=None, alphas=(0.0, 0.0)):
    pop_base, unpop_base = steering_vectors(ctx, d_min)
    result = s2.evaluate_method(
        mode=mode, model=ctx.model, eval_data=data, item_bins=ctx.item_bins,
        item_pct=ctx.item_pct, user_p=ctx.user_p, user_stats=ctx.user_stats,
        pop_base=pop_base, unpop_base=unpop_base, gate=gate, tau=TAU,
        global_alphas=alphas, top_k=TOP_K, device=ctx.device, user_mask=user_mask,
    )
    result.pop("method", None)
    return result


def select_best(df: pd.DataFrame, base_ndcg: float, metric: str) -> dict:
    """Lowest `metric` among configs within MAX_NDCG_DROP of the base NDCG."""
    ok = df[df[NDCG] >= (1.0 - MAX_NDCG_DROP) * base_ndcg]
    if ok.empty:
        raise ValueError(f"No config keeps NDCG within {MAX_NDCG_DROP:.0%} of base.")
    return ok.sort_values(metric).iloc[0].to_dict()


#  stage: global 
def tune_global(ctx, select_mask, out_dir):
    base = evaluate(ctx, "unsteered", ctx.valid_data, select_mask)
    rows = []
    for d_min, a_pop, a_unpop in itertools.product(*GLOBAL_GRID.values()):
        if a_pop == 0.0 and a_unpop == 0.0:
            continue
        res = evaluate(ctx, "global", ctx.valid_data, select_mask,
                       d_min=d_min, alphas=(a_pop, a_unpop))
        rows.append({"d_min": d_min, "alpha_pop": a_pop, "alpha_unpop": a_unpop, **res})
        print(f"global d_min={d_min} a_pop={a_pop} a_unpop={a_unpop} "
              f"{NDCG}={res[NDCG]:.4f} PCE={res['PCE']:.4f} {GINI}={res[GINI]:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tuning_global.csv", index=False)
    return df, base


#  stage: gate 
def train_gate(ctx, hp, train_mask, d_min, seed):
    """Train the gate on GATE-TRAIN users only (validation split targets)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    pop_base, unpop_base = steering_vectors(ctx, d_min)
    item_embs = ctx.model.item_embedding.weight
    gate = s2.SteeringGate(in_dim=12, hidden_dim=hp["hidden_dim"],
                           max_alpha=MAX_ALPHA).to(ctx.device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=hp["lr"])

    for _ in range(EPOCHS):
        gate.train()
        for interaction, history_index, positive_u, positive_i in ctx.valid_data:
            interaction = interaction.to(ctx.device)
            uids = interaction[ctx.model.USER_ID]
            rows = train_mask[uids]
            positive_u = positive_u.to(ctx.device)
            keep = rows[positive_u]
            if not rows.any() or not keep.any():
                continue
            target = positive_i.to(ctx.device)

            with torch.no_grad():
                x_u = SASRec.forward(ctx.model, interaction[ctx.model.ITEM_SEQ],
                                     interaction[ctx.model.ITEM_SEQ_LEN])
                x_0 = s2.steered_sae_forward(ctx.sae, x_u, None, pop_base, unpop_base)
                scores_0 = mask_scores(x_0 @ item_embs.T, history_index)
                gate_in, p_u = s2.build_gate_inputs(
                    uids, scores_0, ctx.item_bins, ctx.user_p, ctx.user_stats, TAU)

            alphas = gate(gate_in)
            x_st = s2.steered_sae_forward(ctx.sae, x_u, alphas, pop_base, unpop_base)
            scores = mask_scores(x_st @ item_embs.T, history_index)

            rank_loss = F.cross_entropy(scores[positive_u[keep]], target[keep])
            pi_hat = F.softmax(scores[rows] / TAU, dim=-1)
            cal_loss = s2.jsd_loss(p_u[rows], pi_hat @ ctx.item_bins)
            pi_bar = pi_hat[:, 1:].mean(dim=0)
            fair_loss = (pi_bar * torch.log(pi_bar + 1e-8)).sum()
            loss = rank_loss + hp["lam_cal"] * cal_loss + hp["lam_fair"] * fair_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return gate


def mask_scores(scores, history_index):
    scores[:, 0] = -1e9
    if history_index is not None:
        scores[history_index[0], history_index[1]] = -1e9
    return scores


def tune_gate(ctx, masks, d_min, base_ndcg, out_dir):
    rows = []
    for values in itertools.product(*GATE_GRID.values()):
        hp = {**GATE_FIXED, **dict(zip(GATE_GRID, values))}
        gate = train_gate(ctx, hp, masks[0], d_min, seed=0)
        res = evaluate(ctx, "gate", ctx.valid_data, masks[1], d_min=d_min, gate=gate)
        rows.append({**hp, "d_min": d_min, **res})
        print(f"gate {hp} {NDCG}={res[NDCG]:.4f} PCE={res['PCE']:.4f} {GINI}={res[GINI]:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tuning_gate.csv", index=False)
    return select_best(df, base_ndcg, "PCE")


#  stage: final 
def run_final(ctx, selected, train_mask, out_dir):
    g_gini, g_pce, g_gate = selected["global_gini"], selected["global_pce"], selected["gate"]
    rows = [
        {"method": "sasrec", **evaluate(ctx, "sasrec", ctx.test_data, None)},
        {"method": "sasrec_sae", **evaluate(ctx, "unsteered", ctx.test_data, None)},
    ]
    for name, cfg in (("global_popsteer_gini", g_gini), ("global_popsteer_pce", g_pce)):
        res = evaluate(ctx, "global", ctx.test_data, None, d_min=cfg["d_min"],
                       alphas=(cfg["alpha_pop"], cfg["alpha_unpop"]))
        rows.append({"method": name, **res})

    hp = {k: g_gate[k] for k in ("lr", "hidden_dim", "lam_cal", "lam_fair")}
    hp["hidden_dim"] = int(hp["hidden_dim"])
    for seed in FINAL_SEEDS:
        gate = train_gate(ctx, hp, train_mask, g_gate["d_min"], seed=seed)
        res = evaluate(ctx, "gate", ctx.test_data, None, d_min=g_gate["d_min"], gate=gate)
        rows.append({"method": "user_adaptive_gate", "seed": seed, **res})

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "final_test_raw.csv", index=False)
    summary = raw.drop(columns="seed", errors="ignore").groupby("method", sort=False).agg(["mean", "std"])
    summary.to_csv(out_dir / "final_test_summary.csv")
    print("\n=== Test results (gate: mean/std over seeds) ===")
    print(summary.round(4).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True, help="Trained SASRec_SAE checkpoint")
    parser.add_argument("--stage", choices=["global", "gate", "final", "all"], default="all")
    parser.add_argument("--out_dir", default=str(RESULTS_DIR / "protocol"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sel_path = out_dir / "selected_configs.json"
    selected = json.loads(sel_path.read_text()) if sel_path.exists() else {}

    def save_selected():
        sel_path.write_text(json.dumps(selected, indent=2, default=lambda o: o.item()))

    ctx = load_context(args.model_path, device_override=args.device)
    train_mask, select_mask = split_validation_users(ctx, out_dir)

    if args.stage in ("global", "all"):
        df, base = tune_global(ctx, select_mask, out_dir)
        selected["base_val_ndcg"] = float(base[NDCG])
        selected["global_gini"] = select_best(df, base[NDCG], GINI)
        selected["global_pce"] = select_best(df, base[NDCG], "PCE")
        save_selected()

    if args.stage in ("gate", "all"):
        d_min = selected["global_pce"]["d_min"]  # gate reuses the same neuron set
        selected["gate"] = tune_gate(ctx, (train_mask, select_mask), d_min,
                                     selected["base_val_ndcg"], out_dir)
        save_selected()

    if args.stage in ("final", "all"):
        run_final(ctx, selected, train_mask, out_dir)


if __name__ == "__main__":
    main()