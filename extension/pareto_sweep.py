#!/usr/bin/env python3
"""Pareto Frontier Sweep: Global PopSteer (alpha) vs. User-Adaptive Gate (w_cal)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F

from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender.sasrec import SASRec
from recbole.utils import get_model, init_seed

from extension.steering_gate import (
    SteeringGate,
    build_base_steering_vectors,
    build_gate_inputs,
    evaluate_method,
    jsd_loss,
    load_popularity_tensors,
    steered_sae_forward,
)


def train_normalized_gate(
    model,
    valid_data,
    item_bins,
    user_p,
    user_stats,
    pop_base,
    unpop_base,
    w_cal: float,
    w_fair: float,
    epochs: int,
    lr: float,
    tau: float,
    max_alpha: float,
    device,
) -> SteeringGate:
    sae = model.sae_module_u
    item_embs = model.item_embedding.weight
    gate = SteeringGate(in_dim=12, hidden_dim=64, max_alpha=max_alpha).to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=lr)

    r0 = c0 = f0 = None
    best_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        gate.train()
        total_loss = 0.0
        n_batches = 0

        for batch in valid_data:
            interaction, history_index, positive_u, positive_i = batch
            interaction = interaction.to(device)
            uids = interaction[model.USER_ID]
            item_seq = interaction[model.ITEM_SEQ]
            item_seq_len = interaction[model.ITEM_SEQ_LEN]
            target_items = positive_i.to(device)

            with torch.no_grad():
                x_u = SASRec.forward(model, item_seq, item_seq_len)
                x_0 = steered_sae_forward(sae, x_u, None, pop_base, unpop_base)
                scores_0 = x_0 @ item_embs.T
                scores_0[:, 0] = -1e9
                if history_index is not None:
                    scores_0[history_index[0], history_index[1]] = -1e9
                gate_in, p_u = build_gate_inputs(
                    uids, scores_0, item_bins, user_p, user_stats, tau
                )

            alphas = gate(gate_in)
            x_steered = steered_sae_forward(sae, x_u, alphas, pop_base, unpop_base)
            scores = x_steered @ item_embs.T
            scores[:, 0] = -1e9
            if history_index is not None:
                scores[history_index[0], history_index[1]] = -1e9

            rank_loss = F.cross_entropy(scores[positive_u], target_items)
            pi_hat = F.softmax(scores / tau, dim=-1)
            q_hat = pi_hat @ item_bins
            cal_loss = jsd_loss(p_u, q_hat)
            pi_bar = pi_hat[:, 1:].mean(dim=0)
            fair_loss = (pi_bar * torch.log(pi_bar + 1e-8)).sum()

            if r0 is None:
                r0 = rank_loss.detach().abs().clamp(min=1e-8)
                c0 = cal_loss.detach().abs().clamp(min=1e-8)
                f0 = fair_loss.detach().abs().clamp(min=1e-8)

            loss = (rank_loss / r0) + w_cal * (cal_loss / c0) + w_fair * (fair_loss / f0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}

    gate.load_state_dict(best_state)
    return gate


def plot_pareto(df: pd.DataFrame, x_col: str, xlabel: str, out_path: Path):
    plt.figure(figsize=(6.5, 4.5))
    for method, marker, label in [
        ("global", "o-", "Global PopSteer (α sweep)"),
        ("gate", "s-", "User-Adaptive Gate (w_cal sweep)"),
    ]:
        sub = df[df["method"] == method]
        plt.plot(sub[x_col], sub["NDCG@10"], marker, label=label, linewidth=2)
        for _, row in sub.iterrows():
            plt.annotate(
                f"{row['param_val']:.2g}",
                (row[x_col], row["NDCG@10"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )

    un = df[df["method"] == "unsteered"].iloc[0]
    plt.scatter([un[x_col]], [un["NDCG@10"]], marker="*", s=140, zorder=5, label="Unsteered")
    plt.xlabel(xlabel)
    plt.ylabel("NDCG@10 (higher is better)")
    plt.title(f"Pareto Frontier: NDCG@10 vs. {x_col}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="saved/sasrec_ml-1m-44.pth")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--tau", type=float, default=0.3)
    parser.add_argument("--w_fair", type=float, default=0.05)
    parser.add_argument("--max_alpha", type=float, default=3.0)
    parser.add_argument("--d_min", type=float, default=1.0)
    args = parser.parse_args()

    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    config["dataset"] = "ml-1m"
    config["data_path"] = "dataset/ml-1m"
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    device = config["device"]
    dataset_name = config["dataset"]
    results_dir = Path(f"./dataset/{dataset_name}/results")

    pop_base, unpop_base = build_base_steering_vectors(
        dataset_name, model.sae_module_u, d_min=args.d_min, device=device
    )
    item_bins, item_pct, user_p, user_stats = load_popularity_tensors(
        dataset, results_dir, device=device
    )

    rows = []

    # 1. Unsteered baseline
    res = evaluate_method(
        "unsteered", model, test_data, item_bins, item_pct, user_p, user_stats,
        pop_base, unpop_base, None, args.tau, (0.0, 0.0), top_k=10, device=device,
    )
    res["param_name"], res["param_val"] = "alpha", 0.0
    rows.append(res)

    # 2. Global PopSteer alpha sweep
    for alpha in [0.5, 1.0, 1.5, 2.0, 2.5]:
        res = evaluate_method(
            "global", model, test_data, item_bins, item_pct, user_p, user_stats,
            pop_base, unpop_base, None, args.tau, (alpha, alpha), top_k=10, device=device,
        )
        res["param_name"], res["param_val"] = "alpha", alpha
        rows.append(res)
        print(f"[Global alpha={alpha}] NDCG@10={res['NDCG@10']:.4f} | JSD={res['Mean_JSD']:.4f} | Gini={res['Gini@10']:.4f}")

    # 3. User-Adaptive Gate w_cal sweep
    for w_cal in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0]:
        gate = train_normalized_gate(
            model, valid_data, item_bins, user_p, user_stats,
            pop_base, unpop_base, w_cal=w_cal, w_fair=args.w_fair,
            epochs=args.epochs, lr=args.lr, tau=args.tau,
            max_alpha=args.max_alpha, device=device,
        )
        res = evaluate_method(
            "gate", model, test_data, item_bins, item_pct, user_p, user_stats,
            pop_base, unpop_base, gate, args.tau, (0.0, 0.0), top_k=10, device=device,
        )
        res["param_name"], res["param_val"] = "w_cal", w_cal
        rows.append(res)
        print(f"[Gate w_cal={w_cal}] NDCG@10={res['NDCG@10']:.4f} | JSD={res['Mean_JSD']:.4f} | Gini={res['Gini@10']:.4f}")

    df = pd.DataFrame(rows)
    out_csv = results_dir / "pareto_sweep_results.csv"
    df.to_csv(out_csv, index=False)
    print("\n=== Pareto Sweep Results ===")
    print(df.to_string(index=False))

    plot_pareto(df, "Mean_JSD", "Mean JSD (lower is better)", results_dir / "pareto_ndcg_vs_jsd.png")
    plot_pareto(df, "Gini@10", "Gini@10 (lower is better)", results_dir / "pareto_ndcg_vs_gini.png")
    print(f"\nSaved CSV and plots to {results_dir}")


if __name__ == "__main__":
    main()