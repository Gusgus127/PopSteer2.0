#!/usr/bin/env python3
"""Step 2: User-Adaptive PopSteer (Learned MLP Steering Gate).

Trains a lightweight MLP gate on the validation split while keeping both
SASRec and the SAE completely frozen, then evaluates on the test split
against Unsteered SASRec_SAE and Global PopSteer.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from recbole.model.sequential_recommender.sasrec import SASRec
from recbole.quick_start import load_data_and_model
from recbole.utils import utils

from recbole.data import create_dataset, data_preparation
from recbole.utils import get_model, init_seed


BANDS = ("niche", "middle", "popular")


class SteeringGate(nn.Module):
    """Maps per-user popularity features + unsteered gap to (alpha_pop, alpha_unpop)."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, max_alpha: float = 3.0):
        super().__init__()
        self.max_alpha = max_alpha
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
            nn.Tanh(),
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, state_features: torch.Tensor) -> torch.Tensor:
        return self.net(state_features) * self.max_alpha


def build_base_steering_vectors(
    dataset_name: str,
    sae: nn.Module,
    d_min: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Factor PopSteer's steering vector into unit-scaled pop and unpop basis vectors."""
    pop_neurons, unpop_neurons = utils.get_extreme_correlations(
        "user/cohens_d.csv", dataset=dataset_name
    )
    combined = [(i, d, "pop") for i, d in pop_neurons] + [
        (i, d, "unpop") for i, d in unpop_neurons
    ]
    top_neurons = [t for t in combined if abs(t[1]) >= d_min]

    stats = pd.read_csv(f"./dataset/{dataset_name}/user/neuron_stats.csv")
    pop_base = torch.zeros(sae.hidden_dim, device=device, dtype=torch.float32)
    unpop_base = torch.zeros(sae.hidden_dim, device=device, dtype=torch.float32)

    pop_ds = [abs(d) for _, d, g in top_neurons if g == "pop"]
    unpop_ds = [abs(d) for _, d, g in top_neurons if g == "unpop"]
    max_pop = max(pop_ds) if pop_ds else 1.0
    max_unpop = max(unpop_ds) if unpop_ds else 1.0

    for neuron_idx, d_val, group in top_neurons:
        sd = float(stats.iloc[neuron_idx]["sd"])
        if group == "pop":
            pop_base[neuron_idx] = -(abs(d_val) / max_pop) * sd
        else:
            unpop_base[neuron_idx] = +(abs(d_val) / max_unpop) * sd

    return pop_base, unpop_base


def load_popularity_tensors(
    dataset,
    results_dir: Path,
    device: torch.device,
    context_k: int = 50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align Step 1 CSVs to RecBole's internal user_id and item_id indices."""
    item_df = pd.read_csv(results_dir / "item_popularity.csv")
    user_df = pd.read_csv(results_dir / "user_popularity_profiles.csv")

    item_tok2id = dataset.field2token_id["item_id"]
    user_tok2id = dataset.field2token_id["user_id"]

    n_items = dataset.item_num
    n_users = dataset.user_num

    # Item bin matrix [n_items, 3] and continuous percentile [n_items]
    item_bins = torch.zeros((n_items, 3), dtype=torch.float32, device=device)
    item_pct = torch.zeros(n_items, dtype=torch.float32, device=device)
    band_to_idx = {b: idx for idx, b in enumerate(BANDS)}

    for row in item_df.itertuples(index=False):
        tok = str(row.item_id)
        if tok in item_tok2id:
            iid = item_tok2id[tok]
            item_bins[iid, band_to_idx[row.pop_band]] = 1.0
            item_pct[iid] = float(row.pop_percentile)

    # User target distribution P_u [n_users, 3] and summary stats [n_users, 3]
    suf = f"last{context_k}"
    user_p = torch.full((n_users, 3), 1.0 / 3.0, dtype=torch.float32, device=device)
    user_stats = torch.zeros((n_users, 3), dtype=torch.float32, device=device)

    for row in user_df.itertuples(index=False):
        tok = str(row.user_id)
        if tok in user_tok2id:
            uid = user_tok2id[tok]
            user_p[uid, 0] = float(getattr(row, f"target_niche_share_{suf}"))
            user_p[uid, 1] = float(getattr(row, f"target_middle_share_{suf}"))
            user_p[uid, 2] = float(getattr(row, f"target_popular_share_{suf}"))
            user_stats[uid, 0] = float(getattr(row, f"pop_mean_{suf}"))
            user_stats[uid, 1] = float(getattr(row, f"pop_std_{suf}"))
            user_stats[uid, 2] = float(row.pop_mean_full)

    return item_bins, item_pct, user_p, user_stats


def jsd_loss(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p + eps) - torch.log(m + eps))).sum(dim=-1)
    kl_qm = (q * (torch.log(q + eps) - torch.log(m + eps))).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm).mean()


def steered_sae_forward(
    sae: nn.Module,
    x_u: torch.Tensor,
    alphas: torch.Tensor | None,
    pop_base: torch.Tensor,
    unpop_base: torch.Tensor,
) -> torch.Tensor:
    """Run frozen SAE with optional per-user alphas [B, 2]."""
    pre_acts = sae.encoder(x_u - sae.b_dec)
    if alphas is not None:
        pre_acts = (
            pre_acts
            + alphas[:, 0:1] * pop_base.unsqueeze(0)
            + alphas[:, 1:2] * unpop_base.unsqueeze(0)
        )
    relu_acts = F.relu(pre_acts)
    z_hard = sae.topk_activation(relu_acts, sequences=None, save_result=False)
    z = z_hard + (relu_acts - relu_acts.detach()) if torch.is_grad_enabled() else z_hard
    return z @ sae.W_dec + sae.b_dec


def build_gate_inputs(
    uids: torch.Tensor,
    scores_unsteered: torch.Tensor,
    item_bins: torch.Tensor,
    user_p: torch.Tensor,
    user_stats: torch.Tensor,
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 12-D gate input [user_stats(3), P_u(3), Q_u0(3), Q_u0 - P_u(3)]."""
    p_u = user_p[uids]
    stats_u = user_stats[uids]
    pi_0 = F.softmax(scores_unsteered / tau, dim=-1)
    q_0 = pi_0 @ item_bins
    gap = q_0 - p_u
    return torch.cat([stats_u, p_u, q_0, gap], dim=-1), p_u


def compute_gini(item_counts: np.ndarray) -> float:
    x = np.sort(item_counts.astype(np.float64))
    n = len(x)
    total = x.sum()
    if total == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x) / (n * total)) - (n + 1.0) / n)


def compute_pce(
    hist_pcts_list: list[np.ndarray],
    rec_pcts_list: list[np.ndarray],
    n_quantiles: int = 10,
) -> float:
    """Popularity Calibration Error (PCE) from SPREE (Schirmer et al., 2026)."""
    taus = np.linspace(0.1, 0.9, n_quantiles)
    emp_cdf = np.zeros(n_quantiles, dtype=np.float64)
    for h_pct, r_pct in zip(hist_pcts_list, rec_pcts_list):
        q_vals = np.quantile(r_pct, taus)
        emp_cdf += np.array([(h_pct <= q).mean() for q in q_vals])
    emp_cdf /= max(len(hist_pcts_list), 1)
    return float(np.mean((emp_cdf - taus) ** 2))


@torch.no_grad()
def evaluate_method(
    mode: str,
    model,
    eval_data,
    item_bins: torch.Tensor,
    item_pct: torch.Tensor,
    user_p: torch.Tensor,
    user_stats: torch.Tensor,
    pop_base: torch.Tensor,
    unpop_base: torch.Tensor,
    gate: nn.Module | None,
    tau: float,
    global_alphas: tuple[float, float],
    top_k: int = 10,
    device: torch.device = torch.device("cpu"),
    user_mask: torch.Tensor | None = None,
) -> dict:
    """Evaluate unsteered, global PopSteer, or learned gate on test_data."""
    model.eval()
    if gate is not None:
        gate.eval()

    sae = model.sae_module_u
    item_embs = model.item_embedding.weight
    n_items = item_embs.size(0)

    ndcgs, recalls, jsds = [], [], []
    exposure_counts = np.zeros(n_items, dtype=np.int64)
    hist_pcts_list, rec_pcts_list = [], []
    item_pct_np = item_pct.cpu().numpy()

    for batch in eval_data:
        interaction, history_index, positive_u, positive_i = batch
        interaction = interaction.to(device)
        uids = interaction[model.USER_ID]

        keep = (
            torch.ones_like(uids, dtype=torch.bool)
            if user_mask is None
            else user_mask[uids]
        )
        keep_np = keep.cpu().numpy()

        item_seq = interaction[model.ITEM_SEQ]
        item_seq_len = interaction[model.ITEM_SEQ_LEN]

        x_u = SASRec.forward(model, item_seq, item_seq_len)
        x_unsteered = steered_sae_forward(sae, x_u, None, pop_base, unpop_base)
        scores_0 = x_unsteered @ item_embs.T
        scores_0[:, 0] = -1e9
        if history_index is not None: scores_0[history_index[0], history_index[1]] = -1e9

        if mode == "sasrec":
            scores = x_u @ item_embs.T
            scores[:, 0] = -1e9
            if history_index is not None: scores[history_index[0], history_index[1]] = -1e9
        elif mode == "unsteered":
            scores = scores_0
        elif mode == "global":
            alphas = torch.tensor(
                global_alphas, dtype=torch.float32, device=device
            ).unsqueeze(0).expand(x_u.size(0), 2)
            x_st = steered_sae_forward(sae, x_u, alphas, pop_base, unpop_base)
            scores = x_st @ item_embs.T
            scores[:, 0] = -1e9
            if history_index is not None: scores[history_index[0], history_index[1]] = -1e9
        else:  # "gate"
            gate_in, _ = build_gate_inputs(
                uids, scores_0, item_bins, user_p, user_stats, tau
            )
            alphas = gate(gate_in)
            x_st = steered_sae_forward(sae, x_u, alphas, pop_base, unpop_base)
            scores = x_st @ item_embs.T
            scores[:, 0] = -1e9
            if history_index is not None: scores[history_index[0], history_index[1]] = -1e9

        topk_ids = torch.topk(scores, top_k, dim=-1).indices  # [B, K]

        # Accuracy (NDCG@K, Recall@K)
        pos_i_np = positive_i.cpu().numpy()
        pos_u_np = positive_u.cpu().numpy()
        topk_np = topk_ids.cpu().numpy()

        for u_idx, target_item in zip(pos_u_np, pos_i_np):
            if not keep_np[u_idx]:
                continue
            recs = topk_np[u_idx]
            hits = np.where(recs == target_item)[0]
            if len(hits) > 0:
                recalls.append(1.0)
                ndcgs.append(1.0 / np.log2(hits[0] + 2.0))
            else:
                recalls.append(0.0)
                ndcgs.append(0.0)

        # Exposure & Calibration (JSD, PCE)
        for b_idx in range(topk_ids.size(0)):
            if not keep_np[b_idx]:
                continue
            recs = topk_np[b_idx]
            for iid in recs:
                exposure_counts[iid] += 1

            q_hard = item_bins[topk_ids[b_idx]].mean(dim=0, keepdim=True)
            p_hard = user_p[uids[b_idx]].unsqueeze(0)
            jsds.append(float(jsd_loss(p_hard, q_hard).item()))

            seq_items = item_seq[b_idx].cpu().numpy()
            seq_items = seq_items[seq_items > 0]
            if len(seq_items) > 0:
                hist_pcts_list.append(item_pct_np[seq_items])
                rec_pcts_list.append(item_pct_np[recs])

    # Exclude padding item 0 from catalog fairness metrics
    catalog_counts = exposure_counts[1:]
    coverage = float((catalog_counts > 0).mean())
    gini = compute_gini(catalog_counts)
    pce = compute_pce(hist_pcts_list, rec_pcts_list)

    return {
        "method": mode,
        f"NDCG@{top_k}": float(np.mean(ndcgs)),
        f"Recall@{top_k}": float(np.mean(recalls)),
        f"Gini@{top_k}": gini,
        f"Coverage@{top_k}": coverage,
        "Mean_JSD": float(np.mean(jsds)),
        "PCE": pce,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained SASRec_SAE .pth checkpoint")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--tau", type=float, default=0.3, help="Softmax temperature for differentiable calibration")
    parser.add_argument("--lam_cal", type=float, default=2.0, help="Weight for user-level JSD calibration loss")
    parser.add_argument("--lam_fair", type=float, default=0.05, help="Weight for batch-level entropy fairness loss")
    parser.add_argument("--max_alpha", type=float, default=3.0)
    parser.add_argument("--d_min", type=float, default=1.0)
    parser.add_argument("--global_alpha_pop", type=float, default=1.0)
    parser.add_argument("--global_alpha_unpop", type=float, default=1.0)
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
    device = config["device"]
    dataset_name = config["dataset"]
    results_dir = Path(f"./dataset/{dataset_name}/results")

    # Freeze both SASRec and SAE completely
    for param in model.parameters():
        param.requires_grad = False
    model.eval()

    sae = model.sae_module_u
    item_embs = model.item_embedding.weight

    pop_base, unpop_base = build_base_steering_vectors(
        dataset_name, sae, d_min=args.d_min, device=device
    )
    item_bins, item_pct, user_p, user_stats = load_popularity_tensors(
        dataset, results_dir, device=device
    )

    gate = SteeringGate(in_dim=12, hidden_dim=64, max_alpha=args.max_alpha).to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=args.lr)

    # --- Train MLP Gate on Validation Split ---
    r0 = c0 = f0 = None
    best_loss = float("inf")
    gate_ckpt = results_dir / "steering_gate.pt"

    for epoch in range(1, args.epochs + 1):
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
                if history_index is not None: scores_0[history_index[0], history_index[1]] = -1e9
                gate_in, p_u = build_gate_inputs(
                    uids, scores_0, item_bins, user_p, user_stats, args.tau
                )

            alphas = gate(gate_in)
            x_steered = steered_sae_forward(sae, x_u, alphas, pop_base, unpop_base)
            scores = x_steered @ item_embs.T
            scores[:, 0] = -1e9
            if history_index is not None: scores[history_index[0], history_index[1]] = -1e9

            # 1. Ranking loss (protects NDCG / Recall)
            rank_loss = F.cross_entropy(scores[positive_u], target_items)

            # 2. User-level calibration loss (JSD)
            pi_hat = F.softmax(scores / args.tau, dim=-1)
            q_hat = pi_hat @ item_bins
            cal_loss = jsd_loss(p_u, q_hat)

            # 3. System-level fairness loss (negative entropy of batch exposure)
            pi_bar = pi_hat[:, 1:].mean(dim=0)
            fair_loss = (pi_bar * torch.log(pi_bar + 1e-8)).sum()

            if r0 is None:
                r0 = rank_loss.detach().abs().clamp(min=1e-8)
                c0 = cal_loss.detach().abs().clamp(min=1e-8)
                f0 = fair_loss.detach().abs().clamp(min=1e-8)

            loss = (rank_loss / r0) + args.lam_cal * (cal_loss / c0) + args.lam_fair * (fair_loss / f0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        print(f"Epoch {epoch:02d}/{args.epochs} | Valid Loss: {avg_loss:.4f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(gate.state_dict(), gate_ckpt)

    # --- Evaluate on Test Split ---
    gate.load_state_dict(torch.load(gate_ckpt, map_location=device))
    rows = []
    for mode in ("unsteered", "global", "gate"):
        res = evaluate_method(
            mode=mode,
            model=model,
            eval_data=test_data,
            item_bins=item_bins,
            item_pct=item_pct,
            user_p=user_p,
            user_stats=user_stats,
            pop_base=pop_base,
            unpop_base=unpop_base,
            gate=gate if mode == "gate" else None,
            tau=args.tau,
            global_alphas=(args.global_alpha_pop, args.global_alpha_unpop),
            top_k=10,
            device=device,
        )
        rows.append(res)

    results_df = pd.DataFrame(rows)
    print("\n=== Test Set Comparison ===")
    print(results_df.to_string(index=False))
    out_csv = results_dir / "gate_comparison_results.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved comparison to {out_csv}")


if __name__ == "__main__":
    main()