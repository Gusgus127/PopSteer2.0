#!/usr/bin/env python3
"""Evaluate No Steering, Global Steering, and Gate across nested 5/10/20% tiers with per-tier Gini & Coverage."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender.sasrec import SASRec
from recbole.utils import get_model, init_seed

from extension.steering_gate import (
    SteeringGate,
    build_base_steering_vectors,
    build_gate_inputs,
    compute_gini,
    compute_pce,
    jsd_loss,
    load_popularity_tensors,
    steered_sae_forward,
)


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


def load_nested_segment_masks(
    dataset,
    results_dir: Path,
) -> dict[str, np.ndarray]:
    """Align user_segments_full_hist_tiers.csv to RecBole user IDs [0 .. n_users - 1]."""
    tiers_path = results_dir / "user_segments_full_hist_tiers.csv"
    if not tiers_path.exists():
        raise FileNotFoundError(
            f"Missing {tiers_path}. Run `python extension/segment_users.py --dataset ml-1m` first."
        )

    seg_df = pd.read_csv(tiers_path)
    user_tok2id = dataset.field2token_id["user_id"]
    n_users = dataset.user_num

    masks: dict[str, np.ndarray] = {
        "all_users": np.ones(n_users, dtype=bool),
        "niche_top5": np.zeros(n_users, dtype=bool),
        "niche_top10": np.zeros(n_users, dtype=bool),
        "niche_top20": np.zeros(n_users, dtype=bool),
        "balanced": np.zeros(n_users, dtype=bool),
        "popular_top20": np.zeros(n_users, dtype=bool),
        "popular_top10": np.zeros(n_users, dtype=bool),
        "popular_top5": np.zeros(n_users, dtype=bool),
    }

    for row in seg_df.itertuples(index=False):
        tok = str(row.user_id)
        if tok not in user_tok2id:
            continue
        uid = int(user_tok2id[tok])

        if hasattr(row, "is_niche_top5"):
            masks["niche_top5"][uid] = bool(row.is_niche_top5)
        if hasattr(row, "is_niche_top10"):
            masks["niche_top10"][uid] = bool(row.is_niche_top10)
        if hasattr(row, "is_niche_top20"):
            masks["niche_top20"][uid] = bool(row.is_niche_top20)
        if hasattr(row, "segment_20pct"):
            masks["balanced"][uid] = str(row.segment_20pct) == "balanced"
        if hasattr(row, "is_popular_top20"):
            masks["popular_top20"][uid] = bool(row.is_popular_top20)
        if hasattr(row, "is_popular_top10"):
            masks["popular_top10"][uid] = bool(row.is_popular_top10)
        if hasattr(row, "is_popular_top5"):
            masks["popular_top5"][uid] = bool(row.is_popular_top5)

    return masks


def _exposure_metrics_from_recs(
    rec_lists: list[np.ndarray],
    n_items: int,
) -> tuple[float, float]:
    """Compute catalog Coverage and Gini from a list of top-K recommendation arrays."""
    if not rec_lists:
        return float("nan"), float("nan")
    counts = np.zeros(n_items, dtype=np.int64)
    for recs in rec_lists:
        for iid in recs:
            counts[iid] += 1
    catalog_counts = counts[1:]  # exclude padding item 0
    if len(catalog_counts) == 0:
        return float("nan"), float("nan")
    coverage = float((catalog_counts > 0).mean())
    gini = compute_gini(catalog_counts)
    return coverage, gini


@torch.no_grad()
def evaluate_mode_nested_tiers(
    mode: str,
    model,
    eval_data,
    item_bins: torch.Tensor,
    item_pct: torch.Tensor,
    user_p: torch.Tensor,
    user_stats: torch.Tensor,
    pop_base: torch.Tensor,
    unpop_base: torch.Tensor,
    gate: torch.nn.Module | None,
    tau: float,
    global_alphas: tuple[float, float],
    tier_masks: dict[str, np.ndarray],
    top_k: int = 10,
    device: torch.device = torch.device("cpu"),
) -> list[dict]:
    """Evaluate one steering mode across all nested user tiers with per-tier Gini & Coverage."""
    model.eval()
    if gate is not None:
        gate.eval()

    sae = model.sae_module_u
    item_embs = model.item_embedding.weight
    n_items = item_embs.size(0)

    eval_uids: list[int] = []
    eval_ndcgs: list[float] = []
    eval_recalls: list[float] = []
    eval_jsds: list[float] = []
    eval_hist_pcts: list[np.ndarray] = []
    eval_rec_pcts: list[np.ndarray] = []
    eval_rec_band_shares: list[np.ndarray] = []
    eval_topk_recs: list[np.ndarray] = []

    all_batch_recs: list[np.ndarray] = []
    item_pct_np = item_pct.cpu().numpy()
    item_bins_np = item_bins.cpu().numpy()

    for batch in eval_data:
        interaction, history_index, positive_u, positive_i = batch
        interaction = interaction.to(device)
        uids = interaction[model.USER_ID]
        item_seq = interaction[model.ITEM_SEQ]
        item_seq_len = interaction[model.ITEM_SEQ_LEN]

        x_u = SASRec.forward(model, item_seq, item_seq_len)
        x_unsteered = steered_sae_forward(sae, x_u, None, pop_base, unpop_base)
        scores_0 = x_unsteered @ item_embs.T
        scores_0[:, 0] = -1e9
        if history_index is not None:
            scores_0[history_index[0], history_index[1]] = -1e9

        if mode == "unsteered":
            scores = scores_0
        elif mode == "global":
            alphas = (
                torch.tensor(global_alphas, dtype=torch.float32, device=device)
                .unsqueeze(0)
                .expand(x_u.size(0), 2)
            )
            x_st = steered_sae_forward(sae, x_u, alphas, pop_base, unpop_base)
            scores = x_st @ item_embs.T
            scores[:, 0] = -1e9
            if history_index is not None:
                scores[history_index[0], history_index[1]] = -1e9
        elif mode == "gate":
            if gate is None:
                raise ValueError("gate must be provided when mode='gate'.")
            gate_in, _ = build_gate_inputs(
                uids, scores_0, item_bins, user_p, user_stats, tau
            )
            alphas = gate(gate_in)
            x_st = steered_sae_forward(sae, x_u, alphas, pop_base, unpop_base)
            scores = x_st @ item_embs.T
            scores[:, 0] = -1e9
            if history_index is not None:
                scores[history_index[0], history_index[1]] = -1e9
        else:
            raise ValueError(f"Unknown mode: {mode}")

        topk_ids = torch.topk(scores, top_k, dim=-1).indices
        topk_np = topk_ids.cpu().numpy()
        uids_np = uids.cpu().numpy()
        pos_u_np = positive_u.cpu().numpy()
        pos_i_np = positive_i.cpu().numpy()

        for b_idx in range(topk_ids.size(0)):
            all_batch_recs.append(topk_np[b_idx])

        for u_idx, target_item in zip(pos_u_np, pos_i_np):
            uid_int = int(uids_np[u_idx])
            recs = topk_np[u_idx]

            hits = np.where(recs == target_item)[0]
            if len(hits) > 0:
                eval_recalls.append(1.0)
                eval_ndcgs.append(1.0 / np.log2(hits[0] + 2.0))
            else:
                eval_recalls.append(0.0)
                eval_ndcgs.append(0.0)

            q_hard = item_bins[topk_ids[u_idx]].mean(dim=0, keepdim=True)
            p_hard = user_p[uids[u_idx]].unsqueeze(0)
            eval_jsds.append(float(jsd_loss(p_hard, q_hard).item()))

            eval_rec_band_shares.append(item_bins_np[recs].mean(axis=0))
            eval_topk_recs.append(recs)

            seq_items = item_seq[u_idx].cpu().numpy()
            seq_items = seq_items[seq_items > 0]
            if len(seq_items) > 0:
                eval_hist_pcts.append(item_pct_np[seq_items])
                eval_rec_pcts.append(item_pct_np[recs])
            else:
                eval_hist_pcts.append(np.array([], dtype=np.float64))
                eval_rec_pcts.append(np.array([], dtype=np.float64))

            eval_uids.append(uid_int)

    catalog_coverage, catalog_gini = _exposure_metrics_from_recs(all_batch_recs, n_items)

    uids_arr = np.asarray(eval_uids, dtype=np.int64)
    ndcgs_arr = np.asarray(eval_ndcgs, dtype=np.float64)
    recalls_arr = np.asarray(eval_recalls, dtype=np.float64)
    jsds_arr = np.asarray(eval_jsds, dtype=np.float64)
    shares_arr = (
        np.vstack(eval_rec_band_shares)
        if eval_rec_band_shares
        else np.zeros((0, 3), dtype=np.float64)
    )

    mode_label_map = {
        "unsteered": "no_steering",
        "global": "global_steering",
        "gate": "personalized_steering",
    }

    rows: list[dict] = []
    for tier_name in TIER_ORDER:
        mask = tier_masks[tier_name]
        idx = np.where(mask[uids_arr])[0]

        valid_pairs = [
            (h, r)
            for u, h, r in zip(eval_uids, eval_hist_pcts, eval_rec_pcts)
            if mask[u] and len(h) > 0 and len(r) > 0
        ]
        pce_val = (
            compute_pce([p[0] for p in valid_pairs], [p[1] for p in valid_pairs])
            if valid_pairs
            else float("nan")
        )

        tier_recs = [eval_topk_recs[i] for i in idx]
        tier_coverage, tier_gini = _exposure_metrics_from_recs(tier_recs, n_items)

        rows.append(
            {
                "mode": mode,
                "steering_type": mode_label_map.get(mode, mode),
                "user_tier": tier_name,
                "n_eval": int(len(idx)),
                f"NDCG@{top_k}": float(np.mean(ndcgs_arr[idx])) if len(idx) else float("nan"),
                f"Recall@{top_k}": float(np.mean(recalls_arr[idx])) if len(idx) else float("nan"),
                "Mean_JSD": float(np.mean(jsds_arr[idx])) if len(idx) else float("nan"),
                "PCE": pce_val,
                f"Gini@{top_k}": tier_gini,
                f"Coverage@{top_k}": tier_coverage,
                f"rec_niche_share@{top_k}": float(np.mean(shares_arr[idx, 0])) if len(idx) else float("nan"),
                f"rec_balanced_mid_share@{top_k}": float(np.mean(shares_arr[idx, 1])) if len(idx) else float("nan"),
                f"rec_popular_share@{top_k}": float(np.mean(shares_arr[idx, 2])) if len(idx) else float("nan"),
                f"Gini@{top_k}_catalog": catalog_gini,
                f"Coverage@{top_k}_catalog": catalog_coverage,
            }
        )

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate No Steering, Global Steering, and Gate across nested 5/10/20% tiers."
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained SASRec_SAE .pth")
    parser.add_argument("--gate_path", type=str, required=True, help="Path to trained steering_gate.pt")
    parser.add_argument("--dataset", type=str, default="ml-1m")
    parser.add_argument("--data_path", type=str, default="dataset/ml-1m")
    parser.add_argument("--split", type=str, default="test", choices=["valid", "test"])
    parser.add_argument("--alpha_pop", type=float, default=1.0)
    parser.add_argument("--alpha_unpop", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=0.3)
    parser.add_argument("--max_alpha", type=float, default=3.0)
    parser.add_argument("--d_min", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cpu")
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    config["dataset"] = args.dataset
    config["data_path"] = args.data_path
    config["device"] = device
    if args.eval_batch_size is not None:
        config["eval_batch_size"] = args.eval_batch_size

    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    _, valid_data, test_data = data_preparation(config, dataset)
    eval_data = test_data if args.split == "test" else valid_data

    model = get_model(config["model"])(config, eval_data._dataset).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    results_dir = Path(f"./dataset/{args.dataset}/results")
    pop_base, unpop_base = build_base_steering_vectors(
        args.dataset, model.sae_module_u, d_min=args.d_min, device=device
    )
    item_bins, item_pct, user_p, user_stats = load_popularity_tensors(
        dataset, results_dir, device=device
    )
    tier_masks = load_nested_segment_masks(dataset, results_dir)

    gate = SteeringGate(in_dim=12, hidden_dim=64, max_alpha=args.max_alpha).to(device)
    gate.load_state_dict(torch.load(args.gate_path, map_location=device))
    gate.eval()

    all_rows: list[dict] = []
    for mode in ("unsteered", "global", "gate"):
        all_rows.extend(
            evaluate_mode_nested_tiers(
                mode=mode,
                model=model,
                eval_data=eval_data,
                item_bins=item_bins,
                item_pct=item_pct,
                user_p=user_p,
                user_stats=user_stats,
                pop_base=pop_base,
                unpop_base=unpop_base,
                gate=gate if mode == "gate" else None,
                tau=args.tau,
                global_alphas=(args.alpha_pop, args.alpha_unpop),
                tier_masks=tier_masks,
                top_k=args.top_k,
                device=device,
            )
        )

    out_df = pd.DataFrame(all_rows)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)

    print("\n=== Nested Full-History Tier Evaluation (Including Per-Tier Gini & Coverage) ===")
    print(out_df.to_string(index=False))

    out_csv = results_dir / f"full_segment_tiers_eval_{args.split}.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved nested evaluation CSV -> {out_csv}")


if __name__ == "__main__":
    main()