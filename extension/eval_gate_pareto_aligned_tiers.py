#!/usr/bin/env python3
"""Evaluate Unsteered, Global PopSteer, and a pre-trained SteeringGate checkpoint
using `evaluate_method` from `pareto_sweep_3.py` / `extension.steering_gate`,
the `w_cal = 2.0` sweep hyperparameter defaults, and the user groups from `segment_users.py`.
"""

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
    evaluate_method,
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


def load_tier_masks(dataset, results_dir: Path) -> dict[str, np.ndarray]:
    """Load user groups defined by segment_users.py (user_segments_full_hist_tiers.csv)."""
    tiers_path = results_dir / "user_segments_full_hist_tiers.csv"
    if not tiers_path.exists():
        raise FileNotFoundError(
            f"Missing {tiers_path}. Run extension/segment_users.py first."
        )

    seg_df = pd.read_csv(tiers_path)
    user_tok2id = dataset.field2token_id["user_id"]
    n_users = dataset.user_num

    masks = {name: np.zeros(n_users, dtype=bool) for name in TIER_ORDER}
    masks["all_users"][:] = True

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


def _exposure_stats(rec_lists: list[np.ndarray], n_items: int) -> tuple[float, float]:
    if not rec_lists:
        return float("nan"), float("nan")
    counts = np.zeros(n_items, dtype=np.int64)
    for recs in rec_lists:
        for iid in recs:
            counts[iid] += 1
    catalog = counts[1:]
    if len(catalog) == 0:
        return float("nan"), float("nan")
    return float((catalog > 0).mean()), compute_gini(catalog)


def load_pretrained_gate(
    gate_path: Path,
    in_dim: int = 12,
    hidden_dim: int = 64,
    max_alpha: float = 3.0,
    device: torch.device = torch.device("cpu"),
) -> SteeringGate:
    if not gate_path.exists():
        raise FileNotFoundError(f"Gate checkpoint not found: {gate_path}")

    gate = SteeringGate(in_dim=in_dim, hidden_dim=hidden_dim, max_alpha=max_alpha).to(device)
    state = torch.load(gate_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    gate.load_state_dict(state)
    gate.eval()
    for p in gate.parameters():
        p.requires_grad = False
    return gate


@torch.no_grad()
def evaluate_mode_by_tier(
    mode: str,
    param_name: str,
    param_val: float,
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
    overall_res = evaluate_method(
        mode,
        model,
        eval_data,
        item_bins,
        item_pct,
        user_p,
        user_stats,
        pop_base,
        unpop_base,
        gate,
        tau,
        global_alphas,
        top_k=top_k,
        device=device,
    )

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
    eval_band_shares: list[np.ndarray] = []
    eval_topk_recs: list[np.ndarray] = []

    item_pct_np = item_pct.cpu().numpy()
    item_bins_np = item_bins.cpu().numpy()

    for batch in eval_data:
        interaction, history_index, positive_u, positive_i = batch
        interaction = interaction.to(device)
        uids = interaction[model.USER_ID]
        item_seq = interaction[model.ITEM_SEQ]
        item_seq_len = interaction[model.ITEM_SEQ_LEN]

        x_u = SASRec.forward(model, item_seq, item_seq_len)
        x_0 = steered_sae_forward(sae, x_u, None, pop_base, unpop_base)
        scores_0 = x_0 @ item_embs.T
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
                raise ValueError("gate cannot be None when mode='gate'.")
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

            eval_band_shares.append(item_bins_np[recs].mean(axis=0))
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

    uids_arr = np.asarray(eval_uids, dtype=np.int64)
    ndcgs_arr = np.asarray(eval_ndcgs, dtype=np.float64)
    recalls_arr = np.asarray(eval_recalls, dtype=np.float64)
    jsds_arr = np.asarray(eval_jsds, dtype=np.float64)
    shares_arr = (
        np.vstack(eval_band_shares)
        if eval_band_shares
        else np.zeros((0, 3), dtype=np.float64)
    )

    catalog_gini = float(overall_res[f"Gini@{top_k}"])
    catalog_cov = float(overall_res[f"Coverage@{top_k}"])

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
        tier_cov, tier_gini = _exposure_stats(tier_recs, n_items)

        if tier_name == "all_users":
            ndcg_val = float(overall_res[f"NDCG@{top_k}"])
            recall_val = float(overall_res[f"Recall@{top_k}"])
            jsd_val = float(overall_res["Mean_JSD"])
            pce_val = float(overall_res["PCE"])
            gini_val = catalog_gini
            cov_val = catalog_cov
        else:
            ndcg_val = float(np.mean(ndcgs_arr[idx])) if len(idx) else float("nan")
            recall_val = float(np.mean(recalls_arr[idx])) if len(idx) else float("nan")
            jsd_val = float(np.mean(jsds_arr[idx])) if len(idx) else float("nan")
            gini_val = tier_gini
            cov_val = tier_cov

        rows.append(
            {
                "method": mode,
                "user_tier": tier_name,
                "n_eval": int(len(idx)),
                f"NDCG@{top_k}": ndcg_val,
                f"Recall@{top_k}": recall_val,
                "Mean_JSD": jsd_val,
                "PCE": pce_val,
                f"Gini@{top_k}": gini_val,
                f"Coverage@{top_k}": cov_val,
                f"rec_niche_share@{top_k}": float(np.mean(shares_arr[idx, 0])) if len(idx) else float("nan"),
                f"rec_balanced_mid_share@{top_k}": float(np.mean(shares_arr[idx, 1])) if len(idx) else float("nan"),
                f"rec_popular_share@{top_k}": float(np.mean(shares_arr[idx, 2])) if len(idx) else float("nan"),
                f"Gini@{top_k}_catalog": catalog_gini,
                f"Coverage@{top_k}_catalog": catalog_cov,
                "param_name": param_name,
                "param_val": param_val,
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate using pareto_sweep_3.py's evaluate_method, w_cal=2.0 defaults, and user tiers."
    )
    parser.add_argument("--model_path", type=str, default="saved/sasrec_ml-1m-44.pth")
    parser.add_argument(
        "--gate_path",
        type=str,
        default="dataset/ml-1m/results/steering_gate.pt",
    )
    parser.add_argument("--dataset", type=str, default="ml-1m")
    parser.add_argument("--data_path", type=str, default="dataset/ml-1m")
    parser.add_argument("--split", type=str, default="test", choices=["valid", "test"])
    parser.add_argument("--alpha_pop", type=float, default=2.0)
    parser.add_argument("--alpha_unpop", type=float, default=2.0)
    parser.add_argument("--w_cal", type=float, default=2.0)
    parser.add_argument("--w_fair", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--tau", type=float, default=0.3)
    parser.add_argument("--max_alpha", type=float, default=3.0)
    parser.add_argument("--d_min", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    config["dataset"] = args.dataset
    config["data_path"] = args.data_path
    if not torch.cuda.is_available():
        config["device"] = torch.device("cpu")

    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    eval_data = test_data if args.split == "test" else valid_data

    device = torch.device(config["device"])
    model = get_model(config["model"])(config, train_data._dataset).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    results_dir = Path(f"./dataset/{args.dataset}/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    pop_base, unpop_base = build_base_steering_vectors(
        args.dataset, model.sae_module_u, d_min=args.d_min, device=device
    )
    item_bins, item_pct, user_p, user_stats = load_popularity_tensors(
        dataset, results_dir, device=device
    )
    tier_masks = load_tier_masks(dataset, results_dir)

    gate = load_pretrained_gate(
        gate_path=Path(args.gate_path),
        in_dim=12,
        hidden_dim=64,
        max_alpha=args.max_alpha,
        device=device,
    )

    rows: list[dict] = []
    for mode, p_name, p_val, g_alphas, g_mod in [
        ("unsteered", "alpha", 0.0, (0.0, 0.0), None),
        ("global", "alpha", args.alpha_pop, (args.alpha_pop, args.alpha_unpop), None),
        ("gate", "w_cal", args.w_cal, (0.0, 0.0), gate),
    ]:
        rows.extend(
            evaluate_mode_by_tier(
                mode=mode,
                param_name=p_name,
                param_val=p_val,
                model=model,
                eval_data=eval_data,
                item_bins=item_bins,
                item_pct=item_pct,
                user_p=user_p,
                user_stats=user_stats,
                pop_base=pop_base,
                unpop_base=unpop_base,
                gate=g_mod,
                tau=args.tau,
                global_alphas=g_alphas,
                tier_masks=tier_masks,
                top_k=args.top_k,
                device=device,
            )
        )

    df = pd.DataFrame(rows)
    out_csv = results_dir / f"eval_gate_pareto_aligned_tiers_{args.split}.csv"
    df.to_csv(out_csv, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)
    print("\n=== Evaluation Results by User Tier (pareto_sweep_3 evaluate_method) ===")
    print(df.to_string(index=False))
    print(f"\nSaved CSV -> {out_csv}")


if __name__ == "__main__":
    main()