# PopSteer

This repository provides the implementation of **"From Insight to Intervention: Interpretable Neuron Steering for Controlling Popularity Bias in Recommender Systems"**, together with a user-adaptive extension to PopSteer.

The repository has two reproducible parts:

1. **Original PopSteer experiments:** train the baseline recommender, train PopSteer, analyze/steer neurons, and reproduce the paper baselines.
2. **User-Adaptive PopSteer extension:** construct training-only popularity profiles, learn a per-user steering gate, and evaluate global versus adaptive steering.

## Repository layout

| Path | Purpose |
|---|---|
| `run.py` | Main entry point for training, analysis, testing, tuning, and ablation |
| `example_config.yaml` | Example SASRec/PopSteer configuration |
| `example_config_lightgcn.yaml` | Example LightGCN/PopSteer configuration |
| `saved/` | Model checkpoints |
| `dataset/<dataset>/` | Atomic dataset files and generated result files |
| `extension/user_popularity.py` | Creates training-only item popularity and user profile tables |
| `extension/steering_gate.py` | Implements and trains the user-adaptive steering gate |
| `extension/exp_setup.py` | Reproducible global/gate tuning and final test protocol |
| `extension/pareto_sweep.py` | Sweeps global alpha and gate calibration weights |
| `extension/segment_users.py` | Defines niche/popular user tiers |
| `extension/eval_gate_pareto_aligned_tiers.py` | Evaluates methods overall and for user tiers |
| `extension/plot_aligned_results.py` | Plots tier and overall evaluation results |

## 1. Installation

Create a Python environment and install the repository:

```bash
git clone https://github.com/Gusgus127/PopSteer2.0.git
cd PopSteer2.0
python -m pip install -r requirements.txt
python -m pip install -e .
```

The project uses PyTorch and RecBole. An NVIDIA GPU is optional; training and evaluation can fall back to CPU.

### Reproduced checkpoints

Two ML-1M checkpoints are included with the repository:

- `saved/sasrec_ml-1m-reproduced.pth`: reproduced base SASRec model
- `saved/sasrec_sae_ml-1m-reproduced.pth`: PopSteer SAE model trained from the base model

The included `example_config.yaml` points `base_path` to the reproduced base checkpoint.

To reproduce the original test directly with the included PopSteer checkpoint:

```bash
python run.py \
  --path=saved/sasrec_sae_ml-1m-reproduced.pth \
  --test
```

To run the user-adaptive protocol with the included checkpoint:

```bash
python extension/exp_setup.py \
  --model_path saved/sasrec_sae_ml-1m-reproduced.pth \
  --stage all \
  --out_dir dataset/ml-1m/results/protocol \
  --device cuda
```

## 2. Dataset format

PopSteer uses RecBole atomic data files stored under `dataset/<dataset>/`. The included `ml-1m` data must remain in this layout:

```text
dataset/ml-1m/
  ml-1m.inter
  ml-1m.item  # optional, if item features are used
  ml-1m.user  # optional, if user features are used
```

The `.inter` file is tab-separated and has RecBole field headers, for example:

```text
user_id:token	item_id:token	rating:float	timestamp:float
```

Additional datasets can be used if they are converted to RecBole atomic format and placed under `dataset/<dataset>/`.

## 3. Reproducing the original PopSteer experiments

### 3.1 Train the base recommender

For SASRec:

```bash
python run.py \
  --model=SASRec \
  --dataset=ml-1m \
  --config_files=example_config.yaml \
  --train
```

For LightGCN:

```bash
python run.py \
  --model=LightGCN \
  --dataset=ml-1m \
  --config_files=example_config_lightgcn.yaml \
  --train
```

Checkpoints are written to `saved/`. The base checkpoint path is the value supplied to the subsequent PopSteer training run.

### 3.2 Train PopSteer

Set `base_path` in `example_config.yaml` to the base checkpoint produced above:

```yaml
"base_path": "./saved/sasrec_ml-1m-reproduced.pth"
```

Then run:

```bash
python run.py \
  --model=SASRec_SAE \
  --dataset=ml-1m \
  --config_files=example_config.yaml \
  --train
```

For a LightGCN checkpoint, use the corresponding SAE model and LightGCN configuration. Keep the SAE and backbone architecture consistent with the checkpoint being loaded.

### 3.3 Analyze neuron popularity alignment

Neuron analysis uses the trained PopSteer checkpoint:

```bash
python run.py --path=saved/<popsteer_checkpoint>.pth --analyze
```

This generates the popularity-alignment statistics used to identify neurons associated with popular and unpopular item preferences. Generated files are written under `dataset/ml-1m/`.

### 3.4 Test with or without steering

The steering flags correspond to the paper hyperparameters:

- `--a_pop`: `alpha_pop`, suppression strength for popularity-aligned neurons
- `--a_unpop`: `alpha_unpop`, amplification strength for unpopular-item-aligned neurons
- `--D`: Cohen's-d threshold `beta`

```bash
# Unsteered SASRec+SAE
python run.py \
  --path=saved/<popsteer_checkpoint>.pth \
  --test

# PopSteer steering
python run.py \
  --path=saved/<popsteer_checkpoint>.pth \
  --a_pop=1.0 \
  --a_unpop=1.0 \
  --D=0 \
  --steer \
  --test
```

Set `D` to a positive value to include only neurons with an absolute Cohen's-d effect at or above that threshold. `D=0` includes all identified neurons.

### 3.5 Tune PopSteer or baselines

Tune PopSteer:

```bash
python run.py --tune --path=saved/<popsteer_checkpoint>.pth
```

Tune a baseline reranking method:

```bash
python run.py --tune --path=saved/<base_checkpoint>.pth --fair
```

Available baseline flags are `--fair`, `--ipr`, `--duor`, `--pct`, `--min_reg`, and `--random`. Tuning output is written under `dataset/<dataset>/results/`.

### 3.6 Ablate neurons

```bash
python run.py --ablate --path=saved/<popsteer_checkpoint>.pth
```

This writes `dataset/<dataset>/results/ablation_results.csv`.

## 4. Reproducing the user-adaptive extension

The extension uses a fixed, training-only popularity protocol to avoid test and validation information leakage.

### 4.1 Generate item popularity and user profiles

From the repository root:

```bash
python extension/user_popularity.py
```

This script:

- computes item popularity from training interactions only;
- assigns each item to a niche, middle, or popular band;
- leaves out the validation and test interactions for item and user profile estimation;
- writes `user_popularity_profiles.csv`, `item_popularity.csv`, and `train_history_popularity.csv` under `dataset/ml-1m/results/`.

Do not modify these files using validation/test labels before running the protocol.

### 4.2 Train and evaluate with the preregistered protocol

Use a trained `SASRec_SAE` checkpoint as the model path:

```bash
python extension/exp_setup.py \
  --model_path saved/<popsteer_checkpoint>.pth \
  --stage all \
  --out_dir dataset/ml-1m/results/protocol \
  --device cuda
```

Use `--device cpu` if CUDA is unavailable.

The `all` stage runs three parts:

1. **Global tuning:** sweeps `d_min`, `alpha_pop`, and `alpha_unpop`, then selects the configuration that minimizes validation `Mean_JSD` while retaining at least 90% of the unsteered validation NDCG@10.
2. **Gate tuning:** splits validation users deterministically into gate-training and selection sets, trains the gate on gate-training users, and tunes it on selection users under the same NDCG constraint.
3. **Final evaluation:** evaluates the SASRec, unsteered SAE, selected global PopSteer, and three independently seeded gate models on the test split.

The stages can be resumed independently:

```bash
python extension/exp_setup.py --model_path saved/<popsteer_checkpoint>.pth --stage global
python extension/exp_setup.py --model_path saved/<popsteer_checkpoint>.pth --stage gate
python extension/exp_setup.py --model_path saved/<popsteer_checkpoint>.pth --stage final
```

Outputs in `dataset/ml-1m/results/protocol/` include:

| File | Contents |
|---|---|
| `split_gate_train_users.npy` | Deterministic gate-training user split |
| `split_select_users.npy` | Deterministic hyperparameter-selection user split |
| `tuning_global.csv` | Global steering grid |
| `tuning_gate.csv` | Gate hyperparameter grid |
| `selected_configs.json` | Selected global and gate configurations |
| `gate_seed_0.pt`, `gate_seed_1.pt`, `gate_seed_2.pt` | Final gate checkpoints |
| `final_test_raw.csv` | Test metrics for every seed |
| `final_test_summary.csv` | Mean and standard deviation across gate seeds |

### 4.3 Standalone gate training

For a simpler, validation-trained gate experiment:

```bash
python extension/steering_gate.py \
  --model_path saved/<popsteer_checkpoint>.pth \
  --epochs 150 \
  --lam_cal 2.0 \
  --lam_fair 0.05
```

This saves `dataset/ml-1m/results/steering_gate.pt` and compares unsteered PopSteer, global PopSteer, and the learned gate.

### 4.4 Pareto sweep

Compare global alpha values and gate calibration weights:

```bash
python extension/pareto_sweep.py \
  --model_path saved/<popsteer_checkpoint>.pth \
  --epochs 150
```

The sweep writes `pareto_sweep_results.csv` and NDCG-versus-JSD/Gini plots to `dataset/ml-1m/results/`.

### 4.5 User-tier evaluation

Create nested niche/popular user tiers:

```bash
python extension/segment_users.py --dataset ml-1m
```

Then evaluate a trained gate on all users and 5%, 10%, and 20% niche/popular tiers:

```bash
python extension/eval_gate_pareto_aligned_tiers.py \
  --model_path saved/<popsteer_checkpoint>.pth \
  --gate_path dataset/ml-1m/results/steering_gate.pt \
  --dataset ml-1m \
  --split test \
  --alpha_pop 2.0 \
  --alpha_unpop 2.0
```

Plot the CSV output:

```bash
python extension/plot_aligned_results.py \
  --csv_path dataset/ml-1m/results/eval_gate_pareto_aligned_tiers_test.csv \
  --out_path dataset/ml-1m/results/aligned_eval_plot.png
```

## 5. Metrics

The extension reports:

- `NDCG@10` and `Recall@10`: recommendation accuracy
- `Mean_JSD`: mean Jensen-Shannon divergence between a user's training preference and recommendation distribution
- `PCE`: popularity calibration error
- `Gini@10`: inequality in item exposure
- `Coverage@10`: fraction of catalog items exposed

For the final protocol, lower calibration/exposure values are better only where they do not violate the preregistered NDCG retention constraint.

## 6. Included generated outputs

The repository includes generated `ml-1m` outputs for inspection, including:

```text
dataset/ml-1m/results/
  pareto_sweep_results.csv
  pareto_ndcg_vs_jsd.png
  pareto_ndcg_vs_gini.png
  gate_comparison_results.csv
  steering_gate.pt
  protocol/selected_configs.json
  protocol/final_test_raw.csv
  protocol/final_test_summary.csv
  protocol/gate_seed_{0,1,2}.pt
```

These are outputs from the checked-in ML-1M experiment setup, not replacements for rerunning the training and evaluation pipelines.
