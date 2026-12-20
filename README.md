# User-Adaptive PopSteer

This repository extends the original [PopSteer 2.0 project](https://github.com/parepic/PopSteer2.0), which provides the code for **From Insight to Intervention: Interpretable Neuron Steering for Controlling Popularity Bias in Recommender Systems**. It preserves the original PopSteer workflows and adds a user-adaptive steering gate and its evaluation protocol.

The original PopSteer implementation is credited to the upstream project and paper authors. The user-adaptive method and experiments are this repository's extension.

The repository has two reproducibility workflows:

1. **Original PopSteer experiments:** train the baseline recommender, train PopSteer, analyze and steer neurons, and run the paper's baseline comparisons.
2. **User-adaptive extension:** construct training-only popularity profiles, learn a per-user steering gate, and evaluate global versus adaptive steering.

## Repository layout

| Path | Purpose |
|---|---|
| `run.py` | Main entry point for original-model training, evaluation, analysis, tuning, and ablation |
| `example_config.yaml` | Example SASRec/PopSteer configuration |
| `example_config_lightgcn.yaml` | Example LightGCN/PopSteer configuration |
| `saved/` | Model checkpoints |
| `dataset/<dataset>/` | RecBole atomic data files and generated results |
| `extension/user_popularity.py` | Creates training-only item popularity and user profile tables |
| `extension/steering_gate.py` | Implements and trains the user-adaptive steering gate |
| `extension/exp_setup.py` | Runs validation-based global/gate tuning and final test evaluation |
| `extension/pareto_sweep.py` | Sweeps global steering strengths and gate calibration weights |
| `extension/segment_users.py` | Defines niche and popular user tiers |
| `extension/eval_gate_pareto_aligned_tiers.py` | Evaluates methods overall and by user tier |
| `extension/plot_aligned_results.py` | Plots overall and tier-level results |

## 1. Installation

Create a Python environment and install the repository:

```bash
git clone https://github.com/Gusgus127/PopSteer2.0.git
cd PopSteer2.0
python -m pip install -r requirements.txt
python -m pip install -e .
```

The project uses PyTorch and RecBole. An NVIDIA GPU is recommended for training. The extension protocol can also run on CPU, although it may be slower.

### Included ML-1M checkpoints

The repository includes two ML-1M checkpoints:

- `saved/sasrec_ml-1m-reproduced.pth`: reproduced base SASRec model
- `saved/sasrec_sae_ml-1m-reproduced.pth`: PopSteer SAE model trained from the base model

The included `example_config.yaml` points `base_path` to the reproduced base checkpoint. Commands below use the included checkpoints; replace the paths if you want to use checkpoints you train yourself.

To run the user-adaptive protocol with the included checkpoint, first generate its required popularity profiles:

```bash
python extension/user_popularity.py
```

The steering vectors also require the neuron's popularity-alignment statistics. Generate them from the included PopSteer checkpoint:

```bash
python run.py --path=saved/sasrec_sae_ml-1m-reproduced.pth --analyze
```

This writes `dataset/ml-1m/user/cohens_d.csv` and `dataset/ml-1m/user/neuron_stats.csv`, which the extension uses to construct its steering vectors. Then run:

```bash
python extension/exp_setup.py \
  --model_path saved/sasrec_sae_ml-1m-reproduced.pth \
  --stage all \
  --out_dir dataset/ml-1m/results/protocol \
  --device cuda
```

Use `--device cpu` if CUDA is unavailable.

## 2. Dataset format

The original PopSteer pipeline uses RecBole atomic data files stored under `dataset/<dataset>/`. The included ML-1M data should remain in this layout:

```text
dataset/ml-1m/
  ml-1m.inter
  ml-1m.item  # optional, if item features are used
  ml-1m.user  # optional, if user features are used
```

The `.inter` file is tab-separated and uses RecBole field headers, for example:

```text
user_id:token	item_id:token	rating:float	timestamp:float
```

Additional RecBole datasets can be used with the original pipeline if the appropriate configuration is provided. The user-adaptive extension is currently configured for ML-1M.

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

Checkpoints are written under `saved/`. Record the base checkpoint path; the SAE training step must load the matching backbone checkpoint.

### 3.2 Train PopSteer

Set `base_path` in `example_config.yaml` to the base SASRec checkpoint. For example:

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

For LightGCN, set `base_path` in `example_config_lightgcn.yaml` to the matching LightGCN checkpoint and train with `--model=LightGCN_SAE`. Keep the SAE and backbone architectures consistent with the checkpoint being loaded.

### 3.3 Analyze neuron popularity alignment

Run analysis on the trained PopSteer checkpoint:

```bash
python run.py --path=saved/sasrec_sae_ml-1m-reproduced.pth --analyze
```

This generates popularity-alignment statistics used to identify neurons associated with popular and unpopular item preferences. Generated files are written under the dataset directory.

### 3.4 Evaluate with or without steering

The steering flags correspond to the paper hyperparameters:

- `--a_pop`: `alpha_pop`, steering strength for popularity-aligned neurons
- `--a_unpop`: `alpha_unpop`, steering strength for unpopular-item-aligned neurons
- `--D`: Cohen's-d threshold, denoted `beta` in the paper

Unsteered SASRec+SAE:

```bash
python run.py --path=saved/sasrec_sae_ml-1m-reproduced.pth --test
```

PopSteer steering:

```bash
python run.py \
  --path=saved/sasrec_sae_ml-1m-reproduced.pth \
  --a_pop=1.0 \
  --a_unpop=1.0 \
  --D=0 \
  --steer \
  --test
```

A positive `D` applies an effect-size threshold; `D=0` includes all identified neurons.

**Evaluation note:** In the current `run.py`, the `--test` branch evaluates `valid_data`, not `test_data`. These commands therefore report validation results unless that code is changed to evaluate `test_data`.

### 3.5 Tune PopSteer or baselines

Tune PopSteer:

```bash
python run.py --tune --path=saved/sasrec_sae_ml-1m-reproduced.pth
```

Tune a baseline reranker:

```bash
python run.py --tune --path=saved/sasrec_ml-1m-reproduced.pth --fair
```

Other available baseline flags include `--ipr`, `--duor`, `--pct`, `--min_reg`, and `--random`. Tuning output is written under `dataset/<dataset>/results/`. The current tuning workflow evaluates settings on `test_data`, so treat the sweep as a reproduction of the released grid, not as an independent final test after tuning.

### 3.6 Ablate neurons

```bash
python run.py --ablate --path=saved/sasrec_sae_ml-1m-reproduced.pth
```

This writes `dataset/<dataset>/results/ablation_results.csv`.

## 4. Reproducing the user-adaptive extension

The fixed extension protocol uses training-only popularity information, selects configurations using validation data, and evaluates the selected configurations on the test split.

### 4.1 Generate item popularity and user profiles

Run from the repository root:

```bash
python extension/user_popularity.py
```

The script:

- reserves each user's last interaction for test and second-to-last interaction for validation;
- computes item popularity and user profiles from training interactions only;
- assigns items to niche, middle, and popular bands; and
- writes `user_popularity_profiles.csv`, `item_popularity.csv`, and `train_history_popularity.csv` under `dataset/ml-1m/results/`.

Do not modify these files using validation or test labels. They must correspond to the same ML-1M data and user/item mapping as the checkpoint.

### 4.2 Tune and evaluate with the fixed protocol

Use a trained `SASRec_SAE` checkpoint:

```bash
python extension/exp_setup.py \
  --model_path saved/sasrec_sae_ml-1m-reproduced.pth \
  --stage all \
  --out_dir dataset/ml-1m/results/protocol \
  --device cuda
```

Use `--device cpu` if CUDA is unavailable.

The `all` stage runs three parts:

1. **Global tuning:** sweeps `d_min`, `alpha_pop`, and `alpha_unpop`, then selects the configuration with the lowest validation `Mean_JSD` among those retaining at least 90% of unsteered validation NDCG@10.
2. **Gate tuning:** splits validation users deterministically into gate-training and configuration-selection groups. It trains candidate gates on the first group and selects settings on the second using the same NDCG constraint.
3. **Final evaluation:** evaluates SASRec, unsteered SASRec+SAE, selected Global PopSteer, and three independently seeded gate models on the test split.

Gate hyperparameters are selected with seed 0; the selected gate is retrained with seeds 0, 1, and 2 for final evaluation.

Stages can be run separately, in order, using the same output directory:

```bash
python extension/exp_setup.py --model_path saved/sasrec_sae_ml-1m-reproduced.pth --stage global --out_dir dataset/ml-1m/results/protocol
python extension/exp_setup.py --model_path saved/sasrec_sae_ml-1m-reproduced.pth --stage gate   --out_dir dataset/ml-1m/results/protocol
python extension/exp_setup.py --model_path saved/sasrec_sae_ml-1m-reproduced.pth --stage final  --out_dir dataset/ml-1m/results/protocol
```

The `gate` stage requires the selected global configuration from `global`; `final` requires both configurations.

Key outputs under `dataset/ml-1m/results/protocol/` include:

| File | Contents |
|---|---|
| `split_gate_train_users.npy` | Deterministic gate-training user split |
| `split_select_users.npy` | Deterministic configuration-selection user split |
| `tuning_global.csv` | Global steering validation grid |
| `tuning_gate.csv` | Gate hyperparameter validation grid |
| `selected_configs.json` | Selected global and gate configurations |
| `gate_seed_0.pt`, `gate_seed_1.pt`, `gate_seed_2.pt` | Gate checkpoints used for final evaluation |
| `final_test_raw.csv` | Test metrics for each method and gate seed |
| `final_test_summary.csv` | Means and standard deviations; gate statistics are across its three seeds |

### 4.3 Standalone gate training

For a simpler gate experiment trained on the full validation split:

```bash
python extension/steering_gate.py \
  --model_path saved/sasrec_sae_ml-1m-reproduced.pth \
  --epochs 150 \
  --lam_cal 2.0 \
  --lam_fair 0.05
```

This saves `dataset/ml-1m/results/steering_gate.pt` and `gate_comparison_results.csv`. This is a separate workflow from the fixed protocol above; it does not use a separate validation-user selection group.

### 4.4 Pareto sweep

Sweep global steering strengths and gate calibration weights:

```bash
python extension/pareto_sweep.py \
  --model_path saved/sasrec_sae_ml-1m-reproduced.pth \
  --epochs 150
```

The sweep writes `pareto_sweep_results.csv` and NDCG-versus-JSD/Gini plots under `dataset/ml-1m/results/`. It evaluates multiple settings on `test_data`, so use it as an exploratory sweep rather than an independent final test estimate.

### 4.5 User-tier evaluation

Create nested niche/popular user tiers:

```bash
python extension/segment_users.py --dataset ml-1m
```

Evaluate a trained gate on all users and the user tiers:

```bash
python extension/eval_gate_pareto_aligned_tiers.py \
  --model_path saved/sasrec_sae_ml-1m-reproduced.pth \
  --gate_path dataset/ml-1m/results/steering_gate.pt \
  --dataset ml-1m \
  --split test \
  --alpha_pop 2.0 \
  --alpha_unpop 2.0
```

The evaluator loads the specified gate; it does not train one. Plot the resulting CSV with:

```bash
python extension/plot_aligned_results.py \
  --csv_path dataset/ml-1m/results/eval_gate_pareto_aligned_tiers_test.csv \
  --out_path dataset/ml-1m/results/aligned_eval_plot.png
```

## 5. Metrics

The extension reports:

- `NDCG@10` and `Recall@10`: recommendation accuracy
- `Mean_JSD` and `PCE`: popularity calibration
- `Gini@10`: inequality in item exposure; lower is more even
- `Coverage@10`: fraction of non-padding catalog items recommended at least once; higher is broader coverage

During gate training, calibration uses a soft distribution over item scores; reported `Mean_JSD` is calculated from the actual top-10 recommendations. The 90% NDCG-retention threshold is used for configuration selection, not as a guarantee that every metric improves. The original RecBole evaluator's `ItemCoverageN@10` is distinct from the extension's `Coverage@10`.

## 6. Included generated outputs

The repository includes generated ML-1M outputs for inspection, including:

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
  protocol/gate_seed_0.pt
  protocol/gate_seed_1.pt
  protocol/gate_seed_2.pt
```

These files are provided for inspection; they do not replace rerunning the training and evaluation pipelines.