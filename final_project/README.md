# Final Project — Medical Real Estate Market Simulator
## Group 1 — Multi-Agent Learning System (Machine Learning 2026-III)

A turn-based multi-agent reinforcement learning simulator in which a buyer, a seller and an optional broker negotiate property transactions using independent Deep Q-Networks (DQN).

The system integrates classical machine learning baselines (W1), an MLP-based price predictor (W2), multi-agent reinforcement learning (W3), autoencoder-based property representations (W4), and WGAN-GP synthetic training scenarios (W5).

The medical real estate adaptation (W6) uses residential properties from Ames Housing as a simulation substrate, incorporating synthetic regulatory compliance scores, infrastructure proxies and remediation costs. These variables represent experimental assumptions rather than observed medical infrastructure or actual regulatory certification.

## Structure

```
final_project/
├── src/
│   ├── agents/
│   │   ├── rl_agents.py           # Independent DQN agents
│   │   ├── heuristic.py           # W1 rule-based baseline suite
│   │   └── property_gan.py        # W5 medical property generator and GANMarketEnv
│   ├── environment/
│   │   └── market_env.py          # Turn-based negotiation environment
│   ├── models/
│   │   ├── common.py              # Shared preprocessing helpers
│   │   ├── price_model.py         # W2 MLP valuation
│   │   ├── autoencoder.py         # W4 latent representations
│   │   └── gan.py                 # W5 Ames feature-space augmentation
│   ├── data/
│   │   ├── ames_preprocessing.py   # W1 preprocessing
│   │   ├── build_property_pool.py  # Build the Ames property pool
│   │   └── validate_property_pool.py # Data integrity checks
│   ├── utils/config.py             # MarketConfig
│   ├── train.py                   # Multi-agent training
│   ├── evaluate.py                # Held-out evaluation and diagnostics
│   ├── multi_agent_analysis.py    # Game theory, emergent behavior and robustness
│   ├── plots.py                   # Learning and evaluation figures
│   └── plots_miguel.py             # Multi-agent and generative diagnostics
├── tests/                        # Automated environment tests
├── data/                         # Raw dataset, fixed splits and generated pool
├── notebooks/                    # Analysis and visualization
├── results/                      # Checkpoints, logs, summaries and figures
└── report/                       # Final report
```

## Setup

Tested with Python 3.11. CPU PyTorch is sufficient for the existing models.

```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install gymnasium numpy pandas matplotlib seaborn scikit-learn
```

## Reproduce

Run all commands from `final_project/`. Existing checkpoints and evaluation results
should be preserved before rerunning commands that overwrite artifacts.
The `base` configuration uses a buyer and seller; `broker` adds the third agent.

### Synthetic MVP

```bash
python -m src.train --episodes 2000 --seed 42
python -m src.train --episodes 2000 --seed 43
python -m src.train --episodes 2000 --seed 44
python -m src.train --episodes 2000 --seed 42 --broker
python -m src.train --episodes 2000 --seed 43 --broker
python -m src.train --episodes 2000 --seed 44 --broker
python -m src.evaluate --seeds 42 43 44 --diagnose --broker
python -m src.plots
```

### Ames property pool: W1, W2, W4 and W5

Place the original `AmesHousing.csv` in `data/raw/` and use the repository's
fixed `data/splits.json`. Run the following commands in order only when building
or regenerating the pool. The builder replaces the existing pool, and the model
scripts overwrite their corresponding checkpoints.

```bash
python -m src.data.build_property_pool --csv data/raw/AmesHousing.csv --splits data/splits.json --out data/property_pool.npz
python -m src.models.price_model --pool data/property_pool.npz
python -m src.models.autoencoder --pool data/property_pool.npz
python -m src.models.gan --pool data/property_pool.npz --n-synth 2000
python -m src.data.validate_property_pool
```

Preprocessing and model fitting use the original training partition; MLP and AE
model selection uses the validation partition. RL agents train on validation
properties, optionally augmented with synthetic rows, and are evaluated on real
test properties only. The fixed partitions contain 2,050 training rows before
outlier removal, 440 validation rows and 440 test rows.

### Ames experiments and ablations

The commands below are examples for seed 42. Repeat the applicable training
commands for seeds 43 and 44 before evaluating all three seeds. Omit `--broker`
for the two-agent runs. Train both agent configurations before evaluation with
`--broker`, which evaluates both configurations.

```bash
python -m src.train --seed 42 --pool data/property_pool.npz
python -m src.train --seed 42 --pool data/property_pool.npz --broker
python -m src.train --seed 42 --pool data/property_pool.npz --broker --ae
python -m src.train --seed 42 --pool data/property_pool.npz --broker --synth
python -m src.train --seed 42 --pool data/property_pool.npz --broker --no-mlp
```

| Suffix | Configuration |
|---|---|
| `_ames` | MLP valuation and real properties |
| `_ames_nomlp` | No MLP: simulated noisy valuation |
| `_ames_ae` | MLP and AE representation |
| `_ames_synth` | MLP and GAN augmentation |
| `_ames_ae_synth` | MLP, AE and GAN augmentation (full training pending) |

The broker no-MLP run remains pending in the existing experiment inventory.
Evaluate available checkpoints with matching flags:

```bash
python -m src.evaluate --seeds 42 43 44 --diagnose --broker --pool data/property_pool.npz
python -m src.evaluate --seeds 42 43 44 --diagnose --broker --pool data/property_pool.npz --ae
python -m src.evaluate --seeds 42 43 44 --diagnose --broker --pool data/property_pool.npz --synth
python -m src.evaluate --seeds 42 43 44 --diagnose --pool data/property_pool.npz --no-mlp
python -m src.plots --suffix _ames
```

The existing outputs include `results/checkpoints/<role>_dqn_<run>_seed<N>.pt`,
`results/train_log_<run>_seed<N>.json` and `results/eval_summary<suffix>.json`.
Training scenario seeds are `seed + episode`; evaluation seeds start at 1,000,000.
Training runs use different initializations but overlapping scenario seed ranges.

### Extended evaluation and medical-property generator

The incoming contribution adds a W1 heuristic suite (`FixedBuyer`, `CMABuyer`,
`Markup120Seller`, `HeuristicBroker`), a medical property WGAN-GP and
`GANMarketEnv`, comparative evaluation, ablations, six-regime failure analysis,
and multi-agent analysis modules covering Nash/Pareto/Price of Anarchy,
emergent behavior and robustness.

The two generative modules have separate entry points:

- `src.models.gan`: generates Ames feature-space scenarios, with MLP estimates
  and AE codes stored in the enriched property pool.
- `src.agents.property_gan`: additional synthetic medical-property generation
  and `GANMarketEnv` workflow. Its compatibility with the enriched Ames workflow
  remains to be verified; the two generators are not assumed interchangeable.

The following commands are preserved from the incoming contribution. Their
compatibility with the merged evaluator must be checked before execution.

```bash
python -m src.evaluate --seeds 42 43 44 --diagnose --broker --full
python -m src.agents.property_gan --epochs 250 --seed 42
python -m src.multi_agent_analysis --seeds 42 43 44 --episodes 250
python -m src.plots_miguel
```

Incoming artifacts include `results/gan_property_metrics.json`,
`results/miguel_evaluation_report.json`, `results/multi_agent_analysis.json` and
`results/synthetic_medical_properties.npz`. Their results must be interpreted
according to their original experimental settings.

### Property pool validation and environment testing

```bash
python -m src.data.validate_property_pool
python -m unittest discover -s tests -v
```

The validator checks dimensions, finite values, positive prices, compliance
consistency and original dataset partition disjointness. It writes
`results/property_pool_validation.json`. Pool-dependent tests require the
enriched pool.

Before the merge, the pool passed all integrity checks (2,880 rows: 440 validation,
440 test and 2,000 synthetic; 260 input features and 64 latent dimensions).
All 14 environment tests passed with no failures or skips. They cover observation
bounds, reproducibility, bidding, concessions, commissions, blocked offers,
rewards, termination, compliance, surplus conservation and combined workshop
compatibility. The tests and validator must be rerun after resolving the merge.
These checks do not demonstrate policy convergence or real-world medical validity.

## Environment interface (shared contract for all modules)

One negotiation = up to `max_steps_per_episode` rounds. Each round:
`env.step_buyer(a_buyer)` → (`env.step_broker(a_broker)` if `config.use_broker`)
→ `env.step_seller(a_seller)`.

**Observation:** 14 dimensions by default, or 78 dimensions
when the 64-dimensional autoencoder representation is enabled.
Prices are normalized by 2,000,000 USD.

| Index | Content |
|---|---|
| 0–7 | Property features in [-1, 1]: size, age, location, compliance, equipment, zoning, trend, demand |
| 8 | Bid visible to the agent (buyer: its own last bid; broker: the offered bid; seller: the bid forwarded by the broker) |
| 9 | Listing price |
| 10 | Time remaining (fraction) |
| 11 | Private value: buyer's value estimate / seller's reservation price / broker's (less noisy) value estimate |
| 12–13 | Relative price ratios, x10 scaled. Buyer: last bid/estimate−1, estimate/listing−1. Broker: offered bid/estimate−1, listing/estimate−1. Seller: bid·(1−commission)/reservation−1 (≥ 0 ⇔ acceptable net of the fee), listing/reservation−1 |
| 14–77 | Optional standardized AE latent code (64 dimensions) |

Index 11 contains the MLP-based private value estimate for the buyer when W2 is enabled. The corresponding relative-price features are derived from this estimate.

The W4 autoencoder receives the 260-dimensional W1-preprocessed property vector. Its standardized 64-dimensional latent representation is appended to the original 14-dimensional observation of each agent, producing a total observation dimension of 78.

The autoencoder compresses the original property representation but augments, rather than replaces, the negotiation state.

**Buyer actions:** 0 = pass, 1 = bid 65% of listing, 2 = 75%, 3 = 85%.
**Broker actions:** 0 = withhold the bid (the seller sees no bid), 1/2/3 = forward it and charge a 2% / 4% / 6% commission, paid by the seller out of its proceeds.
**Seller actions:** 0 = hold, 1 = accept, 2 = concede (listing moves halfway to the bid), 3 = withdraw.

**Rewards** (units of 1M USD). On a deal: buyer = true value − price − compliance
remediation cost; seller = price·(1 − commission) − reservation; broker =
price·commission. Every round without a deal costs the buyer and seller 0.02 and
the broker 0.002; reaching the deadline costs everybody 0.05; withdrawing costs
the undiscounted cost of waiting out the deadline. The broker's trade-off: a higher
commission raises its income per deal but lowers the seller's net, so the seller
rejects more bids; withholding low bids delays the deal but can push the buyer to
bid higher (a potential strategic interaction to be investigated, not proof of collusion).

**Compliance (W6):** c = (feature[3] + 1) / 2. If c < 0.7 the buyer pays
`rate · (0.7 − c) · true_value` as remediation; rate = 0.3 with the original synthetic MVP
and `pool_remediation_rate` = 1.0 with the Ames pool (including its generated rows).
The compliance threshold is a simulated remediation rule, not a regulatory authorization requirement.

## Status

- [x] Turn-based multi-agent market environment
- [x] Independent DQN buyer, seller and broker policies
- [x] Experience replay and target networks
- [x] W1 preprocessing and heuristic baselines
- [x] Fixed dataset partitions and real Ames property pool
- [x] W2 MLP-based property valuation
- [x] W4 autoencoder-based latent representations
- [x] W5 WGAN-GP synthetic property generation
- [x] Multi-seed training with seeds 42, 43 and 44
- [x] Held-out greedy evaluation and policy diagnostics
- [x] Initial MLP, autoencoder and synthetic-data ablations
- [x] Initial W6 compliance and remediation model
- [x] Property pool and environment validation before merge (14/14 tests)
- [ ] Post-merge integration validation
- [x] Combined MLP, autoencoder and GAN experiments
      (two-agent and three-agent configurations, seeds 42, 43 and 44)
- [x] Extended heuristic suite and analysis modules contributed
- [ ] Verify merged heuristic and evaluation compatibility
- [ ] Extended adaptive baseline evaluation
- [ ] Representation and generative quality analysis
- [ ] Medical constraint validation and interpretability
- [x] Incoming ablation, failure, game-theoretic and robustness analysis artifacts
- [ ] Validate and consolidate emergent behavior and game-theoretic analysis
- [ ] Robustness, scalability and generalization experiments
- [ ] Final report and reproducibility package
- [ ] Video demonstration



## Preliminary Experimental Results

The following pre-merge Ames experiments evaluate greedy policies over 500 held-out episodes per training seed, using seeds 42, 43 and 44.

| Configuration | Agents | Deal rate | Buyer reward | Seller reward | Broker reward | Mean rounds |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic baseline | 2 | 65.4% | -0.126 | -0.119 | — | 7.6 |
| MLP + AE + DQN | 2 | 85.0% | -0.039 | -0.078 | — | 5.2 |
| MLP + GAN + DQN | 2 | 93.2% | -0.010 | -0.043 | — | 4.1 |
| Heuristic baseline | 3 | 52.0% | -0.193 | -0.191 | -0.032 | 10.1 |
| MLP + AE + DQN | 3 | 72.5% | -0.106 | -0.159 | -0.012 | 7.7 |
| MLP + GAN + DQN | 3 | 88.8% | -0.031 | -0.084 | +0.007 | 4.8 |
| MLP + AE + GAN + DQN | 2 | 78.1% | -0.070 | -0.103 | — | 6.2 |
| MLP + AE + GAN + DQN | 3 | 78.5% | -0.092 | -0.121 | -0.004 | 6.8 |
| Ames without MLP + DQN | 2 | 96.5% | +0.011 | -0.018 | — | 3.1 |
| Ames without MLP + DQN | 3 | 93.7% | -0.003 | -0.064 | +0.013 | 3.8 |

The evaluated DQN policies achieve higher agreement rates and shorter negotiations than the current fixed-rule heuristic baselines.

Synthetic-data augmentation produces favorable results on held-out real properties. However, these preliminary comparisons do not establish the isolated causal contribution of each workshop component.

The autoencoder configuration exhibits greater variability across training seeds in the three-agent setting. This behavior motivates further analysis of representation complexity, policy stability and inter-agent adaptation.

All rewards are cumulative undiscounted episode rewards, expressed in normalized units. Negative rewards may reflect negotiation costs, unsuccessful transactions or unfavorable transaction surplus.


### Combined Workshop Integration

The combined MLP, autoencoder and WGAN-GP configuration was trained for 2,000 episodes using three independent agent-training seeds (42, 43 and 44) in both two-agent and three-agent settings.

Held-out evaluation yielded mean deal completion rates of 78.1% without the broker and 78.5% with the broker.

Although the combined configuration outperformed the standard heuristic baselines, it did not outperform the MLP and GAN configuration without latent augmentation. This suggests that increasing representation dimensionality does not necessarily improve negotiation policies under the current training budget.

The combined three-agent configuration exhibited lower between-seed variability than the configurations using the autoencoder or GAN individually. Further analysis is required to determine the contributions of representation complexity, synthetic-to-real distribution differences and training duration.


### W2 Price Estimation Ablation

The price estimation ablation was completed for both two-agent and three-agent configurations using training seeds 42, 43 and 44.

The configuration without the learned MLP achieved mean held-out deal rates of 96.5% and 93.7%, respectively.

In this ablation, the learned price predictor is replaced by a noisy estimate derived from the true property value. Therefore, the experiment compares learned valuation against noisy oracle valuation rather than the complete removal of valuation information.

Further prediction-error analysis is required to establish whether differences in valuation accuracy explain the observed negotiation performance.

The main experimental matrix now includes all twelve planned configurations, with three training seeds and 2,000 training episodes per configuration and seed.


### Consolidated Experimental Analysis

The `src/experimental_analysis.py` module consolidates the twelve experimental configurations using evaluation summaries and episode-level training logs.

The analysis includes architecture comparisons, seed-level statistics, paired ablation differences, learning dynamics and agent policy diagnostics. All tables and figures are generated automatically from the original experimental results.

```bash
python -m src.experimental_analysis
```

Outputs are stored in `results/analysis/` and `results/figures/`.

All planned evaluation configurations and policy diagnostics have been completed. Ablation differences are reported descriptively across three training seeds.


### Representation and Generative Model Analysis

The `src/representation_analysis.py` module evaluates the trained MLP, autoencoder and Ames WGAN-GP without modifying existing checkpoints or property pool data.

```bash
python -m src.representation_analysis
```

The analysis includes price prediction errors, noisy oracle comparisons, autoencoder reconstruction metrics, latent-space PCA, synthetic distribution fidelity and categorical feature consistency.

On the held-out test set, the MLP achieved an MAE of $15,693.59, a MAPE of 8.81% and an R² of 0.8444. The noisy oracle exhibited lower valuation errors under the simulated conditions.

Synthetic properties exhibited distribution differences, reduced latent diversity and fractional binary features. These findings provide evidence of representation limitations that may contribute to the observed performance degradation in the combined architecture.

Outputs are stored in `results/analysis/representation/` and `results/figures/`.


### Medical Compliance and Interpretability (W6)

The `src/medical_analysis.py` module evaluates simulated compliance, remediation costs, transaction margins, regulatory threshold sensitivity and gradient-based model interpretability.

```bash
python -m src.medical_analysis
```

The analysis reproduces the held-out negotiation results and evaluates counterfactual compliance thresholds between 0.5 and 0.9.

Higher compliance thresholds increase remediation costs and the proportion of transactions with negative buyer margins.

Compliance is modeled as a soft economic constraint. The medical attributes are simulated proxies rather than validated clinical or regulatory measurements.

Outputs are stored in `results/analysis/medical/` and `results/figures/`.


### Extended Multi-Agent Interaction Analysis

The `src/interaction_analysis.py` module evaluates cross-seed policy generalization, role substitution and computational performance.

```bash
python -m src.interaction_analysis
```

Cross-play experiments showed limited performance degradation when agents trained with different random seeds interacted.

Role substitution experiments identified the learned seller as a major contributor to negotiation performance. In the MLP three-agent configuration, a heuristic buyer, RL seller and heuristic broker achieved a 99.33% deal completion rate and a positive mean joint reward of 0.0663.

These findings demonstrate that hybrid heuristic and learned policies can outperform fully learned configurations under the evaluated simulation conditions.

Outputs are stored in `results/analysis/interaction/` and `results/figures/`.