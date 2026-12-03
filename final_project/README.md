# Medical Real Estate Market Simulator

**Group 1 — Multi-Agent Learning Systems | Machine Learning 2026-III**  
Universidad Distrital Francisco José de Caldas

A turn-based negotiation simulator with independent Deep Q-Network (DQN) buyer, seller and optional broker policies. It integrates the six workshops into a controlled experimental system for studying individual incentives, negotiation outcomes and interactions between learned and heuristic strategies.

The medical adaptation uses Ames residential properties and simulated infrastructure and compliance proxies. It is a research prototype, not a clinical property valuation tool or a regulatory certification system.

## Setup

The project environment uses Python 3.11.0. CPU execution is sufficient. From the repository's `final_project/` directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

On Linux/macOS, activate with `source .venv/bin/activate`. The requirements record the direct dependency versions reported by the development environment; installation in a fresh environment and platform-specific PyTorch availability should be verified. Load checkpoints only from the trusted project repository.

## Reproduce the main results

The repository contains 103 checkpoints, 36 main training logs, six evaluation summaries, analysis tables and 40 result figures. No new DQN training is required to regenerate the main analysis.

```bash
python reproduce.py
```

This regenerates the consolidated analysis from saved logs and evaluation summaries, without requiring the dataset. Outputs are isolated under `results/reproduction/`. Select a new directory with `--out` for subsequent runs.

### Restore the property pool and evaluate saved models

Obtain the original `AmesHousing.csv` used in Workshop 1 (2,930 rows, in the original row order), and place it at `data/raw/AmesHousing.csv`. Retain the versioned `data/splits.json`. The raw CSV and enriched NPZ pool are intentionally excluded from Git. If the pool does not exist, use:

```bash
python reproduce.py --restore-pool --evaluate --full --out results/reproduction_full
```

If the enriched pool already exists, omit `--restore-pool`:

```bash
python reproduce.py --evaluate --full --out results/reproduction_full
```

The restoration mode reconstructs real validation/test rows, applies the saved MLP and AE, and generates 2,000 synthetic rows using the saved Ames WGAN-GP, generation seed 43 and a Ridge mapping fitted on real training rows. It refuses to overwrite an existing pool. It does not train the neural networks. Restoration assumes the original CSV, preprocessing, default GAN seed and original dependency versions; numerical equivalence should be checked against the published results.

`--evaluate` runs six evaluations (both agent counts, three seeds, 500 episodes per seed). `--full` additionally regenerates representation, medical and interaction analyses and runs the environment tests. The script preserves the original results and checks SHA-256 hashes of protected inputs, recording them in a manifest. Computational timing is platform-dependent. The separate medical-generator studies are not automatically rerun by this script.

## Workshop integration

| Workshop | Implementation |
|---|---|
| W1 | Train-fitted Ames preprocessing and fixed/adaptive heuristic baselines |
| W2 | MLP valuation: 260 → 64 → 32 → 1, standardized log-price target |
| W3 | Independent DQN policies, replay buffers, target networks and epsilon-greedy exploration |
| W4 | Symmetric autoencoder: 260 → 192 → 128 → 64 → 128 → 192 → 260 |
| W5 | Ames feature-space WGAN-GP augmentation; separate medical-property WGAN-GP study |
| W6 | Simulated medical property features, remediation costs and interpretability |

The learned components reproduce workshop methods within the final-project preprocessing and simulation pipeline; they are not necessarily identical to the original workshop checkpoints.

## Repository structure

```text
final_project/
├── requirements.txt
├── reproduce.py
├── data/                       # Fixed splits; local CSV and generated pool
├── src/
│   ├── agents/                 # DQN, heuristics, separate medical GAN
│   ├── environment/market_env.py
│   ├── data/                   # Preprocessing, pool construction and validation
│   ├── models/                 # MLP, AE, Ames GAN and shared helpers
│   ├── utils/config.py
│   ├── train.py
│   ├── evaluate.py
│   ├── experimental_analysis.py
│   ├── representation_analysis.py
│   ├── medical_analysis.py
│   ├── interaction_analysis.py
│   ├── multi_agent_analysis.py
│   ├── plots.py
│   └── plots_miguel.py
├── tests/
├── results/                    # Checkpoints, logs, summaries, tables and figures
└── report/                     # Report assets
```

## Experimental design

Ames partitions are fixed: 2,050 training rows before removal of two atypical outliers, 440 validation rows and 440 test rows. Preprocessing and model fitting use the training split; MLP and AE selection uses validation. RL training samples validation properties, optionally augmented with 2,000 generated rows. Evaluation samples only real test properties for Ames runs. Episodes sample properties with replacement.

The main matrix comprises six architectures, two agent configurations and three training seeds (42, 43, 44), with 2,000 training episodes per run: 36 runs and 72,000 training negotiations. The seed controls network initialization and exploration; training scenario seeds are `seed + episode`, so scenario ranges overlap across runs. Evaluation uses common scenario seeds starting at 1,000,000. Reported standard deviations describe three training seeds, not independent property samples or statistical significance.

| Suffix | Architecture | Extra flags (Ames runs also require `--pool data/property_pool.npz`) |
|---|---|---|
| empty | Uniform synthetic MVP | none; omit pool |
| `_ames` | MLP | none |
| `_ames_nomlp` | Noisy oracle | `--no-mlp` |
| `_ames_ae` | MLP + AE | `--ae` |
| `_ames_synth` | MLP + GAN | `--synth` |
| `_ames_ae_synth` | MLP + AE + GAN | `--ae --synth` |

### Optional full retraining

These commands overwrite artifacts. Use a separate working copy for retraining; the saved-model workflow above is preferred for evaluation.

```bash
python -m src.data.build_property_pool --csv data/raw/AmesHousing.csv --splits data/splits.json --out data/property_pool.npz
python -m src.models.price_model --pool data/property_pool.npz
python -m src.models.autoencoder --pool data/property_pool.npz
python -m src.models.gan --pool data/property_pool.npz --n-synth 2000
python -m src.data.validate_property_pool
```

For each architecture in the table, run `python -m src.train --episodes 2000 --seed 42` with its corresponding flags, both with and without `--broker`, and repeat for seeds 43 and 44. Evaluate with `python -m src.evaluate --seeds 42 43 44 --episodes 500 --diagnose --broker` plus the same architecture flags. Evaluation with `--broker` evaluates both agent counts.

## Environment contract

One negotiation lasts up to 20 rounds. A buyer proposes an offer, an optional broker forwards or withholds it, and the seller decides. The custom turn API is `step_buyer`, `step_broker` (optional), `step_seller`; it is not a complete PettingZoo or standard Gymnasium step implementation.

| Observation index | Content |
|---|---|
| 0–7 | Normalized property size, age, location, compliance, equipment, zoning, trend and demand |
| 8 | Bid visible to the agent |
| 9 | Listing price |
| 10 | Fraction of remaining rounds |
| 11 | Private buyer estimate, seller reservation or broker estimate |
| 12–13 | Agent-specific relative price ratios, scaled by 10 |
| 14–77 | Optional 64-dimensional standardized AE code |

Buyer ratios are bid/estimate−1 and estimate/listing−1 (no-bid ratio is zero). Seller ratios are net bid/reservation−1 and listing/reservation−1. Broker ratios are offer/estimate−1 and listing/estimate−1. Prices are normalized by USD 2,000,000. The AE augments the original 14-dimensional observation to 78 dimensions rather than replacing it.

- Buyer: pass or bid 65%, 75% or 85% of listing price.
- Broker: withhold or forward at a seller-paid 2%, 4% or 6% commission.
- Seller: hold, accept a positive forwarded offer, concede halfway towards the offer, or withdraw.

For true value V, transaction price P, reservation S, commission fraction f and remediation C, deal rewards are `(V-P-C)/1e6`, `(P*(1-f)-S)/1e6` and `P*f/1e6`, respectively (f=0 without a broker). Non-deal rounds cost buyer and seller 0.02 and broker 0.002; expiry incurs 0.05 per agent; withdrawal charges the remaining waiting cost and expiry penalty. Joint reward is the sum of cumulative undiscounted rewards, including negotiation costs.

Compliance is `(feature[3]+1)/2`. Remediation is `rate * max(0, 0.7-compliance) * V`, with rate 0.3 in the uniform MVP and 1.0 in the Ames pool. Ames property values are residential sale prices scaled by three for simulation. Compliance is a soft economic constraint, not a legal authorization rule.

## Main held-out results

Means over three training seeds; 500 evaluation episodes per seed. Rewards are normalized, cumulative and undiscounted.

| Architecture | Agents | Deal rate | SD (pp) | Joint reward | Rounds |
|---|---:|---:|---:|---:|---:|
| Uniform | 2 | 91.07% | 2.23 | -0.062668 | 4.78 |
| Uniform | 3 | 84.13% | 5.46 | -0.137705 | 5.83 |
| MLP | 2 | 92.60% | 4.06 | -0.046853 | 3.84 |
| MLP | 3 | 90.73% | 1.75 | -0.101418 | 4.87 |
| Noisy oracle | 2 | 96.53% | 0.81 | -0.007009 | 3.07 |
| Noisy oracle | 3 | 93.67% | 1.40 | -0.053569 | 3.84 |
| MLP + AE | 2 | 85.00% | 3.30 | -0.116954 | 5.18 |
| MLP + AE | 3 | 72.47% | 14.45 | -0.276351 | 7.74 |
| MLP + GAN | 2 | 93.20% | 4.36 | -0.053228 | 4.09 |
| MLP + GAN | 3 | 88.80% | 3.70 | -0.107471 | 4.85 |
| MLP + AE + GAN | 2 | 78.13% | 4.10 | -0.172687 | 6.21 |
| MLP + AE + GAN | 3 | 78.47% | 2.39 | -0.216196 | 6.76 |

The standard Ames heuristic baseline achieved 65.4% and 52.0% deal rates for two and three agents. The learned MLP configuration offers a favorable balance among learned-valuation variants. AE augmentation reduced agreement rates in the observed contrasts. The GAN effect depended on representation and agent configuration. The noisy oracle is a privileged true-value-based estimate, not an information-free baseline or a deployable valuation method.

## Analysis modules

| Module | Purpose | Main outputs |
|---|---|---|
| `src.experimental_analysis` | Learning curves, seed statistics, ablations and policy diagnostics | `results/analysis/` |
| `src.representation_analysis` | MLP errors, AE reconstruction, PCA and GAN fidelity | `results/analysis/representation/` |
| `src.medical_analysis` | Compliance, costs, saliency and frozen-policy counterfactuals | `results/analysis/medical/` |
| `src.interaction_analysis` | Cross-seed play, role substitution and evaluation timing | `results/analysis/interaction/` |

Each can be executed with `python -m <module>` from `final_project/`; figures are written to `results/figures/`. Use `reproduce.py` to keep regenerated outputs separate.

### Representation and generative quality

On real test properties the MLP achieved MAE USD 15,693.59, MAPE 8.81% and R² 0.8444. The simulated noisy oracle achieved lower average error (100 Monte Carlo trials). The AE achieved test reconstruction MSE 0.421711 and flattened Pearson correlation 0.751338. Generated rows exhibited reduced latent diversity (ratio 0.591653), distribution shift and fractional binary values. These are plausible contributors to the combined architecture's weaker results, not demonstrated causal mechanisms.

### Medical integration and interpretability

At threshold 0.7, approximately 34–36% of completed deals in the MLP and combined configurations involved properties below the simulated threshold. Mean remediation costs on deals were approximately USD 18,105–19,355. Increasing the threshold from 0.5 to 0.9 increased the proportion of negative buyer transaction margins in every evaluated configuration. These counterfactuals hold policies fixed. Gradient-based saliency describes local model sensitivity, not causal importance or clinical validity.

### Multi-agent interaction

Cross-seed play showed small changes in deal rates relative to same-seed profiles. The MLP three-agent heuristic-buyer/RL-seller/heuristic-broker profile achieved a 99.33% agreement rate and joint reward 0.066349 in the separate 100-episode-per-profile interaction study. This demonstrates the value of hybrid strategies in the tested settings, not global optimality. Cross-play does not establish adaptation during training. Comparing two and three agents gives limited evidence about scalability.

## Separate medical-generator study

`src.agents.property_gan` implements a separate eight-feature medical scenario generator and `GANMarketEnv`, not an interchangeable replacement for the Ames GAN. Its saved outputs are `results/gan_property_metrics.json`, `results/miguel_evaluation_report.json`, `results/multi_agent_analysis.json`, `results/synthetic_medical_properties.npz` and `fig1_` through `fig5_` figures. Its nine DQN checkpoints and generator checkpoint are versioned separately from the main matrix.

Original entry points (run in a separate working copy; they may write outputs or train missing agents):

```bash
python -m src.agents.property_gan --epochs 250 --seed 42
python -m src.evaluate --seeds 42 43 44 --diagnose --broker --full
python -m src.multi_agent_analysis --seeds 42 43 44 --episodes 250
python -m src.plots_miguel
```

This study uses distinct synthetic scenarios and experimental settings. Its GAN reference can use the full residential dataset, so its fidelity results are not held-out validation. Empirical Nash and Pareto calculations apply only to the restricted tested strategy sets. The shifted Price of Anarchy is sensitive to the chosen payoff offset and should not be interpreted as a general welfare guarantee. Broker withholding is not proof of collusion; episode-window changes are not proof of equilibrium or persistent market bubbles.

## Validation and limitations

```bash
python -m src.data.validate_property_pool
python -m unittest discover -s tests -v
```

All 14 environment tests passed in the development environment after integration. The enriched pool contains 2,880 rows (440 validation, 440 test, 2,000 synthetic), 260 model inputs and 64 latent dimensions. The tests cover reward conservation, bidding, commissions, blocking, compliance, termination, observation bounds, reproducibility and exclusion of synthetic rows during evaluation.

The fixed heuristic comparison is not exhaustive; the learned/noisy-oracle comparison replaces rather than removes valuation information. The uniform and Ames domains differ in more than valuation. Synthetic rows do not guarantee valid physical or categorical properties. Training uses overlapping scenario seed ranges and only three policy seeds; results are descriptive. Joint rewards are not clinical utility. Independent DQN training and learning curves do not prove convergence to Nash equilibrium, and the simulator has no persistent market-wide state for demonstrating bubbles or crashes. Medical proxies, regulatory thresholds and cost rates require external validation before real deployment.

### Supplementary Perception Ablation and Temporal Strategy Analysis

The supplementary experiments isolate the contribution of private buyer valuation by masking the corresponding observation channels while preserving the original observation dimensionality, market dynamics and DQN architecture.

Twelve additional training runs were conducted across two perception configurations, two agent configurations and three random seeds, resulting in 24,000 additional training episodes.

```bash
python -m src.strategy_training
python -m src.strategy_evolution
```

Policy checkpoints were stored at episodes 0, 500, 1000, 1500 and 2000.

The masked perception configuration achieved mean deal rates of 93.33% and 94.07% in the two-agent and three-agent settings, respectively.

Temporal greedy evaluation revealed non-monotonic learning dynamics, including an initial deterioration in negotiation performance followed by substantial recovery. These results highlight the complexity of simultaneous multi-agent learning and the potential divergence between individual and collective objectives.

All supplementary artifacts are stored in `results/supplementary/`, independently of the original experimental matrix.



## Project status

- Main 36-run experimental matrix, saved checkpoints and policy diagnostics: complete.
- Consolidated, representation, medical and interaction analyses: executed.
- Environment tests: 14/14 passed in the development environment.
- Reproduction from a fresh installation and reconstructed pool: pending independent verification.
- Final report, demonstration video and `v1.0-final` release: pending final submission.



### Interactive Policy Demonstration

The interactive demonstration visualizes negotiations using trained DQN checkpoints and held-out property scenarios.

```bash
python -m src.demo --broker
python -m src.demo --broker --combined
```

The interface displays agent decisions, bids, commissions, transaction outcomes, simulated compliance and cumulative rewards.

The demonstration uses frozen greedy policies and does not modify checkpoints, training data or experimental results.