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
│   │   ├── rl_agents.py      # DQN agent (own Q-network + replay buffer per agent)
│   │   └── heuristic.py      # W1 rule-based baselines
│   ├── environment/
│   │   └── market_env.py     # Turn-based market (buyer -> broker -> seller)
│   ├── models/
│   │   ├── price_model.py      # W2 MLP (Luisa), adds mlp_estimate to the pool
│   │   ├── autoencoder.py      # W4 AE (Luisa), adds latent to the pool
│   │   └── gan.py              # W5 WGAN-GP (Miguel), adds synthetic rows (split='synth')
│   ├── data/
│   │   ├── ames_preprocessing.py   # W1 AmesPreprocessor (unchanged copy)
│   │   └── build_property_pool.py  # Ames CSV + splits.json -> data/property_pool.npz
│   ├── utils/config.py       # All hyperparameters (MarketConfig)
│   ├── train.py              # Multi-agent training loop
│   ├── evaluate.py           # Greedy held-out evaluation + policy diagnostics
│   └── plots.py              # Report figures (learning curves, eval, policies)
├── data/                     # raw/AmesHousing.csv, splits.json, property_pool.npz
├── notebooks/                # Analysis and visualisation
├── results/                  # Checkpoints, logs, figures
└── report/                   # LaTeX report
```

## Setup

Tested with Python 3.11. The networks are tiny, so CPU PyTorch is enough.

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Linux/macOS: source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install gymnasium numpy pandas matplotlib seaborn scikit-learn
```

## Reproduce

Run from the `final_project/` folder. Two runs: `base` (buyer + seller) and
`broker` (buyer + broker + seller, the full system).

```bash
# Buyer + seller, three independent seeds (2000 episodes each)
python -m src.train --episodes 2000 --seed 42
python -m src.train --episodes 2000 --seed 43
python -m src.train --episodes 2000 --seed 44

# Full system with the broker
python -m src.train --episodes 2000 --seed 42 --broker
python -m src.train --episodes 2000 --seed 43 --broker
python -m src.train --episodes 2000 --seed 44 --broker

# Greedy evaluation on held-out scenarios (+ learned-policy diagnostics)
python -m src.evaluate --seeds 42 43 44 --diagnose --broker

# Report figures -> results/figures/
python -m src.plots
```

### Real Ames properties

Put `AmesHousing.csv` in `data/raw/` and `splits.json` in `data/`, then build the pool
and add `--pool` to every command. Agents train on the `val` rows and are evaluated on
the held-out `test` rows. Run names get the suffix `_ames` (checkpoints, logs,
`eval_summary_ames.json`).

```bash
python -m src.data.build_property_pool --csv data/raw/AmesHousing.csv --splits data/splits.json --out data/property_pool.npz
python -m src.train --episodes 2000 --seed 42 --pool data/property_pool.npz
python -m src.train --episodes 2000 --seed 42 --pool data/property_pool.npz --broker
python -m src.evaluate --seeds 42 43 44 --diagnose --broker --pool data/property_pool.npz
python -m src.plots --suffix _ames
```

### W2 / W4 / W5 and ablations

```bash
python -m src.models.price_model --pool data/property_pool.npz   # W2: buyer's value estimate
python -m src.models.autoencoder --pool data/property_pool.npz   # W4: latent codes
python -m src.models.gan --pool data/property_pool.npz           # W5: 2000 synthetic properties

python -m src.train --seed 42 --pool data/property_pool.npz --broker            # full baseline
python -m src.train --seed 42 --pool data/property_pool.npz --broker --ae       # + W4 latent in the state
python -m src.train --seed 42 --pool data/property_pool.npz --broker --synth    # + W5 synthetic training data
python -m src.train --seed 42 --pool data/property_pool.npz --broker --no-mlp   # ablation: no W2
```

### Property pool validation

After building and enriching the property pool, verify its
integrity before training the reinforcement learning agents.

```bash
python -m src.data.validate_property_pool
```

The validation checks array dimensions, numerical consistency,
positive prices, compliance scores and the disjointness of
the original dataset partitions.

The resulting report is saved to:

`results/property_pool_validation.json`

The current pool contains 440 real validation properties,
440 real test properties and 2,000 synthetic properties.
Synthetic properties are used exclusively for optional RL
training augmentation.


Run suffixes: `_ames`, `_ames_nomlp`, `_ames_ae`, `_ames_synth`. `evaluate` takes the same flags
(`--ae`, `--synth`, `--no-mlp`) and always evaluates on the real held-out `test` rows.

Outputs: `results/checkpoints/<role>_dqn_<run>_seed<N>.pt`,
`results/train_log_<run>_seed<N>.json`, `results/eval_summary.json`.
Training seeds are `seed + episode`; evaluation seeds start at 1,000,000
(no overlap).

### Environment testing

The project includes automated functional tests for the market
environment using Python's built-in unittest framework.

Run all tests from the final_project directory:

```bash
python -m unittest discover -s tests -v
```

The tests cover observation dimensions, reproducibility, bidding,
seller concessions, broker commissions, blocked offers, transaction
rewards, withdrawal penalties, episode expiration, medical
compliance, economic surplus conservation, latent representations
and combined workshop compatibility.

Pool-dependent tests require the enriched property_pool.npz file.

### Validation Results

The current implementation successfully passes all 14 automated environment tests, with no failures or skipped tests.

The enriched property pool also passes all integrity checks:

- 2,880 total properties.
- 440 real validation properties.
- 440 real held-out test properties.
- 2,000 synthetic properties.
- 260 preprocessed input features.
- 64-dimensional latent representations.
- Consistent compliance scores and positive property valuations.
- Disjoint original dataset partitions.

The combined MLP, autoencoder and synthetic-data configuration has been functionally validated with all three agents enabled. Full multi-seed training of this combined configuration remains pending.

These checks establish functional correctness for the tested environment behaviors and data structures. They do not establish policy convergence or real-world medical regulatory validity.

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
what waiting out the deadline would have cost. The broker's trade-off: a higher
commission raises its income per deal but lowers the seller's net, so the seller
rejects more bids; withholding low bids delays the deal but can push the buyer to
bid higher (the broker–seller collusion channel studied in the analysis).

**Compliance (W6):** c = (feature[3] + 1) / 2. If c < 0.7 the buyer pays
`rate · (0.7 − c) · true_value` as remediation; rate = 0.3 with synthetic properties
and `pool_remediation_rate` = 1.0 with the Ames pool (real properties have a small
compliance gap, so 0.3 made it irrelevant).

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
- [x] Property pool and environment validation
- [ ] Combined MLP, autoencoder and GAN experiments
- [ ] Extended adaptive baseline evaluation
- [ ] Representation and generative quality analysis
- [ ] Medical constraint validation and interpretability
- [ ] Emergent behavior and multi-agent game-theoretic analysis
- [ ] Robustness, scalability and generalization experiments
- [ ] Final report and reproducibility package
- [ ] Video demonstration



## Preliminary Experimental Results

The current experiments evaluate greedy policies over 500 held-out episodes per training seed, using seeds 42, 43 and 44.

| Configuration | Agents | Deal rate | Buyer reward | Seller reward | Broker reward | Mean rounds |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic baseline | 2 | 65.4% | -0.126 | -0.119 | — | 7.6 |
| MLP + AE + DQN | 2 | 85.0% | -0.039 | -0.078 | — | 5.2 |
| MLP + GAN + DQN | 2 | 93.2% | -0.010 | -0.043 | — | 4.1 |
| Heuristic baseline | 3 | 52.0% | -0.193 | -0.191 | -0.032 | 10.1 |
| MLP + AE + DQN | 3 | 72.5% | -0.106 | -0.159 | -0.012 | 7.7 |
| MLP + GAN + DQN | 3 | 88.8% | -0.031 | -0.084 | +0.007 | 4.8 |

The evaluated DQN policies achieve higher agreement rates and shorter negotiations than the current fixed-rule heuristic baselines.

Synthetic-data augmentation produces favorable results on held-out real properties. However, these preliminary comparisons do not establish the isolated causal contribution of each workshop component.

The autoencoder configuration exhibits greater variability across training seeds in the three-agent setting. This behavior motivates further analysis of representation complexity, policy stability and inter-agent adaptation.

All rewards are cumulative undiscounted episode rewards, expressed in normalized units. Negative rewards may reflect negotiation costs, unsuccessful transactions or unfavorable transaction surplus.