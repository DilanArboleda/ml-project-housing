# Final Project — Medical Real Estate Market Simulator
## Group 1 — Multi-Agent Learning System (Machine Learning 2026-III)

A multi-agent reinforcement learning environment where a buyer, a seller and a
broker negotiate the sale of a medical property (hospital, clinic, research
facility), learning bidding, acceptance and commission strategies through
repeated interaction. A price-prediction MLP (W2), a state autoencoder (W4) and
a WGAN-GP for synthetic properties (W5) are being integrated (see Status).

## Structure

```
final_project/
├── src/
│   ├── agents/
│   │   ├── rl_agents.py          # DQN agent (own Q-network + replay buffer per agent)
│   │   ├── heuristic.py          # W1 rule-based baselines (Fixed, CMA, 1.2x Markup, Broker)
│   │   └── property_gan.py       # W5 WGAN-GP synthetic medical property generator & GANMarketEnv
│   ├── environment/
│   │   └── market_env.py         # Turn-based market (buyer -> broker -> seller)
│   ├── data/
│   │   ├── ames_preprocessing.py   # W1 AmesPreprocessor (unchanged copy)
│   │   └── build_property_pool.py  # Ames CSV + splits.json -> data/property_pool.npz
│   ├── models/
│   │   └── price_model.py        # W2 MLP price predictor (HousingMLP)
│   ├── utils/config.py           # All hyperparameters (MarketConfig)
│   ├── train.py                  # Multi-agent training loop
│   ├── evaluate.py               # Held-out evaluation, policy diagnostics, ablations & failure analysis
│   ├── multi_agent_analysis.py   # Game theory (Nash/Pareto/PoA), emergent behavior & robustness sweeps
│   ├── plots.py                  # Report figures (learning curves, eval, policies)
│   └── plots_miguel.py           # Multi-agent & WGAN-GP diagnostic figures -> results/figures/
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

# Full comparative evaluation, controlled ablations & 6-regime failure analysis
python -m src.evaluate --seeds 42 43 44 --diagnose --broker --full

# Train & evaluate W5 WGAN-GP synthetic medical property manifold
python -m src.agents.property_gan --epochs 250 --seed 42

# Game theory (Nash, Pareto, Price of Anarchy), emergent dynamics & robustness sweeps
python -m src.multi_agent_analysis --seeds 42 43 44 --episodes 250

# Report figures -> results/figures/
python -m src.plots
python -m src.plots_miguel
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

Outputs: `results/checkpoints/<role>_dqn_<run>_seed<N>.pt`,
`results/train_log_<run>_seed<N>.json`, `results/eval_summary.json`.
Training seeds are `seed + episode`; evaluation seeds start at 1,000,000
(no overlap).

## Environment interface (shared contract for all modules)

One negotiation = up to `max_steps_per_episode` rounds. Each round:
`env.step_buyer(a_buyer)` → (`env.step_broker(a_broker)` if `config.use_broker`)
→ `env.step_seller(a_seller)`.

**Observation** (all three agents, shape 14, prices normalised by 2,000,000):

| Index | Content |
|---|---|
| 0–7 | Property features in [-1, 1]: size, age, location, compliance, equipment, zoning, trend, demand |
| 8 | Bid visible to the agent (buyer: its own last bid; broker: the offered bid; seller: the bid forwarded by the broker) |
| 9 | Listing price |
| 10 | Time remaining (fraction) |
| 11 | Private value: buyer's value estimate / seller's reservation price / broker's (less noisy) value estimate |
| 12–13 | Relative price ratios, x10 scaled. Buyer: estimate/listing−1, last bid/estimate−1. Broker: offered bid/estimate−1, listing/estimate−1. Seller: bid·(1−commission)/reservation−1 (≥ 0 ⇔ acceptable net of the fee), listing/reservation−1 |

Index 11 is where the W2 price predictor plugs in for the buyer (indices 12–13
are derived from it, so they must be recomputed from the predictor's output);
indices 0–7 are the input of the W4 autoencoder.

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

- [x] Turn-based environment, DQN buyer / seller / broker, training loop
- [x] W1 heuristic baselines (`FixedBuyer`, `CMABuyer`, `Markup120Seller`, `HeuristicBroker`), held-out evaluation, policy diagnostics
- [x] Real Ames property pool (`--pool`, W2 MLP estimate via `src/models/price_model.py`, train on val, evaluate on test)
- [x] W5 WGAN-GP synthetic medical properties (`src/agents/property_gan.py` & `GANMarketEnv`)
- [x] Ablations (No-RL, No-GAN, No-Broker; W4 AE ablation pending `state_encoder.py`), 6-regime failure analysis, Nash/Pareto game theory, emergent-behaviour & robustness metrics
- [ ] W4 latent state (`state_encoder.py`), W6 saliency, final merged report, video