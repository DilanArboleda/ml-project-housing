# Final Project — Medical Real Estate Market Simulator
## Group 1 — Multi-Agent Learning System

A multi-agent reinforcement learning environment where buyers, sellers, and
brokers negotiate medical real estate properties, learning optimal strategies
through repeated interaction.

### Structure


final_project/
├── src/
│ ├── agents/ # Buyer, Seller, Broker agents + baselines
│ ├── environment/ # Market environment (Gymnasium)
│ ├── utils/ # Helpers (logging, metrics)
│ └── train.py # Multi-agent training loop
├── notebooks/ # EDA, experiments, visualization
├── results/ # Figures, checkpoints, logs
└── report/ # LaTeX report




### Setup

```bash
pip install gymnasium torch numpy pandas matplotlib seaborn scikit-learn


Reproduce


python -m src.train --config configs/default.yaml
python -m src.evaluate --checkpoint results/checkpoints/



