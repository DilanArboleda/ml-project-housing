"""
DQN-based agents (Workshop 3 transfer).

Each agent has its own Q-network, replay buffer and RNG.
Agents share the environment but NOT the network weights.
Runs on CPU (the networks are tiny; a GPU would not help).
"""
from __future__ import annotations
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden=(64, 64)):
        super().__init__()
        layers = []
        prev = obs_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int, rng: np.random.Generator):
        self.buffer = deque(maxlen=capacity)
        self.rng = rng

    def push(self, s, a, r, s_next, done):
        self.buffer.append((s, a, r, s_next, done))

    def sample(self, batch_size: int):
        idx = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
        s, a, r, s_next, d = zip(*(self.buffer[i] for i in idx))
        return (np.array(s, dtype=np.float32),
                np.array(a, dtype=np.int64),
                np.array(r, dtype=np.float32),
                np.array(s_next, dtype=np.float32),
                np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """Single DQN agent with target network and epsilon-greedy exploration."""

    def __init__(self, obs_dim: int, action_dim: int, hidden=(64, 64),
                 lr=1e-3, gamma=0.95, buffer_size=50_000,
                 eps_start=1.0, eps_end=0.05, eps_decay=0.995,
                 target_update=100, seed=42):
        self.action_dim = action_dim
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.target_update = target_update
        self.step_count = 0

        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)          # only affects weight initialisation order

        self.q_net = QNetwork(obs_dim, action_dim, hidden)
        self.target_net = QNetwork(obs_dim, action_dim, hidden)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber: robust to reward outliers
        self.buffer = ReplayBuffer(buffer_size, self.rng)

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.integers(self.action_dim))
        with torch.no_grad():
            q = self.q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax().item())

    def store(self, s, a, r, s_next, done):
        self.buffer.push(s, a, r, s_next, done)

    def learn(self, batch_size=64, warmup=0):
        if len(self.buffer) < max(batch_size, warmup):
            return None
        s, a, r, s_next, d = self.buffer.sample(batch_size)
        s = torch.as_tensor(s)
        a = torch.as_tensor(a).unsqueeze(1)
        r = torch.as_tensor(r).unsqueeze(1)
        s_next = torch.as_tensor(s_next)
        d = torch.as_tensor(d).unsqueeze(1)

        q = self.q_net(s).gather(1, a)
        with torch.no_grad():
            q_next = self.target_net(s_next).max(1, keepdim=True)[0]
            target = r + self.gamma * q_next * (1 - d)
        loss = self.loss_fn(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
        self.optimizer.step()

        self.step_count += 1
        if self.step_count % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return float(loss.item())

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def state_dict(self):
        return {"q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "eps": self.eps}

    def load_state_dict(self, sd):
        self.q_net.load_state_dict(sd["q_net"])
        self.target_net.load_state_dict(sd["target_net"])
        self.eps = sd["eps"]