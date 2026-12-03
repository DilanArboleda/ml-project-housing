"""Matched training runs with temporal checkpoints, isolated from published artifacts."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from src.train import LOG_KEYS, make_agents, play_episode, with_overrides
from src.utils.config import CONFIG
from src.perception_ablation import make_environment


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_for(pool, seed, group, split):
    return with_overrides(CONFIG, pool_path=str(pool), pool_split=split, seed=seed,
                          use_broker=group == "broker", use_mlp_estimate=True,
                          use_latent=False, use_synth=False)


def run_path(root, mode, group, seed):
    return Path(root) / "runs" / mode / group / f"seed{seed}"


def save_stage(path, agents, episode):
    target = path / f"episode_{episode:04d}"
    target.mkdir()
    for role, agent in agents.items():
        torch.save(agent.state_dict(), target / f"{role}.pt")


def clean(value):
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def verify_mask(pool, seed, group):
    cfg = config_for(pool, seed, group, "val")
    control, masked = (make_environment(cfg, mode) for mode in ("mlp", "masked"))
    a, _ = control.reset(seed=seed)
    b, _ = masked.reset(seed=seed)
    np.testing.assert_array_equal(a[:11], b[:11])
    np.testing.assert_array_equal(b[11:14], np.zeros(3))
    for key in ("true_value", "listing_price", "reservation_price", "buyer_value_estimate", "broker_value_estimate"):
        if getattr(control, key) != getattr(masked, key):
            raise AssertionError(f"Mask changed hidden market state: {key}")
    for _ in range(cfg.max_steps_per_episode):
        np.testing.assert_array_equal(control.step_buyer(2), masked.step_buyer(2))
        if cfg.use_broker:
            np.testing.assert_array_equal(control.step_broker(2), masked.step_broker(2))
        x, y = control.step_seller(0), masked.step_seller(0)
        np.testing.assert_array_equal(x[0][:11], y[0][:11])
        np.testing.assert_array_equal(y[0][11:14], np.zeros(3))
        assert x[1:] == y[1:], "Mask changed transition or reward"
        if x[2] or x[3]:
            break
    print(f"Mask invariant checks passed: {group}", flush=True)


def train_run(a, mode, group, seed, pool_hash):
    path = run_path(a.root, mode, group, seed)
    cfg = config_for(a.pool, seed, group, "val")
    meta = dict(mode=mode, group=group, seed=seed, episodes=a.episodes,
                stages=a.stages, pool_sha256=pool_hash, config=vars(cfg),
                torch_version=str(torch.__version__))
    # Normalize configuration values for a stable JSON comparison.
    meta = json.loads(json.dumps(meta, default=str))
    done = path / "completed.json"
    if path.exists():
        if done.exists() and json.loads(done.read_text(encoding="utf-8")) == meta:
            roles = ["buyer", "seller"] + (["broker"] if group == "broker" else [])
            if (path / "training_log.json").is_file() and all(
                    (path / f"episode_{ep:04d}" / f"{r}.pt").is_file()
                    for ep in a.stages for r in roles):
                print(f"Already completed: {mode} | {group} | seed {seed}", flush=True)
                return
        raise RuntimeError(f"Existing incomplete or incompatible run: {path}. Use a new root or archive that run.")
    path.mkdir(parents=True)
    env = make_environment(cfg, mode)
    agents = make_agents(cfg, env.obs_dim)
    save_stage(path, agents, 0)
    log = {k: [] for k in LOG_KEYS}
    for ep in range(1, a.episodes + 1):
        stats = play_episode(env, agents, seed=seed + ep, train=True, config=cfg)
        stats.update(episode=ep, eps=agents["buyer"].eps)
        for key in LOG_KEYS:
            log[key].append(clean(stats[key]))
        if ep in a.stages:
            save_stage(path, agents, ep)
        if ep % 100 == 0 or ep == a.episodes:
            w = slice(-100, None)
            print(f"{mode} | {group} | seed {seed} | ep {ep}/{a.episodes} | "
                  f"deal {np.mean(log['deal'][w]):.1%} | eps {agents['buyer'].eps:.3f}", flush=True)
    (path / "training_log.json").write_text(json.dumps(log, allow_nan=False), encoding="utf-8")
    done.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", default="data/property_pool.npz")
    p.add_argument("--root", default="results/supplementary")
    p.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    p.add_argument("--groups", nargs="+", choices=["no_broker", "broker"], default=["no_broker", "broker"])
    p.add_argument("--modes", nargs="+", choices=["mlp", "masked"], default=["mlp", "masked"])
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--stages", nargs="+", type=int, default=[0,500,1000,1500,2000])
    a = p.parse_args()
    if (a.episodes < 1 or sorted(set(a.stages)) != a.stages or a.stages[0] != 0
            or a.stages[-1] != a.episodes or len(set(a.seeds)) != len(a.seeds)
            or len(set(a.groups)) != len(a.groups) or len(set(a.modes)) != len(a.modes)):
        p.error("Stages must be sorted, unique, start at 0 and end at --episodes; seeds/groups/modes must be unique")
    pool_hash = digest(a.pool)
    for group in a.groups:
        verify_mask(a.pool, a.seeds[0], group)
        for seed in a.seeds:
            for mode in a.modes:
                train_run(a, mode, group, seed, pool_hash)
    print(f"Supplementary training completed: {a.root}")


if __name__ == "__main__":
    main()
