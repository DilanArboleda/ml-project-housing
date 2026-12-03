"""Greedy temporal cross-play and matched buyer valuation ablation on real test scenarios."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from collections import Counter
from itertools import product
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.train import make_agents, play_episode
from src.strategy_training import config_for, run_path, digest
from src.perception_ablation import make_environment


class ActionRecorder:
    def __init__(self, agent, role):
        self.agent, self.role = agent, role
        self.counts = Counter()

    def act(self, obs, greedy=False):
        action = self.agent.act(obs, greedy=greedy)
        self.counts[("all", action)] += 1
        if self.role == "seller":
            category = "no_bid" if obs[8] <= 0 else ("acceptable" if obs[12] >= 0 else "below_reservation")
            self.counts[(category, action)] += 1
        elif self.role == "broker":
            self.counts[("positive_bid" if obs[8] > 0 else "no_bid", action)] += 1
        return action


def evaluate(env, agents, cfg, episodes, seed0):
    recorders = {role: ActionRecorder(agent, role) for role, agent in agents.items()}
    stats = [play_episode(env, recorders, seed=seed0+i, train=False, config=cfg)
             for i in range(episodes)]
    metrics = {k: float(np.mean([s[k] for s in stats])) for k in
               ("deal", "buyer_reward", "seller_reward", "broker_reward", "rounds", "blocked_frac", "withdrew", "expired")}
    metrics["deal_rate"] = metrics.pop("deal")
    metrics["joint_reward"] = sum(metrics[r+"_reward"] for r in agents)
    for k in ("price_ratio", "commission_rate"):
        vals = [s[k] for s in stats if s["deal"] and np.isfinite(s[k])]
        metrics[k] = float(np.mean(vals)) if vals else np.nan
    actions = []
    for role, rec in recorders.items():
        for category in sorted({c for c, _ in rec.counts}):
            n = sum(rec.counts[category, a] for a in range(4))
            for act in range(4):
                actions.append(dict(role=role, category=category, action=act,
                                    count=rec.counts[category,act], decisions=n,
                                    fraction=rec.counts[category,act]/n))
    return metrics, actions


def load_run(a, mode, group, seed, pool_hash):
    path = run_path(a.root, mode, group, seed)
    meta = json.loads((path / "completed.json").read_text(encoding="utf-8"))
    if meta["pool_sha256"] != pool_hash or meta["stages"] != a.stages:
        raise ValueError(f"Pool or checkpoint schedule mismatch: {path}")
    cfg = config_for(a.pool, seed, group, "test")
    env = make_environment(cfg, mode)
    stages = {}
    for ep in a.stages:
        agents = make_agents(cfg, env.obs_dim)
        for role, agent in agents.items():
            agent.load_state_dict(torch.load(path / f"episode_{ep:04d}" / f"{role}.pt", map_location="cpu", weights_only=True))
            agent.q_net.eval()
        stages[ep] = agents
    return cfg, env, stages


def plot_results(out, final, temporal, actions, stages, groups):
    fig, axes = plt.subplots(1, len(groups), figsize=(5*len(groups),4), squeeze=False, sharey=True)
    for ax, group in zip(axes[0], groups):
        d = final[final.group == group].groupby("mode").deal_rate.agg(["mean","std"]).reindex(["mlp","masked"])
        ax.bar(["MLP", "Masked buyer"], d["mean"]*100, yerr=d["std"].fillna(0)*100, capsize=4)
        ax.set(title=group.replace("_"," ").title(), ylabel="Deal rate (%)", ylim=(0,105))
    fig.tight_layout(); fig.savefig(out/"perception_ablation.png", dpi=200); plt.close(fig)
    for group in groups:
        d = temporal[temporal.group == group]
        roles = list(dict.fromkeys(d.focal_role))
        fig, axes = plt.subplots(1,len(roles),figsize=(4.7*len(roles),4),squeeze=False,layout="constrained")
        for ax, role in zip(axes[0],roles):
            grid = d[d.focal_role==role].pivot_table(index="focal_episode",columns="opponent_episode",values="deal_rate").reindex(index=stages,columns=stages)
            im=ax.imshow(grid*100, vmin=0,vmax=100, cmap="viridis",aspect="equal")
            ax.set(xticks=range(len(stages)),yticks=range(len(stages)),xticklabels=stages,yticklabels=stages,title=role.title(),xlabel="Other roles' training episode",ylabel="Focal training episode")
            for i,j in product(range(len(stages)),repeat=2):
                v=grid.iloc[i,j]*100
                ax.text(j,i,f"{v:.0f}",ha="center",va="center",color="white" if v<65 else "black",fontsize=8)
        fig.colorbar(im,ax=list(axes[0]),label="Deal rate (%)",shrink=.8)
        fig.savefig(out/f"temporal_cross_play_{group}.png",dpi=200); plt.close(fig)
    diag=actions[(actions.focal_episode==actions.opponent_episode)&(actions.category=="all") & (actions.focal_role=="buyer")]
    if not diag.empty:
        fig,axes=plt.subplots(len(groups),3,figsize=(13,3.5*len(groups)),squeeze=False,sharex=True,sharey=True)
        for i,group in enumerate(groups):
            for j,role in enumerate(["buyer","seller","broker"]):
                ax=axes[i,j]; d=diag[(diag.group==group)&(diag.role==role)]
                if d.empty: ax.set_visible(False); continue
                for action, subset in d.groupby("action"):
                    curve=subset.groupby("focal_episode").fraction.mean().reindex(stages)
                    ax.plot(stages,curve*100,marker="o",label=f"Action {action}")
                ax.set(title=f"{group} | {role}",xlabel="Training episode",ylabel="Greedy action share (%)",ylim=(0,100)); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out/"strategy_evolution.png",dpi=200); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="results/supplementary")
    p.add_argument("--pool",default="data/property_pool.npz")
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--groups",nargs="+",choices=["no_broker","broker"],default=["no_broker","broker"])
    p.add_argument("--stages",nargs="+",type=int,default=[0,500,1000,1500,2000])
    p.add_argument("--episodes",type=int,default=100)
    p.add_argument("--final-episodes",type=int,default=500)
    p.add_argument("--scenario-seed",type=int,default=3000000)
    p.add_argument("--final-scenario-seed",type=int,default=1000000)
    a=p.parse_args()
    if (a.episodes<1 or a.final_episodes<1 or sorted(set(a.stages))!=a.stages or a.stages[0]!=0
            or len(a.stages)<2 or len(set(a.seeds))!=len(a.seeds) or len(set(a.groups))!=len(a.groups)):
        p.error("Require positive episode counts, unique seeds/groups and sorted unique stages beginning at zero")
    if min(a.scenario_seed,a.final_scenario_seed)<=max(a.seeds)+a.stages[-1]:
        p.error("Evaluation seeds must follow the training seed range")
    root=Path(a.root); out=root/"analysis"; figs=root/"figures"
    out.mkdir(parents=True,exist_ok=True); figs.mkdir(parents=True,exist_ok=True)
    pool_hash=digest(a.pool); final_rows=[]; temporal_rows=[]; action_rows=[]; final_actions=[]
    for group in a.groups:
        for seed in a.seeds:
            for mode in ("mlp","masked"):
                cfg,env,snapshots=load_run(a,mode,group,seed,pool_hash)
                metrics,acts=evaluate(env,snapshots[a.stages[-1]],cfg,a.final_episodes,a.final_scenario_seed)
                ident=dict(mode=mode,group=group,seed=seed,episodes=a.final_episodes)
                final_rows.append({**ident,**metrics}); final_actions.extend({**ident,**x} for x in acts)
                if mode=="masked": continue
                roles=list(snapshots[0]); cache={}
                # A focal role is varied against all remaining roles at a common stage.
                # The bilateral seller matrix duplicates the buyer matrix transposed; omit it.
                focals=roles if group=="broker" else ["buyer"]
                for focal in focals:
                    for i,j in product(a.stages,repeat=2):
                        key=tuple(i if r==focal else j for r in roles)
                        if key not in cache:
                            agents={r:snapshots[t][r] for r,t in zip(roles,key)}
                            cache[key]=evaluate(env,agents,cfg,a.episodes,a.scenario_seed)
                        metrics,acts=cache[key]
                        ident=dict(group=group,seed=seed,focal_role=focal,focal_episode=i,opponent_episode=j,episodes=a.episodes,
                                   **{r+"_episode":t for r,t in zip(roles,key)})
                        temporal_rows.append({**ident,**metrics}); action_rows.extend({**ident,**x} for x in acts)
                print(f"Temporal evaluation completed: {group} | seed {seed} | {len(cache)} distinct profiles",flush=True)
            print(f"Matched ablation completed: {group} | seed {seed}",flush=True)
    final=pd.DataFrame(final_rows); temporal=pd.DataFrame(temporal_rows); actions=pd.DataFrame(action_rows)
    final.to_csv(out/"perception_runs.csv",index=False)
    pd.DataFrame(final_actions).to_csv(out/"perception_actions.csv",index=False)
    temporal.to_csv(out/"temporal_cross_play.csv",index=False); actions.to_csv(out/"temporal_actions.csv",index=False)
    metrics=["deal_rate","joint_reward","buyer_reward","seller_reward","broker_reward","rounds"]
    summary=final.groupby(["group","mode"])[metrics].agg(["mean","std"])
    summary.to_csv(out/"perception_summary.csv")
    paired=final.pivot(index=["group","seed"],columns="mode",values=metrics)
    delta=paired.xs("masked",axis=1,level=1)-paired.xs("mlp",axis=1,level=1)
    delta.to_csv(out/"perception_paired_differences.csv")
    # Same-stage performance is counted once per seed, not once per focal role.
    diagonal=temporal[(temporal.focal_episode==temporal.opponent_episode)&(temporal.focal_role=="buyer")]
    diag_summary=diagonal.groupby(["group","focal_episode"])[metrics].mean()
    diag_summary.to_csv(out/"same_stage_summary.csv")
    temporal.groupby(["group","focal_role","focal_episode","opponent_episode"])[metrics].agg(["mean","std"]).to_csv(out/"temporal_summary.csv")
    plot_results(figs,final,temporal,actions,a.stages,a.groups)
    report=dict(seeds=a.seeds,groups=a.groups,stages=a.stages,pool_sha256=pool_hash,
                temporal_episodes_per_profile=a.episodes,final_episodes_per_profile=a.final_episodes,
                temporal_scenario_seed=a.scenario_seed,final_scenario_seed=a.final_scenario_seed,
                limitations=["Buyer valuation channels 11–13 are masked; public listing prices and property features remain informative. Broker valuation is unchanged.",
                             "Temporal profiles share training runs and evaluation scenarios; results are descriptive, not independent samples.",
                             "Temporal cross-play reveals policy-stage interaction, not a causal test of co-adaptation against frozen-opponent training.",
                             "Checkpoint zero is a random untrained network evaluated greedily, not a random-action baseline.",
                             "Snapshots store policy weights, target weights and epsilon, not exact resumable training state."])
    (out/"strategy_analysis.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("\nMatched perception ablation (mean across seeds)")
    print(final.groupby(["group","mode"])[metrics].mean().to_string())
    print("\nMasked minus MLP (paired seed mean)")
    print(delta.groupby(level="group").mean().to_string())
    print("\nSame-stage greedy evaluation")
    print(diag_summary.to_string())
    print(f"Analysis written to {out}; figures written to {figs}")


if __name__=="__main__":
    main()
