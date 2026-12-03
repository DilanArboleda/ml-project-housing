"""Frozen-policy cross-play and role substitution on held-out Ames scenarios.
Run from final_project: python -m src.interaction_analysis
No training or modification of existing artifacts. Cross-play measures transfer,
not temporal co-adaptation or unrestricted Nash equilibrium.
"""
from __future__ import annotations
import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize(frame):
    metrics = ['deal_rate', 'joint_reward', 'buyer_reward', 'seller_reward', 'broker_reward', 'rounds', 'blocked_frac']
    return frame.groupby(['architecture','group','experiment','profile'], sort=False)[metrics].agg(['mean','std','count']).reset_index()


def main(a):
    from src.utils.config import CONFIG
    from src.train import with_overrides
    from src.environment.market_env import MedicalMarketEnv
    from src.evaluate import load_rl_agents, evaluate_pair
    from src.agents.heuristic import HeuristicBuyer, HeuristicSeller, HeuristicBroker
    out, figs = Path(a.out), Path(a.figures)
    out.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, latent, synth in [('MLP',False,False),('MLP + AE + GAN',True,True)]:
        for broker in (False,True):
            group = 'broker' if broker else 'no_broker'
            roles = ['buyer','seller'] + (['broker'] if broker else [])
            cfg = with_overrides(CONFIG,pool_path=a.pool,pool_split='test',use_mlp_estimate=True,use_latent=latent,use_synth=synth,use_broker=broker)
            env = MedicalMarketEnv(cfg)
            learned = {s:load_rl_agents(cfg,env.obs_dim,s) for s in a.seeds}
            for agents in learned.values():
                for agent in agents.values(): agent.q_net.eval()
            heuristics = dict(buyer=HeuristicBuyer(),seller=HeuristicSeller(),broker=HeuristicBroker())
            def run(agents, experiment, profile, seeds):
                start = perf_counter()
                m = evaluate_pair(env,agents,a.episodes,seed0=a.scenario_seed,config=cfg)
                elapsed = perf_counter()-start
                rows.append(dict(architecture=name,group=group,experiment=experiment,profile=profile,
                                 **{r+'_seed':s for r,s in zip(roles,seeds)},episodes=a.episodes,
                                 elapsed_seconds=elapsed,episodes_per_second=a.episodes/max(elapsed,1e-9),
                                 joint_reward=sum(m[r+'_reward'] for r in roles),**m))
            for seeds in product(a.seeds,repeat=len(roles)):
                run({r:learned[s][r] for r,s in zip(roles,seeds)},'cross_play',
                    'same_seed' if len(set(seeds))==1 else 'mixed_seed',seeds)
            for flags in product((False,True),repeat=len(roles)):
                # All-heuristic policies are deterministic; evaluate only once.
                for s in (a.seeds if any(flags) else a.seeds[:1]):
                    run({r:learned[s][r] if f else heuristics[r] for r,f in zip(roles,flags)},
                        'role_substitution',''.join('R' if f else 'H' for f in flags),
                        tuple(s if f else None for f in flags))
            print(f'{name} | {group}: completed',flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/'interaction_runs.csv',index=False)
    summary = summarize(df)
    summary.columns = ['_'.join(filter(None,c)) for c in summary.columns]
    summary.to_csv(out/'interaction_summary.csv',index=False)
    cross = summary[summary.experiment=='cross_play']
    print('\nCross-play (descriptive profile averages)')
    print(cross[['architecture','group','profile','deal_rate_mean','joint_reward_mean','rounds_mean']].to_string(index=False))
    role = summary[summary.experiment=='role_substitution']
    print('\nRole substitution (buyer, seller, optional broker; R=RL, H=heuristic)')
    print(role[['architecture','group','profile','deal_rate_mean','joint_reward_mean']].to_string(index=False))
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,(group,d) in zip(axes,cross.groupby('group',sort=False)):
        p=d.pivot(index='architecture',columns='profile',values='deal_rate_mean')*100
        p.plot.bar(ax=ax,rot=0); ax.set(title=group.replace('_',' ').capitalize(),ylabel='Deal rate (%)',xlabel='',ylim=(0,100)); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figs/'interaction_cross_play.png',dpi=200); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
    for ax,((arch,group),d) in zip(axes.ravel(),role.groupby(['architecture','group'],sort=False)):
        ax.bar(d.profile,d.deal_rate_mean*100); ax.set(title=f'{arch} | {group}',ylabel='Deal rate (%)',ylim=(0,100),xlabel='Role policy profile')
    fig.tight_layout(); fig.savefig(figs/'interaction_role_substitution.png',dpi=200); plt.close(fig)
    report={'seeds':a.seeds,'episodes_per_profile':a.episodes,'scenario_seed':a.scenario_seed,'role_order':['buyer','seller','broker (optional)'],
            'evaluations':len(df),'total_episodes':int(df.episodes.sum()),'limitations':['Cross-play profiles share trained agents and scenarios; profile means and standard deviations are descriptive, not independent statistical replicates.','Two versus three roles changes the game and is not a large-population scalability test.','Runtime is hardware-specific. Frozen policies do not establish temporal co-adaptation or Nash equilibrium.']}
    (out/'interaction_analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Analysis written to {out}; figures written to {figs}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool',default='data/property_pool.npz'); p.add_argument('--out',default='results/analysis/interaction'); p.add_argument('--figures',default='results/figures')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]); p.add_argument('--episodes',type=int,default=100); p.add_argument('--scenario-seed',type=int,default=2000000)
    a=p.parse_args()
    if a.episodes<=0 or len(set(a.seeds))!=len(a.seeds) or len(a.seeds)<2: p.error('Require positive episodes and at least two distinct training seeds')
    main(a)
