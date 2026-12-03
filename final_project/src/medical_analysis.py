"""Read-only W6 analysis of simulated compliance and frozen agent policies.

Run from final_project: python -m src.medical_analysis
Ames-based compliance is a simulated proxy, not clinical certification.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


def remediation(value, compliance, threshold, rate):
    return rate * np.maximum(0., threshold - compliance) * value


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def summarize_deals(df):
    deals = df[df.deal]
    return dict(episodes=len(df), deal_rate=float(df.deal.mean()),
                buyer_reward=float(df.buyer_reward.mean()),
                seller_reward=float(df.seller_reward.mean()),
                broker_reward=float(df.broker_reward.mean()),
                joint_reward=float(df.joint_reward.mean()),
                mean_rounds=float(df.rounds.mean()),
                deal_count=len(deals),
                below_threshold_deal_rate=float(deals.below_threshold.mean()) if len(deals) else None,
                mean_remediation_on_deals=float(deals.remediation.mean()) if len(deals) else None,
                negative_buyer_transaction_margin_rate=float((deals.buyer_transaction_margin < 0).mean()) if len(deals) else None,
                negative_seller_transaction_margin_rate=float((deals.seller_transaction_margin < 0).mean()) if len(deals) else None)


def q_saliency(agent, obs, action):
    """Absolute gradient of chosen-action Q margin versus best alternative."""
    x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    q = agent.q_net(x).reshape(-1)
    alternatives = torch.cat((q[:action], q[action+1:]))
    margin = q[action] - alternatives.max()
    return torch.autograd.grad(margin, x)[0].detach().numpy()[0]


def counterfactual(rows, threshold, rate, reward_scale):
    """Reprice remediation on identical frozen-policy trajectories, not retraining."""
    d = rows.copy()
    new_cost = remediation(d.true_value.to_numpy(), d.compliance.to_numpy(), threshold, rate)
    new_cost = np.where(d.deal, new_cost, 0.)
    d['buyer_reward'] += (d.remediation - new_cost) / reward_scale
    d['remediation'] = new_cost
    d['below_threshold'] = d.compliance < threshold
    d['buyer_transaction_margin'] = np.where(d.deal, d.true_value-d.price-new_cost, np.nan)
    d['joint_reward'] = d.buyer_reward+d.seller_reward+d.broker_reward
    return d


def rollout(env, agents, scenario_seed, collect_saliency):
    obs, _ = env.reset(seed=scenario_seed)
    totals = np.zeros(3)
    gradients = []
    rounds = 0
    def action(role, state):
        a = int(agents[role].act(state, greedy=True))
        if collect_saliency:
            gradients.append((role, np.array(state, copy=True), q_saliency(agents[role], state, a)))
        return a
    while True:
        nxt = env.step_buyer(action('buyer', obs))
        if env.use_broker:
            nxt = env.step_broker(action('broker', nxt))
        obs, rewards, terminated, truncated, info = env.step_seller(action('seller', nxt))
        totals += rewards
        rounds += 1
        if terminated or truncated:
            break
        if rounds > env.config.max_steps_per_episode:
            raise RuntimeError('Episode exceeded configured horizon')
    deal = bool(info['deal'])
    price = float(info['price']) if deal else 0.
    cost = float(info.get('remediation', 0.)) if deal else 0.
    return dict(scenario_seed=scenario_seed, property_id=int(env.property_id), deal=deal,
                true_value=float(env.true_value), compliance=float(info['compliance']),
                price=price, reservation=float(env.reservation_price), fee=float(info['fee']),
                remediation=cost, rounds=rounds, buyer_reward=totals[0], seller_reward=totals[1],
                broker_reward=totals[2], joint_reward=totals.sum(),
                below_threshold=info['compliance'] < env.config.compliance_threshold,
                buyer_transaction_margin=env.true_value-price-cost if deal else np.nan,
                seller_transaction_margin=price-info['fee']-env.reservation_price if deal else np.nan), gradients


def main(a):
    from src.utils.config import CONFIG
    from src.train import with_overrides
    from src.evaluate import load_rl_agents
    from src.environment.market_env import MedicalMarketEnv
    from src.models.price_model import load_price_model
    out, figs = Path(a.out), Path(a.figures)
    out.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    with np.load(a.pool, allow_pickle=False) as f:
        pool = dict(f)
    names = list(map(str, pool['env_feature_names']))
    if len(names) != 8 or not np.allclose(pool['compliance'], (pool['features'][:,3]+1)/2, atol=1e-6):
        raise ValueError('Unexpected environment feature or compliance schema')
    cfg = with_overrides(CONFIG, pool_path=a.pool, pool_split='test', use_mlp_estimate=True)
    rate, scale = cfg.pool_remediation_rate, cfg.reward_scale
    values = pool['price'] * cfg.medical_price_multiplier
    c = pool['compliance']
    pool_rows = []
    for split in ('val','test','synth'):
        m = pool['split']==split
        if not m.any(): raise ValueError(f'Missing partition {split}')
        for t in THRESHOLDS:
            costs = remediation(values[m], c[m], t, rate)
            pool_rows.append(dict(split=split, threshold=t, n=int(m.sum()),
                                  below_threshold_rate=float(np.mean(c[m]<t)),
                                  mean_remediation=float(costs.mean()),
                                  mean_remediation_if_needed=float(costs[costs>0].mean()) if (costs>0).any() else None))
    pool_df = pd.DataFrame(pool_rows)
    pool_df.to_csv(out/'compliance_pool.csv', index=False)
    mlp, meta = load_price_model(a.mlp)
    test = pool['split']=='test'
    feature_names = list(map(str,pool['feature_names']))
    if feature_names != list(map(str,meta['feature_names'])): raise ValueError('MLP feature schema mismatch')
    x = torch.tensor((pool['X'][test]-meta['input_mean'])/meta['input_scale'],dtype=torch.float32,requires_grad=True)
    pred = mlp(x)
    g = torch.autograd.grad(pred.sum(),x)[0].detach().numpy() * meta['t_scale']
    mlp_df = pd.DataFrame({'feature':feature_names,'mean_abs_log_price_gradient':abs(g).mean(0),'mean_signed_log_price_gradient':g.mean(0)}).sort_values('mean_abs_log_price_gradient',ascending=False)
    mlp_df.to_csv(out/'mlp_saliency.csv',index=False)
    all_rows, all_sweep, all_saliency = [], [], []
    variants = [('MLP',False,False),('MLP + AE + GAN',True,True)]
    for architecture, latent, synth in variants:
        for broker in (False, True):
            group = 'broker' if broker else 'no_broker'
            conf = with_overrides(cfg,use_broker=broker,use_latent=latent,use_synth=synth)
            env = MedicalMarketEnv(conf)
            for seed in a.seeds:
                agents = load_rl_agents(conf,env.obs_dim,seed)
                for agent in agents.values(): agent.q_net.eval()
                rows, grads = [], []
                for i in range(a.episodes):
                    r, g_rows = rollout(env,agents,1_000_000+i,i<a.saliency_episodes)
                    rows.append(r); grads.extend(g_rows)
                df = pd.DataFrame(rows)
                df = df.assign(architecture=architecture,group=group,training_seed=seed)
                expected = remediation(df.true_value,df.compliance,conf.compliance_threshold,rate)*df.deal
                if not np.allclose(expected,df.remediation,rtol=1e-5,atol=.1): raise ValueError('Remediation calculation differs from environment')
                all_rows.append(df)
                for t in THRESHOLDS:
                    counter = counterfactual(df,t,rate,scale)
                    if np.isclose(t,conf.compliance_threshold) and not np.allclose(counter.buyer_reward,df.buyer_reward): raise ValueError('Baseline reward mismatch')
                    all_sweep.append(dict(architecture=architecture,group=group,training_seed=seed,threshold=t,**summarize_deals(counter)))
                for role in agents:
                    role_rows = [(o,g) for r,o,g in grads if r==role]
                    if not role_rows: continue
                    obs = np.stack([o for o,_ in role_rows]); grad = np.stack([g for _,g in role_rows])
                    # Local sensitivity for a one-empirical-SD change in each input.
                    # Constant inputs have zero scaled sensitivity, not necessarily zero raw gradient.
                    sd = obs.std(0); raw = abs(grad).mean(0); weighted = raw*sd
                    rel_listing = 'estimate_over_listing' if role=='buyer' else 'listing_over_private_value'
                    feature_labels = names+['bid_scaled','listing_scaled','time_remaining','private_value_scaled','relative_bid','relative_'+rel_listing]+[f'latent_{j:02d}' for j in range(env.obs_dim-14)]
                    if len(feature_labels)!=env.obs_dim: raise ValueError('Unexpected DQN observation dimension')
                    for j,n in enumerate(feature_labels):
                        all_saliency.append(dict(architecture=architecture,group=group,training_seed=seed,role=role,feature=n,decisions=len(obs),mean_abs_q_margin_gradient=float(raw[j]),observation_sd=float(sd[j]),sd_scaled_gradient=float(weighted[j])))
                print(f'{architecture} | {group} | seed {seed}: deal rate {df.deal.mean():.1%}')
    episodes = pd.concat(all_rows,ignore_index=True)
    sweep = pd.DataFrame(all_sweep)
    sal = pd.DataFrame(all_saliency)
    episodes.to_csv(out/'medical_episodes.csv',index=False)
    sweep.to_csv(out/'threshold_sensitivity_by_seed.csv',index=False)
    sal.to_csv(out/'dqn_saliency_by_seed.csv',index=False)
    keys = ['architecture','group','threshold']
    metrics = ['deal_rate','buyer_reward','seller_reward','broker_reward','joint_reward','mean_rounds','below_threshold_deal_rate','mean_remediation_on_deals','negative_buyer_transaction_margin_rate','negative_seller_transaction_margin_rate']
    summary = sweep.groupby(keys,sort=False)[metrics].mean().reset_index()
    summary.to_csv(out/'threshold_sensitivity.csv',index=False)
    sal_summary = sal.groupby(['architecture','group','role','feature'],sort=False)[['mean_abs_q_margin_gradient','sd_scaled_gradient']].mean().reset_index()
    sal_summary.to_csv(out/'dqn_saliency.csv',index=False)
    # Compliance strata at the actual simulator threshold; episode-weighted within seed.
    strata = []
    for (arch,group,seed,below),d in episodes.groupby(['architecture','group','training_seed','below_threshold']):
        strata.append(dict(architecture=arch,group=group,training_seed=int(seed),below_threshold=bool(below),**summarize_deals(d)))
    pd.DataFrame(strata).to_csv(out/'compliance_outcomes_by_seed.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4))
    for split,d in pool_df.groupby('split'): ax.plot(d.threshold,100*d.below_threshold_rate,marker='o',label=split)
    ax.set(xlabel='Simulated compliance threshold',ylabel='Properties below threshold (%)',title='Compliance proxy distribution'); ax.legend(); save_plot(fig,figs/'medical_compliance_distribution.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for (arch,group),d in summary.groupby(['architecture','group']):
        label=f'{arch} / {group.replace("_"," ")}'
        axes[0].plot(d.threshold,d.buyer_reward,marker='o',label=label)
        axes[1].plot(d.threshold,100*d.negative_buyer_transaction_margin_rate,marker='o',label=label)
    axes[0].set(xlabel='Compliance threshold',ylabel='Mean buyer reward',title='Frozen-policy remediation sensitivity'); axes[1].set(xlabel='Compliance threshold',ylabel='Negative buyer margin among deals (%)',title='Transaction margin sensitivity'); axes[0].legend(fontsize=7); save_plot(fig,figs/'medical_threshold_sensitivity.png')
    fig,ax=plt.subplots(figsize=(8,6)); top=mlp_df.head(15).iloc[::-1]; ax.barh(top.feature,top.mean_abs_log_price_gradient); ax.set(xlabel='Mean absolute gradient (log price per standardized input)',title='MLP local sensitivity on test properties'); save_plot(fig,figs/'medical_mlp_saliency.png')
    for arch,_l,_s in variants:
        d=sal_summary[(sal_summary.architecture==arch)&(sal_summary.group=='broker')]
        fig,axes=plt.subplots(1,3,figsize=(13,5))
        for ax,role in zip(axes,('buyer','seller','broker')):
            top=d[d.role==role].nlargest(10,'sd_scaled_gradient').iloc[::-1]
            ax.barh(top.feature,top.sd_scaled_gradient); ax.set(title=role.capitalize(),xlabel='SD-scaled Q-margin sensitivity')
        save_plot(fig,figs/('medical_dqn_saliency_'+('combined' if _l else 'mlp')+'.png'))
    report=dict(episodes_per_seed=a.episodes,seeds=a.seeds,saliency_episodes_per_seed=a.saliency_episodes,actual_threshold=cfg.compliance_threshold,remediation_rate=rate,reward_scale=scale,medical_price_multiplier=cfg.medical_price_multiplier,scope='Simulated Ames compliance proxies, not observed medical certification.',counterfactual='Frozen trajectories; only remediation and resulting buyer/joint rewards change. No policy adaptation or hard regulatory gate.',saliency='Local gradients, not causal attribution; off-manifold perturbations and correlated latent features limit interpretation.',baseline=summary[np.isclose(summary.threshold,cfg.compliance_threshold)].to_dict(orient='records'))
    (out/'medical_analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('\nBaseline compliance outcomes'); print(summary[np.isclose(summary.threshold,cfg.compliance_threshold)][['architecture','group','deal_rate','below_threshold_deal_rate','mean_remediation_on_deals','negative_buyer_transaction_margin_rate']].to_string(index=False))
    print('\nThreshold sensitivity'); print(summary[['architecture','group','threshold','buyer_reward','negative_buyer_transaction_margin_rate']].to_string(index=False))
    print(f'Analysis written to {out}; figures written to {figs}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool',default='data/property_pool.npz'); p.add_argument('--mlp',default='results/checkpoints/price_mlp.pt')
    p.add_argument('--out',default='results/analysis/medical'); p.add_argument('--figures',default='results/figures')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]); p.add_argument('--episodes',type=int,default=500); p.add_argument('--saliency-episodes',type=int,default=100)
    a=p.parse_args()
    if not 0<a.saliency_episodes<=a.episodes: p.error('Require 0 < saliency episodes <= episodes')
    main(a)
