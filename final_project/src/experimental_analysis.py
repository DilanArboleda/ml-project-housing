"""Consolidate negotiation experiments without retraining or changing source results.

Run from final_project: python -m src.experimental_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

VARIANTS = {'': 'Uniform', '_ames': 'MLP', '_ames_nomlp': 'Noisy oracle',
            '_ames_ae': 'MLP + AE', '_ames_synth': 'MLP + GAN',
            '_ames_ae_synth': 'MLP + AE + GAN'}
SEEDS = (42, 43, 44)
GROUPS = {'no_broker': ('base', 'rl_vs_rl', 'heuristic_vs_heuristic'),
          'broker': ('broker', 'rl_all', 'heuristic_all')}
METRICS = ['deal_rate', 'buyer_reward', 'seller_reward', 'broker_reward',
           'joint_reward', 'rounds', 'price_ratio', 'fee_rate', 'blocked_frac',
           'withdraw_rate', 'expired_rate']
COLORS = dict(zip(VARIANTS.values(), ['#777777', '#257de0', '#a45bb1', '#f47230', '#008c72', '#b38a20']))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def summarize(df, groups, metrics):
    if df.empty:
        return pd.DataFrame()
    result = df.groupby(groups, sort=False, dropna=False)[metrics].agg(['mean', 'std', 'count'])
    result.columns = ['_'.join(c) for c in result.columns]
    return result.reset_index()


def main(results, out, figures, allow_partial=False):
    results, out, figures = map(Path, (results, out, figures))
    warnings = []
    rows, diagnostics, phases, curves, sources = [], [], [], [], []
    for suffix, label in VARIANTS.items():
        path = results / f'eval_summary{suffix}.json'
        if not path.exists():
            warnings.append(f'Missing evaluation: {path.name}')
        else:
            ev = read_json(path)
            sources.append(path.name)
            for group, (prefix, learned, baseline) in GROUPS.items():
                matchups = ev.get(group, {})
                if len(matchups.get(learned, [])) != len(SEEDS):
                    warnings.append(f'{path.name}: {group} expected three self-play results')
                for matchup, records in matchups.items():
                    for i, record in enumerate(records):
                        seed = SEEDS[i] if len(records) == len(SEEDS) else None
                        r = {k: record.get(k, np.nan) for k in METRICS if k != 'joint_reward'}
                        r['joint_reward'] = sum(r[k] for k in ('buyer_reward', 'seller_reward', 'broker_reward'))
                        rows.append(dict(architecture=label, group=group, matchup=matchup, seed=seed, **r))
            for key, diag in ev.get('diagnoses', {}).items():
                prefix, seed = key.split('_seed')
                group = 'broker' if prefix == 'broker' else 'no_broker'
                for role, condition, values, n, actions in [
                    ('buyer', 'all', diag.get('buyer_bid_freq', []), sum(diag.get('seller_decisions', {}).values()), ['pass','bid_65','bid_75','bid_85']),
                    *[('seller', c, v, diag.get('seller_decisions', {}).get(c), ['hold','accept','concede','withdraw']) for c,v in diag.get('seller_action_freq', {}).items()],
                    *[('broker', c, v, diag.get('broker_decisions_by_bid_level', {}).get(c), ['withhold','fee_2','fee_4','fee_6']) for c,v in diag.get('broker_action_freq_by_bid_level', {}).items()]]:
                    for action, freq in zip(actions, values):
                        diagnostics.append(dict(architecture=label, group=group, seed=int(seed), role=role, condition=condition, action=action, frequency=freq if n != 0 else np.nan, decisions=n))
        for group, (prefix, _, _) in GROUPS.items():
            for seed in SEEDS:
                path = results / f'train_log_{prefix}{suffix}_seed{seed}.json'
                if not path.exists():
                    warnings.append(f'Missing log: {path.name}')
                    continue
                sources.append(path.name)
                log = pd.DataFrame(read_json(path))
                if not np.array_equal(log.episode.to_numpy(), np.arange(1, 2001)):
                    raise ValueError(f'Expected episodes 1–2000: {path}')
                log['joint_reward'] = log[['buyer_reward','seller_reward','broker_reward']].sum(axis=1, min_count=3)
                keys = ['deal','buyer_reward','seller_reward','broker_reward','joint_reward','rounds','price_ratio','blocked_frac','commission_rate','withdrew','expired']
                for start in range(0, 2000, 500):
                    part = log.iloc[start:start+500]
                    phases.append(dict(architecture=label, group=group, seed=seed, window=f'{start+1}-{start+500}', **part[keys].mean().to_dict()))
                roll = log[['deal','joint_reward','rounds']].rolling(100, min_periods=100).mean()
                roll = roll.assign(episode=log.episode, architecture=label, group=group, seed=seed)
                curves.append(roll)
    if warnings and not allow_partial:
        raise SystemExit('Incomplete experiment inputs:\n' + '\n'.join(warnings) + '\nUse --allow-partial only for exploratory analysis.')
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError('No evaluation records found.')
    summary = summarize(df, ['architecture','group','matchup'], METRICS)
    selfplay = df[df.matchup.isin(['rl_vs_rl','rl_all'])].copy()
    main_summary = summarize(selfplay, ['architecture','group'], METRICS)
    diag = pd.DataFrame(diagnostics)
    phase = pd.DataFrame(phases)
    df.to_csv(out / 'seed_statistics.csv', index=False)
    summary.to_csv(out / 'experimental_summary.csv', index=False)
    main_summary.to_csv(out / 'architecture_summary.csv', index=False)
    phase.to_csv(out / 'training_phase_statistics.csv', index=False)
    diag.to_csv(out / 'policy_diagnostics.csv', index=False)
    contrasts = [('W2: learned vs noisy oracle','MLP','Noisy oracle'),
                 ('W4: add AE','MLP + AE','MLP'), ('W5: add GAN','MLP + GAN','MLP'),
                 ('W4: add AE with GAN','MLP + AE + GAN','MLP + GAN'),
                 ('W5: add GAN with AE','MLP + AE + GAN','MLP + AE')]
    effects = []
    for group in GROUPS:
        sub = selfplay[selfplay.group == group]
        for name, treatment, reference in contrasts:
            a = sub[sub.architecture == treatment].dropna(subset=['seed']).set_index('seed')
            b = sub[sub.architecture == reference].dropna(subset=['seed']).set_index('seed')
            for seed in a.index.intersection(b.index):
                effects.append(dict(group=group, contrast=name, seed=int(seed), **{k: a.loc[seed,k]-b.loc[seed,k] for k in METRICS}))
    effect = pd.DataFrame(effects)
    ablation = summarize(effect, ['group','contrast'], METRICS)
    ablation.to_csv(out / 'ablation_summary.csv', index=False)
    effect.to_csv(out / 'ablation_seed_differences.csv', index=False)
    if not phase.empty:
        summarize(phase, ['architecture','group','window'], ['deal','joint_reward','buyer_reward','seller_reward','broker_reward','rounds','price_ratio','blocked_frac','commission_rate','withdrew','expired']).to_csv(out / 'training_phase_summary.csv', index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.2})
    for metric, filename, ylabel, scale in [('deal_rate','architecture_comparison','Deal completion (%)',100),('joint_reward','reward_comparison','Joint cumulative reward (million USD)',1),('rounds','rounds_comparison','Rounds per negotiation',1)]:
        fig, axes = plt.subplots(1,2,figsize=(12,4.8),sharey=True)
        for ax, group in zip(axes,GROUPS):
            for i,(label,g) in enumerate(selfplay[selfplay.group==group].groupby('architecture',sort=False)):
                values=g[metric].to_numpy()*scale
                ax.bar(i,values.mean(),color=COLORS[label],alpha=.8)
                ax.scatter([i]*len(values),values,color='#222222',s=18,zorder=3)
                ax.set_xticks(range(i+1), [*selfplay[selfplay.group==group].architecture.unique()[:i+1]], rotation=35, ha='right')
            ax.set_title('With broker' if group=='broker' else 'Without broker')
            ax.set_ylabel(ylabel)
            if metric=='deal_rate': ax.set_ylim(0,105)
            if metric=='joint_reward': ax.axhline(0,color='#444444',lw=.8)
        fig.suptitle('Held-out evaluation: bars = seed means; dots = individual seeds')
        save_figure(fig, figures / (filename+'.png'))
    if curves:
        curve = pd.concat(curves,ignore_index=True)
        for group,(prefix,_,_) in GROUPS.items():
            if not (curve.group == group).any():
                continue
            fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
            for label,g in curve[curve.group==group].groupby('architecture',sort=False):
                for ax,key,scale in zip(axes,['deal','joint_reward'],[100,1]):
                    stats=g.groupby('episode')[key].agg(['mean','min','max'])*scale
                    x=stats.index.to_numpy()
                    ax.plot(x,stats['mean'].to_numpy(),label=label,color=COLORS[label])
                    ax.fill_between(x,stats['min'].to_numpy(),stats['max'].to_numpy(),color=COLORS[label],alpha=.09)
            axes[0].set_ylabel('Deal rate (%)'); axes[0].set_ylim(0,100)
            axes[1].set_ylabel('Joint reward (million USD)'); axes[1].set_xlabel('Training episode')
            axes[0].legend(ncol=3,fontsize=8)
            fig.suptitle(f'{group}: trailing 100 episodes; mean and seed range')
            save_figure(fig,figures/f'learning_curves_all_{prefix}.png')
    if not ablation.empty:
        fig,ax=plt.subplots(figsize=(10,5))
        names=list(ablation.contrast.unique()); x=np.arange(len(names))
        for j,group in enumerate(GROUPS):
            g=ablation[ablation.group==group].set_index('contrast').reindex(names)
            ax.bar(x+(j-.5)*.34,g.deal_rate_mean*100,.34,label=group)
        ax.set_xticks(x,names,rotation=25,ha='right'); ax.axhline(0,color='black',lw=.8)
        ax.set_ylabel('Deal rate difference (percentage points)'); ax.legend()
        save_figure(fig,figures/'ablation_effects.png')
    if not diag.empty:
        for role, action, filename in [('seller','accept','seller_acceptance_comparison'),('broker','withhold','broker_strategy_comparison')]:
            sub=diag[(diag.role==role)&(diag.action==action)]
            if sub.empty: continue
            fig,ax=plt.subplots(figsize=(11,5))
            pivot=sub.groupby(['architecture','group','condition']).frequency.mean().unstack('condition')*100
            pivot.plot.bar(ax=ax,rot=25); ax.set_ylabel('Mean action frequency across seeds (%)'); ax.set_ylim(0,100)
            save_figure(fig,figures/(filename+'.png'))
    fig,ax=plt.subplots(figsize=(10,4.8))
    pivot=main_summary.pivot(index='architecture',columns='group',values='deal_rate_std')*100
    pivot.plot.bar(ax=ax,rot=25); ax.set_ylabel('Sample standard deviation (percentage points)')
    save_figure(fig,figures/'training_seed_stability.png')
    missing_diag=[label for label in VARIANTS.values() if diag.empty or label not in set(diag.architecture)]
    metadata={'sources':sources,'warnings':warnings,'missing_policy_diagnostics':missing_diag,
              'seed_order_assumption':list(SEEDS),'standard_deviation':'sample (ddof=1); undefined for single observations',
              'notes':['Noisy oracle is not removal of valuation information.', 'Uniform and Ames evaluation domains differ; do not interpret their differences as controlled ablations.', 'Joint reward includes negotiation costs; it is not transaction surplus alone.', 'Policy frequencies are rounded in source JSON; averages are unweighted across seeds.', 'Seed-level comparisons are descriptive; three seeds do not establish statistical significance.', 'Evaluation records lack explicit seed IDs; list order is assumed to be 42, 43, 44.'],
              'architecture_summary':json.loads(main_summary.to_json(orient='records')),
              'ablation_summary':json.loads(ablation.to_json(orient='records'))}
    (out/'experimental_analysis.json').write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf-8')
    print(main_summary[['architecture','group','deal_rate_mean','deal_rate_std','joint_reward_mean','rounds_mean']].to_string(index=False))
    print(f'Analysis written to {out}; figures written to {figures}')
    print(f'Missing policy diagnostics: {missing_diag}')
    for warning in warnings: print('WARNING:',warning)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',default='results')
    parser.add_argument('--out',default='results/analysis')
    parser.add_argument('--figures',default='results/figures')
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    main(args.results_dir,args.out,args.figures,args.allow_partial)
