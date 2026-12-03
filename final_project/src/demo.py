"""Read-only visual demonstration of trained negotiation policies.
Run from final_project: python -m src.demo --broker
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

BUYER = ('Pass', 'Bid 65%', 'Bid 75%', 'Bid 85%')
BROKER = ('Withhold', 'Forward: 2%', 'Forward: 4%', 'Forward: 6%')
SELLER = ('Hold', 'Accept', 'Concede', 'Withdraw')


def trace(env, agents, seed):
    obs, _ = env.reset(seed=seed)
    initial = dict(value=float(env.true_value), listing=float(env.listing_price),
                   reservation=float(env.reservation_price), estimate=float(env.buyer_value_estimate),
                   compliance=float(env.compliance_score(env.current_property)),
                   threshold=float(env.config.compliance_threshold))
    rows, total = [], np.zeros(3)
    for i in range(env.config.max_steps_per_episode):
        listing = float(env.listing_price)
        b = agents['buyer'].act(obs, greedy=True)
        nxt = env.step_buyer(b)
        k = None
        if env.use_broker:
            k = agents['broker'].act(nxt, greedy=True)
            nxt = env.step_broker(k)
        s = agents['seller'].act(nxt, greedy=True)
        commission = float(env.commission_rate)
        obs, reward, terminated, truncated, info = env.step_seller(s)
        total += np.asarray(reward)
        rows.append(dict(round=i+1, listing=listing, next_listing=float(env.listing_price),
                         buyer=BUYER[b], broker=BROKER[k] if k is not None else 'Not present',
                         seller=SELLER[s], offered=float(info['offered_bid']),
                         forwarded=float(info['bid']), commission=commission,
                         blocked=bool(info['blocked']), reward=total.copy(),
                         deal=bool(info['deal']), price=float(info['price']),
                         fee=float(info['fee']), remediation=float(info.get('remediation',0)),
                         outcome='Agreement' if info['deal'] else 'Withdrawal' if info['withdrew'] else 'Deadline reached' if info['expired'] else 'Negotiating'))
        if terminated or truncated:
            return initial, rows
    raise RuntimeError('Episode did not terminate within configured horizon')


def show(env, agents, scenario, architecture, training_seed):
    state = {'seed': scenario, 'index': 0}
    initial, rows = trace(env, agents, scenario)
    fig = plt.figure(figsize=(13, 7), facecolor='#f3f5f8')
    try: fig.canvas.manager.set_window_title('Medical real estate | Agent demonstration')
    except AttributeError: pass
    ax = fig.add_axes([.07,.20,.56,.51]); panel = fig.add_axes([.67,.18,.30,.59]); panel.axis('off')
    header = fig.text(.07,.94,'MEDICAL REAL ESTATE  /  POLICY DEMONSTRATION',fontsize=18,weight='bold',color='#17334d')
    subtitle = fig.text(.07,.89,'',fontsize=11,color='#475569')
    summary = fig.text(.07,.81,'',fontsize=11,color='#17334d',linespacing=1.5)
    footer = fig.text(.07,.035,'Simulator-only values and compliance proxies | Frozen greedy policies | Rewards in million USD',fontsize=9,color='#475569')
    def draw():
        ax.clear(); panel.clear(); panel.axis('off')
        n=state['index']; r=rows[n]; visible=rows[:n+1]; x=[v['round'] for v in visible]
        subtitle.set_text(f'{architecture} | Training seed {training_seed} | Test scenario {state["seed"]} | Round {n+1} of {len(rows)}')
        summary.set_text(f'Simulated value ${initial["value"]:,.0f}     Initial listing ${initial["listing"]:,.0f}\nCompliance {initial["compliance"]:.2f} / threshold {initial["threshold"]:.2f}     Buyer estimate ${initial["estimate"]:,.0f}')
        ax.plot(x,[v['listing'] for v in visible],'-o',label='Listing',color='#17334d')
        ax.plot(x,[v['offered'] for v in visible],'-o',label='Buyer offer',color='#1976b8')
        ax.plot(x,[v['forwarded'] for v in visible],'--s',label='Forwarded bid',color='#079669')
        ax.axhline(initial['reservation'],ls=':',color='#a45a14',label='Seller reservation')
        ax.set(xlabel='Negotiation round',ylabel='Price (USD)',xlim=(.5,max(2,len(rows))+.5),ylim=(0,max(initial['listing'],initial['value'])*1.15))
        ax.ticklabel_format(axis='y',style='plain'); ax.grid(alpha=.18); ax.legend(fontsize=9,loc='lower right'); ax.set_xticks(range(1,len(rows)+1))
        panel.text(0,1,'CURRENT DECISIONS',weight='bold',fontsize=12,va='top',color='#17334d')
        panel.text(0,.90,f'Buyer: {r["buyer"]}\nBroker: {r["broker"]}\nSeller: {r["seller"]}\nOffer: ${r["offered"]:,.0f}\nForwarded: ${r["forwarded"]:,.0f}\nApplied commission: {r["commission"]:.0%}',va='top',fontsize=11,linespacing=1.5)
        panel.text(0,.51,r['outcome'].upper(),weight='bold',fontsize=14,color='#087950' if r['deal'] else '#17334d')
        panel.text(0,.45,f'Deal price: ${r["price"]:,.0f}\nFee: ${r["fee"]:,.0f}\nRemediation: ${r["remediation"]:,.0f}',va='top',fontsize=10,linespacing=1.4)
        panel.text(0,.24,'CUMULATIVE REWARDS',weight='bold',fontsize=11)
        panel.text(0,.19,'\n'.join(f'{role}: {value:+.4f}' for role,value in zip(('Buyer','Seller','Broker'),r['reward']))+f'\nJoint: {sum(r["reward"]):+.4f}',va='top',fontsize=10,linespacing=1.3)
        fig.canvas.draw_idle()
    def advance(event):
        state['index']=min(state['index']+1,len(rows)-1); draw()
    def back(event):
        state['index']=max(0,state['index']-1); draw()
    def new(event):
        nonlocal initial, rows
        state['seed']+=1; state['index']=0; initial,rows=trace(env,agents,state['seed']); draw()
    buttons=[]
    for x,label,callback in [( .07,'Previous round',back),(.25,'Next round',advance),(.43,'Next scenario',new)]:
        button=Button(fig.add_axes([x,.085,.16,.055]),label); button.on_clicked(callback); buttons.append(button)
    draw(); plt.show()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--broker',action='store_true'); p.add_argument('--combined',action='store_true')
    p.add_argument('--seed',type=int,default=42,choices=[42,43,44]); p.add_argument('--scenario',type=int,default=1000000)
    p.add_argument('--pool',default='data/property_pool.npz'); p.add_argument('--text',action='store_true',help='Print trace instead of opening a window')
    a=p.parse_args()
    from src.utils.config import CONFIG
    from src.train import with_overrides
    from src.environment.market_env import MedicalMarketEnv
    from src.evaluate import load_rl_agents
    if not Path(a.pool).is_file(): p.error('Property pool not found; run from final_project')
    cfg=with_overrides(CONFIG,pool_path=a.pool,pool_split='test',use_mlp_estimate=True,use_broker=a.broker,use_latent=a.combined,use_synth=a.combined)
    env=MedicalMarketEnv(cfg); agents=load_rl_agents(cfg,env.obs_dim,a.seed)
    for ag in agents.values(): ag.q_net.eval()
    if a.text:
        initial, rows=trace(env,agents,a.scenario); print(initial)
        for row in rows: print(row)
    else: show(env,agents,a.scenario,'MLP + AE + GAN' if a.combined else 'MLP',a.seed)

if __name__=='__main__': main()
