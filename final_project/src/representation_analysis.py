"""Read-only analysis of W2, W4 and the Ames W5 property pool.

Run from final_project: python -m src.representation_analysis
All price metrics use unscaled Ames SalePrice dollars. Synthetic targets are
 generated labels, not observed sales. No model training is performed.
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
import torch
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


def price_metrics(y, pred):
    err = pred - y
    return dict(mae=float(np.mean(abs(err))), rmse=float(np.sqrt(np.mean(err**2))),
                mape_pct=float(100*np.mean(abs(err)/y)), r2=float(r2_score(y, pred)),
                bias=float(err.mean()), relative_error_std=float(np.std(err/y)))


def corr_matrix(x):
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(axis=0)
    norm = np.linalg.norm(centered, axis=0)
    z = centered / np.where(norm > 1e-12, norm, 1.)
    return z.T @ z


def fidelity(ref, sample, names, space, comparison):
    """Distances in reference-standardized units; exclude constant reference columns."""
    ref, sample = np.asarray(ref, float), np.asarray(sample, float)
    scale = ref.std(axis=0)
    active = scale > 1e-8
    if not active.any():
        raise ValueError(f'No varying reference columns in {space}')
    a = (ref[:, active]-ref[:, active].mean(0))/scale[active]
    b = (sample[:, active]-ref[:, active].mean(0))/scale[active]
    distances = np.array([wasserstein_distance(x,y) for x,y in zip(a.T,b.T)])
    ca, cb = corr_matrix(a), corr_matrix(b)
    off = ~np.eye(len(ca), dtype=bool)
    constant_shift = np.mean(abs(sample[:, ~active]-ref[0, ~active]), axis=0) if (~active).any() else []
    result = dict(space=space, comparison=comparison, reference_rows=len(ref), sample_rows=len(sample),
                  active_dimensions=int(active.sum()), constant_reference_dimensions=int((~active).sum()),
                  mean_standardized_wasserstein=float(distances.mean()),
                  mean_absolute_correlation_error=float(np.mean(abs(ca[off]-cb[off]))) if off.any() else None,
                  constant_reference_columns_changed=int(np.sum(np.asarray(constant_shift)>1e-6)),
                  diversity_ratio=float(np.sqrt(np.var(b, axis=0).sum()/np.var(a, axis=0).sum())))
    rows = [dict(space=space, comparison=comparison, feature=str(n), standardized_wasserstein=float(v))
            for n,v in zip(np.asarray(names)[active],distances)]
    return result, rows


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main(a):
    from src.models import price_model as pm, autoencoder as ae
    from src.models.common import load_partitions
    out, figures = Path(a.out), Path(a.figures)
    out.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)
    with np.load(a.pool, allow_pickle=False) as archive:
        d = dict(archive)
    X, y, z = d['X'], d['price'].astype(float), d['latent']
    split = d['split'].astype(str)
    names = d['feature_names'].astype(str)
    env_names = d['env_feature_names'].astype(str)
    assert len(X)==len(y)==len(z)==len(split)
    assert np.all(y>0) and all(np.isfinite(d[k]).all() for k in ('X','price','latent','features','mlp_estimate','compliance'))
    for s in ('val','test','synth'):
        if not (split==s).any(): raise ValueError(f'Missing pool partition: {s}')
    mlp, mm = pm.load_price_model(a.mlp)
    auto, am = ae.load(a.ae)
    prep, _, (Xt, _, yt), _ = load_partitions(a.csv, a.splits)
    if list(map(str, prep.feature_names)) != list(names) or list(map(str, mm['feature_names'])) != list(names):
        raise ValueError('Feature schema mismatch between pool, preprocessing and MLP')
    assert X.shape[1]==mm['input_dim']==am['input_dim'] and z.shape[1]==am['latent_dim']
    pred = pm.predict_dollars(mlp, mm, X).astype(float)
    codes = ae.encode(auto, am, X)
    if not np.allclose(pred, d['mlp_estimate'], rtol=1e-4, atol=.1):
        raise ValueError('Stored MLP estimates do not match checkpoint')
    if not np.allclose(codes, z, rtol=1e-4, atol=1e-4):
        raise ValueError('Stored latent codes do not match checkpoint')
    zt = ae.encode(auto, am, Xt)
    standardized = ((X-am['input_mean'])/am['input_scale']).astype(np.float32)
    with torch.no_grad():
        reconstructed = auto(torch.from_numpy(standardized)).numpy()
    price_rows, ae_rows, oracle_rows = [], [], []
    rng = np.random.default_rng(a.seed)
    for s in ('val','test','synth'):
        m = split==s
        price_rows.append(dict(split=s, estimator='MLP', n=int(m.sum()), **price_metrics(y[m],pred[m])))
        x, r = standardized[m], reconstructed[m]
        per_row = np.mean((r-x)**2, axis=1)
        pearson = np.corrcoef(x.ravel(),r.ravel())[0,1]
        ae_rows.append(dict(split=s,n=int(m.sum()),mse=float(per_row.mean()),mae=float(np.mean(abs(r-x))),
                            flattened_pearson=float(pearson), median_row_mse=float(np.median(per_row)),
                            p95_row_mse=float(np.percentile(per_row,95))))
        if s!='synth':
            # Independent Monte Carlo reference, not a replay of the RL evaluator.
            for trial in range(a.oracle_trials):
                oracle = y[m]*(1+rng.normal(0,a.oracle_noise,int(m.sum())))
                oracle_rows.append(dict(split=s,trial=trial,**price_metrics(y[m],oracle)))
    oracle_df = pd.DataFrame(oracle_rows)
    oracle_stats = oracle_df.groupby('split').agg({k:['mean','std'] for k in price_metrics(y,pred)} )
    oracle_stats.columns = ['_'.join(c) for c in oracle_stats.columns]
    oracle_stats.reset_index().to_csv(out/'oracle_metrics.csv',index=False)
    pd.DataFrame(price_rows).to_csv(out/'mlp_metrics.csv',index=False)
    pd.DataFrame(ae_rows).to_csv(out/'autoencoder_metrics.csv',index=False)
    # PCA fitted only on real training codes, not validation/test/synthetic rows.
    pca = PCA(n_components=min(zt.shape)).fit(zt)
    coords = pca.transform(z)
    pd.DataFrame({'component':np.arange(1,len(pca.explained_variance_ratio_)+1),
                  'explained_variance_ratio':pca.explained_variance_ratio_}).to_csv(out/'latent_pca_variance.csv',index=False)
    associations=[]
    for s in ('val','test','synth'):
        m=split==s
        targets=np.column_stack([np.log1p(y[m]),d['compliance'][m],d['features'][m]])
        cc=corr_matrix(np.column_stack([z[m],targets]))[:z.shape[1],z.shape[1]:]
        for j in range(z.shape[1]):
            for k,name in enumerate(['log_price','compliance_score',*env_names]):
                associations.append(dict(split=s,latent_dimension=j,target=name,pearson=float(cc[j,k])))
    pd.DataFrame(associations).to_csv(out/'latent_associations.csv',index=False)
    syn=split=='synth'; test=split=='test'; val=split=='val'
    fidelity_rows, feature_rows=[],[]
    spaces=[('preprocessed',np.column_stack([Xt,np.log1p(yt)]),np.column_stack([X,np.log1p(y)]),[*names,'log_price']),
            ('latent',zt,z,[f'z{i}' for i in range(z.shape[1])])]
    for space, ref, values, columns in spaces:
        for s in ('val','test','synth'):
            result,rows=fidelity(ref,values[split==s],columns,space,f'train_vs_{s}')
            fidelity_rows.append(result);feature_rows.extend(rows)
    for space,values,columns in [('environment',d['features'],env_names),('price',np.log1p(y)[:,None],['log_price'])]:
        for s in ('test','synth'):
            result,rows=fidelity(values[val],values[split==s],columns,space,f'val_vs_{s}')
            fidelity_rows.append(result);feature_rows.extend(rows)
    pd.DataFrame(fidelity_rows).to_csv(out/'gan_fidelity.csv',index=False)
    pd.DataFrame(feature_rows).to_csv(out/'gan_feature_distances.csv',index=False)
    distribution=[]
    for s in ('val','test','synth'):
        m=split==s
        distribution.append(dict(split=s,n=int(m.sum()),price_median=float(np.median(y[m])),
                                 compliance_mean=float(d['compliance'][m].mean()),
                                 below_compliance_threshold=float(np.mean(d['compliance'][m]<.7)),
                                 latent_rms=float(np.sqrt(np.mean(z[m]**2)))))
    pd.DataFrame(distribution).to_csv(out/'property_distribution.csv',index=False)
    # Check categorical plausibility: individually binary training columns only.
    binary=np.all(np.isclose(Xt,0)|np.isclose(Xt,1),axis=0)&(Xt.std(0)>0)
    fractional=float(np.mean(~(np.isclose(X[syn][:,binary],0,atol=1e-3)|np.isclose(X[syn][:,binary],1,atol=1e-3)))) if binary.any() else None
    gan=torch.load(a.gan,map_location='cpu',weights_only=False)
    hist=gan['history']
    pd.DataFrame(hist).to_csv(out/'ames_gan_training_history.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2})
    fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(y[test],pred[test],s=12,alpha=.5)
    lo=min(y[test].min(),pred[test].min());hi=max(y[test].max(),pred[test].max());ax.plot([lo,hi],[lo,hi],'k--',lw=1)
    ax.set(xlabel='Observed Ames sale price (USD)',ylabel='MLP prediction (USD)',title='W2 — Held-out price estimation');save(fig,figures/'representation_mlp_prediction.png')
    fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(pred[test],pred[test]-y[test],s=12,alpha=.5);ax.axhline(0,color='black',ls='--');ax.set(xlabel='Predicted price (USD)',ylabel='Prediction error (USD)',title='W2 — Held-out residuals');save(fig,figures/'representation_mlp_residuals.png')
    fig,ax=plt.subplots(figsize=(6,4));ax.bar(['Validation','Test','Synthetic'],[r['mse'] for r in ae_rows]);ax.set(ylabel='MSE (standardized features)',title='W4 — Reconstruction error');save(fig,figures/'representation_ae_reconstruction.png')
    fig,ax=plt.subplots(figsize=(7,5));
    for s in ('synth','val','test'):
        m=split==s;ax.scatter(coords[m,0],coords[m,1],s=10,alpha=.35,label=s.capitalize())
    ax.legend();ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',title='W4 — Latent space (training-fitted PCA)');save(fig,figures/'representation_latent_pca.png')
    fig,ax=plt.subplots(figsize=(6,4));ax.plot(np.arange(1,len(pca.explained_variance_ratio_)+1),np.cumsum(pca.explained_variance_ratio_));ax.set(xlabel='Principal components',ylabel='Cumulative explained variance',title='W4 — Latent variance');save(fig,figures/'representation_latent_variance.png')
    fig,ax=plt.subplots(figsize=(7,4));
    for s in ('val','test','synth'): ax.hist(np.log1p(y[split==s]),bins=25,density=True,histtype='step',lw=1.7,label=s.capitalize())
    ax.legend();ax.set(xlabel='log(1 + Ames price)',ylabel='Density',title='W5 — Price distribution');save(fig,figures/'representation_gan_price.png')
    fig,ax=plt.subplots(figsize=(7,4));
    for s in ('val','test','synth'): ax.hist(d['compliance'][split==s],bins=np.linspace(0,1,21),density=True,histtype='step',lw=1.7,label=s.capitalize())
    ax.axvline(.7,color='black',ls='--',label='Simulated threshold');ax.legend();ax.set(xlabel='Simulated compliance score',ylabel='Density',title='W5 — Compliance distribution');save(fig,figures/'representation_gan_compliance.png')
    for key,label in [('wasserstein_distance','Critic score gap'),('gp','Gradient penalty')]:
        fig,ax=plt.subplots(figsize=(6,4));ax.plot(hist['epoch'],hist[key]);ax.set(xlabel='Epoch',ylabel=label,title=f'W5 — {label}');save(fig,figures/f'representation_gan_{key}.png')
    summary=dict(mlp=price_rows,autoencoder=ae_rows,oracle_noise=a.oracle_noise,oracle_trials=a.oracle_trials,
                 oracle=oracle_stats.reset_index().to_dict('records'),gan_fidelity=fidelity_rows,distribution=distribution,
                 latent_dim=int(z.shape[1]),input_dim=int(X.shape[1]),pca_first_two_variance=float(pca.explained_variance_ratio_[:2].sum()),
                 binary_training_columns=int(binary.sum()),synthetic_fractional_binary_cells=fractional,
                 mlp_best_epoch=int(mm['best_epoch']),ae_best_epoch=int(am['best_epoch']),
                 notes=['No retraining; stored predictions and codes checked against checkpoints.',
                        'Oracle is an independent Monte Carlo noisy-value reference, not the exact RL evaluation draws.',
                        'Synthetic price labels and compliance are simulated; fidelity does not establish clinical validity.',
                        'Flattened Pearson correlation is over all standardized reconstruction cells.',
                        'Correlation errors exclude constant reference columns; constant-column shifts are separately counted.'])
    (out/'representation_analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print('\nMLP metrics\n',pd.DataFrame(price_rows).to_string(index=False))
    print('\nNoisy oracle (Monte Carlo mean)\n',oracle_stats[[c for c in oracle_stats if c.endswith('_mean')]].to_string())
    print('\nAutoencoder metrics\n',pd.DataFrame(ae_rows).to_string(index=False))
    print('\nGAN fidelity\n',pd.DataFrame(fidelity_rows)[['space','comparison','mean_standardized_wasserstein','mean_absolute_correlation_error','diversity_ratio']].to_string(index=False))
    print(f'PCA first two components: {summary["pca_first_two_variance"]:.2%}; fractional synthetic binary cells: {fractional}')
    print(f'Analysis written to {out}; figures written to {figures}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key,value in [('csv','data/raw/AmesHousing.csv'),('splits','data/splits.json'),('pool','data/property_pool.npz'),('mlp','results/checkpoints/price_mlp.pt'),('ae','results/checkpoints/autoencoder.pt'),('gan','results/checkpoints/wgan_gp.pt'),('out','results/analysis/representation'),('figures','results/figures')]:
        parser.add_argument('--'+key,default=value)
    parser.add_argument('--oracle-noise',type=float,default=.10)
    parser.add_argument('--oracle-trials',type=int,default=100)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.oracle_noise<0 or args.oracle_trials<2: parser.error('Require nonnegative noise and at least two trials')
    main(args)
