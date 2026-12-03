"""Reproduce the main analysis using saved artifacts, without training models."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VARIANTS = [('', []), ('_ames', []), ('_ames_nomlp', ['--no-mlp']),
            ('_ames_ae', ['--ae']), ('_ames_synth', ['--synth']),
            ('_ames_ae_synth', ['--ae', '--synth'])]

def run(module, *args):
    cmd = [sys.executable, '-m', module, *map(str, args)]
    print('+', subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def require(path):
    if not path.is_file():
        raise SystemExit(f'Missing required artifact: {path}. See README.md.')

def restore_pool(pool, csv, splits, checkpoints):
    """Rebuild the missing pool with saved MLP, AE and WGAN-GP weights."""
    import tempfile
    import numpy as np
    import torch
    from sklearn.linear_model import Ridge
    from src.data.build_property_pool import raw_env_features, to_unit_range, ENV_FEATURES
    from src.models.common import load_partitions
    from src.models import price_model as pm, autoencoder as ae
    from src.models.gan import TabularGenerator

    if pool.exists():
        raise SystemExit('Refusing to overwrite the existing property pool.')
    for path in (csv, splits, *(checkpoints / name for name in ('price_mlp.pt','autoencoder.pt','wgan_gp.pt'))):
        require(path)
    prep, train_df, (Xtr, _, ytr_raw), _ = load_partitions(csv, splits)
    mlp, mm = pm.load_price_model(checkpoints / 'price_mlp.pt')
    encoder, em = ae.load(checkpoints / 'autoencoder.pt')
    ck = torch.load(checkpoints / 'wgan_gp.pt', map_location='cpu', weights_only=False)
    gen = TabularGenerator(ck['latent_dim'], ck['output_dim'])
    gen.load_state_dict(ck['generator']); gen.eval()
    with tempfile.TemporaryDirectory(dir=pool.parent) as folder:
        tmp = Path(folder) / 'pool.npz'
        run('src.data.build_property_pool','--csv',csv,'--splits',splits,'--out',tmp)
        with np.load(tmp, allow_pickle=False) as archive:
            d = dict(archive)
        if list(d['feature_names']) != list(mm['feature_names']) or list(d['feature_names']) != list(prep.feature_names):
            raise ValueError('Feature schema mismatch.')
        if d['X'].shape[1] != em['input_dim'] or ck['output_dim'] != d['X'].shape[1]+1:
            raise ValueError('Checkpoint input dimensions do not match the pool.')
        d['mlp_estimate'] = pm.predict_dollars(mlp, mm, d['X']).astype(np.float64)
        d['latent'] = ae.encode(encoder, em, d['X'])
        rng = torch.Generator().manual_seed(43)
        with torch.no_grad():
            fake = gen(torch.randn(2000, ck['latent_dim'], generator=rng)).numpy()
        raw = (fake - ck['scaler_min']) / ck['scaler_scale']
        X_syn = raw[:, :-1].astype(np.float32)
        price = np.clip(np.expm1(np.clip(raw[:, -1], 0., 15.)), ytr_raw.min(), ytr_raw.max())
        raw_train = raw_env_features(train_df, train_df)
        mask = ~((train_df['Gr Liv Area'] > 4000) & (train_df['SalePrice'] < 300000)).to_numpy()
        f_train = to_unit_range(raw_train, raw_train)
        ci = ENV_FEATURES.index('compliance')
        f_train[:,ci] = 2*raw_train[:,ci]-1
        feats = np.clip(Ridge(alpha=1.).fit(Xtr, f_train[mask]).predict(X_syn), -1., 1.).astype(np.float32)
        extra = {'features':feats, 'compliance':(feats[:,ci]+1)/2, 'price':price,
                 'X':X_syn, 'split':np.array(['synth']*2000), 'ames_row':np.full(2000,-1),
                 'mlp_estimate':pm.predict_dollars(mlp, mm, X_syn), 'latent':ae.encode(encoder, em, X_syn)}
        for key, values in extra.items():
            d[key] = np.concatenate([d[key], values if key=='split' else values.astype(d[key].dtype)])
        if d['X'].shape != (2880,260) or d['latent'].shape != (2880,64):
            raise ValueError('Unexpected reconstructed pool dimensions.')
        for key in ('X','latent','price','mlp_estimate','features','compliance'):
            if not np.isfinite(d[key]).all():
                raise ValueError(f'Non-finite reconstructed values: {key}')
        if (d['price']<=0).any() or (d['mlp_estimate']<=0).any():
            raise ValueError('Nonpositive price or estimate.')
        np.savez_compressed(tmp, **d)
        tmp.rename(pool)
    print(f'Restored missing pool: {pool}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore-pool', action='store_true', help='Rebuild a missing pool from saved checkpoints and the original CSV.')
    parser.add_argument('--evaluate', action='store_true', help='Rerun all six held-out evaluations using saved policies.')
    parser.add_argument('--full', action='store_true', help='Also rerun representation, medical and interaction analyses and environment tests.')
    parser.add_argument('--out', type=Path, default=Path('results/reproduction'), help='New output directory; must not already exist.')
    a = parser.parse_args()
    out = (ROOT / a.out).resolve()
    if out.exists():
        parser.error(f'Output directory already exists: {out}. Choose a new --out.')
    results = ROOT / 'results'
    pool = ROOT / 'data/property_pool.npz'
    csv = ROOT / 'data/raw/AmesHousing.csv'
    splits = ROOT / 'data/splits.json'
    checkpoints = sorted((results / 'checkpoints').glob('*.pt'))
    logs = []
    summaries = []
    for suffix, _ in VARIANTS:
        summaries.append(results / f'eval_summary{suffix}.json')
        for group, roles in [('base', ('buyer','seller')), ('broker', ('buyer','seller','broker'))]:
            for seed in (42,43,44):
                logs.append(results / f'train_log_{group}{suffix}_seed{seed}.json')
                if a.evaluate or a.full:
                    for role in roles:
                        require(results / 'checkpoints' / f'{role}_dqn_{group}{suffix}_seed{seed}.pt')
    for path in logs + summaries:
        require(path)
    if a.restore_pool:
        restore_pool(pool, csv, splits, results / 'checkpoints')
    if a.evaluate or a.full:
        require(pool)
    if a.full:
        for path in [csv, splits, *[results / 'checkpoints' / name for name in ('price_mlp.pt','autoencoder.pt','wgan_gp.pt')]]:
            require(path)
    protected = checkpoints + logs + summaries + [p for p in (pool,csv,splits) if p.is_file()]
    before = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    # Isolate regenerated outputs from the published results.
    out.mkdir(parents=True)
    stage = out / 'inputs'; stage.mkdir()
    for path in logs + summaries:
        shutil.copy2(path, stage / path.name)
    if a.evaluate:
        for suffix, flags in VARIANTS:
            extra = ['--pool', str(pool)] if suffix else []
            run('src.evaluate','--seeds',42,43,44,'--episodes',500,'--diagnose','--broker',*extra,*flags,'--output-dir',stage)
    figures = out / 'figures'
    analysis = out / 'analysis'
    run('src.experimental_analysis','--results-dir',stage,'--out',analysis,'--figures',figures)
    if a.full:
        run('src.representation_analysis','--out',analysis/'representation','--figures',figures)
        run('src.medical_analysis','--out',analysis/'medical','--figures',figures)
        run('src.interaction_analysis','--out',analysis/'interaction','--figures',figures)
        run('unittest','discover','-s','tests','-v')
    after = {name: digest(ROOT / name) for name in before}
    if before != after:
        raise RuntimeError('A protected input changed during reproduction.')
    (out / 'manifest.json').write_text(json.dumps({'python':sys.version,'reevaluated':a.evaluate,'extended_analyses':a.full,'input_sha256':before},indent=2)+'\n',encoding='utf-8')
    print(f'Reproduction complete: {out}')
    print('Protected input hashes unchanged.')

if __name__ == '__main__':
    main()
