"""Adds to manifest_paper.csv what the SMI novelty needs (both categories): identity groups and a tuning `pool` that is disjoint from every test video."""
import os, json, glob, random, argparse
import multiprocessing as mp
import numpy as np, pandas as pd
import prep_original_paper as pp, smi_preprocess as sp

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--repo'); a.add_argument('--out'); a.add_argument('--workers', type=int, default=8); a.add_argument('--n_gen', type=int, default=300); a = a.parse_args()
    root = f'{a.repo}/datasets'; M = pd.read_csv(f'{a.out}/manifest_paper.csv'); M['role'] = np.where(M.split == 'test', 'test', '')
    # unseen generators: videos that are NOT in the test sample (same shuffle as prep_original_paper.py, next videos in the list)
    rows = []
    for d in ('SEINE', 'OpenSora', 'SVD', 'pika'):
        v = sorted(p for p in glob.glob(f'{root}/GenVideo-100K/{d}/**/*.mp4', recursive=True) if not os.path.basename(p).startswith('._')); random.Random(42).shuffle(v)
        used = {os.path.basename(p) for p in M[M.method == d].path}
        v = [p for p in v if os.path.basename(p) not in used and os.path.getsize(p) > 0][:a.n_gen]
        rows += [(f'AIG__{d}__{os.path.splitext(os.path.basename(p))[0]}'.replace(' ', '_'), 'AIG', d, 1, 'pool', p) for p in v]
    X = pd.DataFrame(rows, columns=['vid', 'dataset', 'method', 'label', 'split', 'path'])
    with mp.get_context('spawn').Pool(a.workers) as pool: r = pool.map(pp.aig, [(v, p, f'{a.out}/faces32', 32) for v, p in zip(X.vid, X.path)], chunksize=8)
    X = X.merge(pd.DataFrame(r), on='vid'); X['role'] = 'pool'; assert not set(X.vid) & set(M.vid); M = pd.concat([M, X], ignore_index=True)
    # identity groups (used so that bootstrap intervals and samples do not treat videos of one person as independent)
    pair = {i: 'ff_' + min(p) for s in ('train', 'val', 'test') for p in json.load(open(f'{a.out}/ffpp_official_splits/{s}.json')) for i in p}
    orig = {f[:-4]: (v.get('original') or f)[:-4] for js in glob.glob(f'{root}/dfdc_10/*/*/metadata.json') for f, v in json.load(open(js)).items()}
    def group(v, d, m):
        n = v.split('__')[-1]
        if d == 'FF++': return pair[n.split('_')[0]]
        if d == 'DFDC': return 'dfdc_' + orig[n]
        if d == 'Celeb-DF' and m != 'YouTube-real': return 'cdf_' + n.split('_')[0]
        return v
    M['group'] = [group(*x) for x in zip(M.vid, M.dataset, M.method)]
    # pool for the FF++-trained models: Celeb-DF and DFDC training videos; for the AI models: validation videos + the new generator videos
    tg = set(M[M.role == 'test'].group[M.dataset == 'DFDC'])
    for d in ('Celeb-DF', 'DFDC'):
        for y in (0, 1):
            c = M[(M.dataset == d) & (M.label == y) & (M.split == 'train') & (M.n > 0) & ~M.group.isin(tg)]; M.loc[c.sample(min(600, len(c)), random_state=1024).index, 'role'] = 'pool'
    M.loc[(M.dataset == 'AIG') & (M.split == 'val'), 'role'] = 'pool'
    for d, src in (('FF++', None), ('AIG', None)):                       # part of the original training data, so that fine-tuning does not forget it
        for y in (0, 1):
            c = M[(M.dataset == d) & (M.label == y) & (M.split == 'train') & (M.n > 0)]; M.loc[c.sample(min(600, len(c)), random_state=1024).index, 'role'] = 'source'
    M.to_csv(f'{a.out}/manifest_smi.csv.tmp', index=False); os.replace(f'{a.out}/manifest_smi.csv.tmp', f'{a.out}/manifest_smi.csv')
    print(M[M.role != ''].groupby(['dataset', 'role', 'label']).agg(videos=('vid', 'size'), no_frames=('n', lambda s: int((s == 0).sum())), groups=('group', 'nunique')))
    q = M[M.dataset != 'Celeb-DF']; print('groups shared by pool and test (Celeb-DF excluded):', len(set(q[q.role == 'pool'].group) & set(q[q.role == 'test'].group)))
