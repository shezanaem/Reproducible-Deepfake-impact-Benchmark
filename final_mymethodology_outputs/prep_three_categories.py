"""Data for final_three_categories.ipynb, using the splits of the paper / its released code."""
import os, json, glob, random, argparse
import multiprocessing as mp
import cv2, numpy as np, pandas as pd
import smi_preprocess as sp                      # face alignment + frame reader of the SMI notebook

def manifest(root, here, n_aig, n_dfdc):
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]; rows = []
    # FF++ : OFFICIAL split files (720/140/140 identities)
    split = {i: s for s in ('train', 'val', 'test') for pair in json.load(open(f'{here}/ffpp_official_splits/{s}.json')) for i in pair}
    for m in ['original', 'Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']:
        for p in sorted(glob.glob(f'{root}/ff_c23/FaceForensics++_C23/{m}/*.mp4')): rows.append(('FF++', m, int(m != 'original'), split[stem(p).split('_')[0]], p))
    # Celeb-DF-v2 : official test list, everything else = train (the released code uses val = test)
    cd = f'{root}/celeb_df_v2'; test = {l.split()[1] for l in open(f'{cd}/List_of_testing_videos.txt') if l.strip()}
    for d, y in [('Celeb-real', 0), ('YouTube-real', 0), ('Celeb-synthesis', 1)]:
        for p in sorted(glob.glob(f'{cd}/{d}/*.mp4')): rows.append(('Celeb-DF', d, y, 'test' if f'{d}/{os.path.basename(p)}' in test else 'train', p))
    # DFDC : cross-domain test only, same 1200 balanced videos as in the SMI notebook
    old = sp.build_manifest(root, 1024, 700, n_dfdc); old = old[(old.dataset == 'DFDC') & (old.split == 'test')]
    rows += [('DFDC', r.method, r.label, 'test', r.path) for r in old.itertuples()]
    # AI-generated : real + ZeroScope 70/15/15 as in the released code; SEINE and OpenSora = unseen test generators
    g = f'{root}/GenVideo-100K'
    for d, y in [('Real', 0), ('ZeroScope', 1), ('SEINE', 1), ('OpenSora', 1)]:
        v = sorted(p for p in glob.glob(f'{g}/{d}/**/*.mp4', recursive=True) if not os.path.basename(p).startswith('._')); random.Random(42).shuffle(v)
        v = v[:n_aig if d in ('Real', 'ZeroScope') else int(n_aig * .25)]; a, b = int(len(v) * .7), int(len(v) * .7) + int(len(v) * .15)
        for i, p in enumerate(v): rows.append(('AIG', d, y, 'test' if d in ('SEINE', 'OpenSora') else 'train' if i < a else 'val' if i < b else 'test', p))
    df = pd.DataFrame(rows, columns=['dataset', 'method', 'label', 'split', 'path'])
    df.insert(0, 'vid', [f'{d}__{m}__{stem(p)}'.replace(' ', '_') for d, m, p in zip(df.dataset, df.method, df.path)])
    return df.drop_duplicates('vid')

def aig(a):
    """uniform frames, centre crop + resize to 256 (as preprocess_aig.py)"""
    vid, path, out, n = a; od = f'{out}/{vid}'; mf = f'{od}/meta.json'
    if os.path.exists(mf): return json.load(open(mf))
    os.makedirs(od, exist_ok=True); cap = cv2.VideoCapture(path); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    m = dict(vid=vid, n=0, duration=total / fps if fps > 0 else np.nan, width=int(cap.get(3)), height=int(cap.get(4)), error=''); pos = 0
    for i in np.unique(np.linspace(0, max(total - 1, 0), n, dtype=int)):
        while pos < i and cap.grab(): pos += 1
        ok, f = cap.read(); pos += 1
        if not ok: break
        h, w = f.shape[:2]; s = 256 / min(h, w); f = cv2.resize(f, (max(256, round(w * s)), max(256, round(h * s)))); h, w = f.shape[:2]
        cv2.imwrite(f'{od}/{m["n"]:02d}.jpg', f[(h - 256) // 2:(h - 256) // 2 + 256, (w - 256) // 2:(w - 256) // 2 + 256], [cv2.IMWRITE_JPEG_QUALITY, 95]); m['n'] += 1
    json.dump(m, open(mf, 'w')); return m
def job(a): return aig(a) if '__' in a[0] and a[0].startswith('AIG__') else sp.work(a)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k, d in dict(repo='', out='', frames=10, workers=12, n_aig=3000, n_dfdc=600, only='').items(): p.add_argument('--' + k, default=d, type=type(d))
    a = p.parse_args(); here = os.path.dirname(os.path.abspath(__file__)); df = manifest(f'{a.repo}/datasets', here, a.n_aig, a.n_dfdc)
    if a.only: df = df[df.dataset.isin(a.only.split(','))]
    jobs = [(v, q, f'{a.out}/faces', a.frames) for v, q in zip(df.vid, df.path)]; random.Random(0).shuffle(jobs); res = []
    with mp.get_context('spawn').Pool(a.workers, sp.init, (a.repo,)) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            res.append(r)
            if (i + 1) % 2000 == 0: print(f'{i+1}/{len(jobs)}', flush=True)
    df = df.merge(pd.DataFrame(res), on='vid'); df['error'] = df.error.fillna('')
    if not a.only: df.to_csv(f'{a.out}/manifest3.csv', index=False)
    print(df.groupby(['dataset', 'split', 'label']).agg(videos=('vid', 'size'), no_frames=('n', lambda s: int((s == 0).sum())), errors=('error', lambda s: int((s != '').sum()))))
