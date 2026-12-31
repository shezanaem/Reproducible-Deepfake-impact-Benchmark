"""Manifest building + face extraction for final_mymethodology.ipynb.
Re-uses FaceProcessor (alignment template) from the base repo preprocessing/preprocess.py."""
import os, sys, json, glob, random, argparse, logging, warnings
warnings.filterwarnings('ignore', category=FutureWarning)
os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'threads;1')   # one decoder thread per worker
os.environ.setdefault('GLOG_minloglevel', '3'); os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import multiprocessing as mp
import numpy as np, pandas as pd, cv2

def ff_groups(ids):
    """Union-find over the source/target identities so no identity crosses a split."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for v in ids:
        p = v.split('_')
        if len(p) == 2: parent[find(p[0])] = find(p[1])
        else: find(p[0])
    return {v: find(v.split('_')[0]) for v in ids}

def split_groups(groups, fracs, seed):
    g = sorted(set(groups)); random.Random(seed).shuffle(g)
    out, a = {}, 0
    for k, (name, f) in enumerate(fracs):
        b = len(g) if k == len(fracs) - 1 else a + int(round(f * len(g)))
        out.update({x: name for x in g[a:b]}); a = b
    return out

def build_manifest(root, seed, n_celeb, n_dfdc):
    rows = []; rng = random.Random(seed)
    # FaceForensics++ c23 : the four manipulations used by the base paper
    ff = os.path.join(root, 'ff_c23', 'FaceForensics++_C23')
    vids = {m: sorted(glob.glob(f'{ff}/{m}/*.mp4')) for m in ['original', 'Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']}
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    gmap = ff_groups([stem(p) for v in vids.values() for p in v])
    sp = split_groups(gmap.values(), [('train', .72), ('val', .14), ('test', .14)], seed)
    for m, ps in vids.items():
        for p in ps: rows.append(('FF++', m, int(m != 'original'), sp[gmap[stem(p)]], 'ff_' + gmap[stem(p)], p))
    # Celeb-DF-v2 : official test list, remaining videos sampled for the Stage-II pool
    cd = os.path.join(root, 'celeb_df_v2')
    lst = glob.glob(f'{cd}/List_of_testing_videos.txt')
    test = {l.split()[1] for l in open(lst[0]) if l.strip()} if lst else set()
    pool = {0: [], 1: []}
    for d, y in [('Celeb-real', 0), ('YouTube-real', 0), ('Celeb-synthesis', 1)]:
        for p in sorted(glob.glob(f'{cd}/{d}/*.mp4')):
            grp = 'cdf_' + (stem(p).split('_')[0] if d != 'YouTube-real' else 'yt' + stem(p))
            r = ('Celeb-DF', d, y, None, grp, p)
            if f'{d}/{os.path.basename(p)}' in test: rows.append(r[:3] + ('test',) + r[4:])
            else: pool[y].append(r)
    for y in pool:
        rng.shuffle(pool[y]); rows += [r[:3] + ('pool',) + r[4:] for r in pool[y][:n_celeb]]
    # DFDC : balanced sample; a fake always stays with its original video
    recs = []
    for js in sorted(glob.glob(f'{root}/dfdc_10/*/*/metadata.json')):
        for f, v in json.load(open(js)).items():
            p = os.path.join(os.path.dirname(js), f)
            if os.path.exists(p):
                recs.append(('DFDC', v['label'].lower(), int(v['label'] == 'FAKE'), 'dfdc_' + (v.get('original') or f)[:-4], p))
    sp = split_groups([r[3] for r in recs], [('pool', .5), ('test', .5)], seed)
    for s in ('pool', 'test'):
        for y in (0, 1):
            c = [r for r in recs if r[2] == y and sp[r[3]] == s]; rng.shuffle(c)
            rows += [r[:3] + (s,) + r[3:] for r in c[:n_dfdc]]
    # WildDeepfake : only 60 face-crop clips are on disk -> test only
    for k, y in (('real', 0), ('fake', 1)):
        for d in sorted(glob.glob(f'{root}/wild_deepfake/thesis_test_frames/{k}/*')):
            rows.append(('Wild-DF', k, y, 'test', 'wild_' + os.path.basename(d), d))
    # UADFV : picked up automatically once uadfv/real and uadfv/fake contain videos
    for k, y in (('real', 0), ('fake', 1)):
        for p in sorted(glob.glob(f'{root}/uadfv/{k}/*.mp4')): rows.append(('UADFV', k, y, 'test', 'uadfv_' + stem(p)[:4], p))
    df = pd.DataFrame(rows, columns=['dataset', 'method', 'label', 'split', 'group', 'path'])
    df.insert(0, 'vid', [f'{d}__{m}__{os.path.splitext(os.path.basename(p))[0]}'.replace(' ', '_') for d, m, p in zip(df.dataset, df.method, df.path)])
    assert df.vid.is_unique
    return df

FP = FD = None
def init(repo):
    global FP, FD
    logging.disable(logging.CRITICAL); cv2.setNumThreads(1)
    sys.path.insert(0, os.path.join(repo, 'preprocessing'))
    from preprocess import FaceProcessor
    FP = FaceProcessor(0.5); FD = FP.face_detection

def landmarks(img):
    """5-point landmarks; a face detector first zooms in, so small/far faces are found too."""
    h, w = img.shape[:2]
    r = FD.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if r.detections:
        b = max((d.location_data.relative_bounding_box for d in r.detections), key=lambda b: b.width * b.height)
        cx, cy, s = (b.xmin + b.width / 2) * w, (b.ymin + b.height / 2) * h, max(b.width * w, b.height * h)
        x0, y0, x1, y1 = [int(v) for v in (max(cx - s, 0), max(cy - s, 0), min(cx + s, w), min(cy + s, h))]
        if x1 - x0 > 20 and y1 - y0 > 20:
            lm = FP.get_face_landmarks(img[y0:y1, x0:x1])
            if lm is not None: return lm + np.array([x0, y0], np.float32)
    return FP.get_face_landmarks(img)

def cues(a, b):
    """Perceptual cues from two aligned consecutive frames (used only by the human-perception PROXY)."""
    g0, g1 = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (a, b)]
    inner = np.zeros((256, 256), bool); inner[70:225, 65:191] = True
    valid = cv2.erode((a.sum(2) > 0).astype(np.uint8), np.ones((9, 9))) > 0
    ring = ~inner & valid
    if ring.sum() < 500: return None
    lap = cv2.Laplacian(g0, cv2.CV_32F); d = np.abs(g0 - g1)
    si, so = lap[inner].var() + 1, lap[ring].var() + 1
    return [np.log(si), -abs(np.log(si / so)), -np.log((d[inner].mean() + .5) / (d[ring].mean() + .5))]

def work(a):
    vid, path, out, n = a
    od = os.path.join(out, vid); mf = os.path.join(od, 'meta.json')
    if os.path.exists(mf): return json.load(open(mf))
    os.makedirs(od, exist_ok=True)
    m = dict(vid=vid, n=0, duration=np.nan, width=0, height=0, sharp=np.nan, match=np.nan, smooth=np.nan, error='')
    try:
        if os.path.isdir(path):
            fs = sorted(glob.glob(path + '/*.png'), key=lambda f: int(f.rsplit('_', 1)[1][:-4]))
            total = len(fs); read = lambda i: cv2.imread(fs[i]) if i < total else None
            m['height'], m['width'] = read(0).shape[:2]
        else:
            cap = cv2.VideoCapture(path); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
            m.update(width=int(cap.get(3)), height=int(cap.get(4)), duration=total / fps if fps > 0 else np.nan)
            pos = [0]                                    # one sequential pass: much faster than seeking
            def read(i):
                while i is not None and pos[0] < i:
                    if not cap.grab(): return None
                    pos[0] += 1
                ok, f = cap.read(); pos[0] += 1; return f if ok else None
        idx = np.unique(np.linspace(0, max(total - 2, 0), n, dtype=int)); C = []
        for k, i in enumerate(idx):
            f = read(int(i))
            if f is None: continue
            if os.path.isdir(path): crop = lambda x: cv2.resize(x, (256, 256))   # WildDeepfake is already face-cropped
            else:
                lm = landmarks(f)
                if lm is None: continue
                crop = lambda x, lm=lm: FP.align_face(x, lm, 256, 1.3)
            face = crop(f)
            cv2.imwrite(f'{od}/{m["n"]:02d}.jpg', face, [cv2.IMWRITE_JPEG_QUALITY, 95]); m['n'] += 1
            if k % 3 == 0:
                f2 = read(int(i) + 1) if os.path.isdir(path) else read(None)
                if f2 is not None:
                    c = cues(face, crop(f2))
                    if c: C.append(c)
        if C: m['sharp'], m['match'], m['smooth'] = [float(v) for v in np.mean(C, 0)]
    except Exception as e: m['error'] = f'{type(e).__name__}: {e}'
    json.dump(m, open(mf, 'w')); return m

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k, d in dict(repo='', out='', frames=10, workers=20, seed=1024, n_celeb=700, n_dfdc=600, limit=0).items():
        p.add_argument('--' + k, default=d, type=type(d))
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = build_manifest(os.path.join(a.repo, 'datasets'), a.seed, a.n_celeb, a.n_dfdc)
    if a.limit: df = df.groupby(['dataset', 'method', 'split']).head(a.limit).reset_index(drop=True)
    jobs = [(v, q, os.path.join(a.out, 'faces'), a.frames) for v, q in zip(df.vid, df.path)]
    random.Random(0).shuffle(jobs); res = []
    with mp.get_context('spawn').Pool(a.workers, init, (a.repo,)) as pool:
        for i, r in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            res.append(r)
            if (i + 1) % 1000 == 0: print(f'{i+1}/{len(jobs)} videos', flush=True)
    df = df.merge(pd.DataFrame(res), on='vid'); df.to_csv(os.path.join(a.out, 'manifest.csv' if not a.limit else 'manifest_smoke.csv'), index=False)
    print(df.groupby(['dataset', 'split', 'label']).agg(videos=('vid', 'size'), no_face=('n', lambda s: int((s == 0).sum())), errors=('error', lambda s: int((s != '').sum()))))
