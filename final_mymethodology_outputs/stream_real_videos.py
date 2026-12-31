"""Stream the 'Real' archive of GenVideo-100K and keep only 32 centre-cropped frames per video (the full archive is 94 GB)."""
import os, sys, json, tarfile, subprocess, tempfile, collections, io, time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT, N = sys.argv[1], int(sys.argv[2]); URL = 'https://modelscope.cn/datasets/cccnju/GenVideo-100K/resolve/master/Real_part_aa'; SIZE, C = 32212254720, 32 << 20
IDX = f'{OUT}/real_videos.txt'
def chunk(a):
    b = min(a + C, SIZE) - 1
    for k in range(10):
        r = subprocess.run(['curl', '-fsSL', '--speed-limit', '20000', '--speed-time', '30', '-r', f'{a}-{b}', URL], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == b - a + 1: return r.stdout
        time.sleep(3 * (k + 1))
    raise IOError(f'chunk {a} failed')
class Stream(io.RawIOBase):
    """ordered, parallel, read-ahead download"""
    def __init__(s): s.ex = ThreadPoolExecutor(8); s.q = collections.deque(); s.next = 0; s.buf = memoryview(b''); s.fill()
    def fill(s):
        while len(s.q) < 10 and s.next < SIZE: s.q.append(s.ex.submit(chunk, s.next)); s.next += C
    def readable(s): return True
    def readinto(s, b):
        if not s.buf:
            if not s.q: return 0
            s.buf = memoryview(s.q.popleft().result()); s.fill()
        n = min(len(b), len(s.buf)); b[:n] = s.buf[:n]; s.buf = s.buf[n:]; return n
def frames(a):
    import cv2; cv2.setNumThreads(1); from prep_original_paper import aig
    m = aig((a[0], a[1], f'{OUT}/faces32', 32)); os.remove(a[1]); return a[0], a[2], m['n']
if __name__ == '__main__':
    t0 = time.time(); done = 0; tmp = tempfile.mkdtemp(dir='/tmp/claude-1005/s/297417208260/scratchpad')
    s = Stream(); pend = []
    with ProcessPoolExecutor(5) as pool, open(IDX, 'w') as idx, tarfile.open(fileobj=io.BufferedReader(s, 1 << 20), mode='r|*') as t:
        for m in t:
            b = os.path.basename(m.name)
            if not m.isfile() or b.startswith('._') or not b.lower().endswith(('.mp4', '.avi', '.mkv', '.webm')): continue
            p = f'{tmp}/{b}'
            with open(p, 'wb') as f:
                src = t.extractfile(m)
                while (d := src.read(1 << 20)): f.write(d)
            pend.append(pool.submit(frames, (f'AIG__Real__{os.path.splitext(b)[0]}'.replace(' ', '_'), p, m.name)))
            if len(pend) >= 40:
                v, n0, n = pend.pop(0).result(); idx.write(f'{v}\t{n0}\t{n}\n'); done += n > 0
                if done % 250 == 0: print(done, f'{time.time()-t0:.0f}s', flush=True)
            if done >= N: break
        for f in pend: v, n0, n = f.result(); idx.write(f'{v}\t{n0}\t{n}\n'); done += n > 0
    print('REAL FINISHED', done, f'{time.time()-t0:.0f}s', flush=True); os._exit(0)
