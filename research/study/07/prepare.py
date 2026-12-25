"""Prepare identical, development-only input memories and time the host conversion."""
import sys,time,statistics,csv,platform
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'06'))
from build import build
sys.path.insert(0,str(P.parent/'03'))
from policy import *
if not __debug__:raise RuntimeError('assertions required')
root=Path(sys.argv[1]).resolve()
build(root)
print(platform.platform(),sys.version,np.__version__)
def words(z):return ''.join(f'{i:04x}\n' for i in z.astype('f2').view('u2').ravel())
def prep(a):
    x,s=encode(a)
    return x.astype('f2'),s
for d in (13,64):
    p=next(p for p in draws() if p.panel=='primary' and p.D==d and p.spread==.125 and p.seed==0)
    a,init,_=generate(p)
    x,s=prep(a)
    for _ in range(20):prep(a)
    timings=[]
    for _ in range(1000):
        t=time.perf_counter_ns();prep(a);timings.append(time.perf_counter_ns()-t)
    print(p.problem_id,'shift',s,'input bytes',a.nbytes,'half bytes',x.nbytes,'median ns',statistics.median(timings),'p95 ns',float(np.percentile(timings,95)))
    dest=root/f'd{d}';dest.mkdir()
    (dest/'points.mem').write_text(words(x))
    (dest/'init_centroids.mem').write_text(words(x[init]))
    assert len((dest/'points.mem').read_text().splitlines())==192*d
    assert len((dest/'init_centroids.mem').read_text().splitlines())==3*d
