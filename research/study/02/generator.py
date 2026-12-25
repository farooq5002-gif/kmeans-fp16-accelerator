"""Explicit, development-only crossed design. The RNG key never chooses dimensions or spread."""
from pathlib import Path
import numpy as np
import json, hashlib, itertools
from dataclasses import dataclass,replace,asdict

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text())
assert CFG['namespace']=='DEV/KMEANS/T02/v1' and CFG['entropy'][0]==1145394738
STREAMS=('centers','membership','noise','initialization')

@dataclass(frozen=True)
class Problem:
    problem_id:str
    N:int
    D:int
    K:int
    spread:float
    input_scale:float
    seed:int
    panel:str='primary'
    noise_sd:float=1.0
    normalized:bool=False

def draws():
    for d,s in itertools.product(CFG['dimensions'],CFG['spreads']):
        for k,reps in [(CFG['K'],CFG['primary_repeats']),(5,CFG['k5_repeats'])]:
            for i in range(reps):
                pid=f'DEV02-D{d:02}-S{int(s*1000):04}-K{k}-R{i:02}'
                p=Problem(pid,CFG['N'],d,k,s,CFG['scale'],i,'primary' if k==3 else 'k5',CFG['noise_sd'])
                yield p
                if k==3:
                    yield replace(p,problem_id=pid+'-norm',panel='normalized',normalized=True)
                    if i<CFG['scale_repeats']:
                        for j,a in enumerate(CFG['scale_factors']):
                            yield replace(p,problem_id=pid+f'-scale{j}',panel='scale',input_scale=a)

def separation(c):
    i,j=np.triu_indices(len(c),1)
    distances=np.sqrt(((c[i]-c[j])**2).sum(axis=1))
    return float(np.sqrt(np.mean(distances**2))),float(distances.min())

def digest(*items):
    h=hashlib.sha256()
    for a in items:h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()

def generate(p):
    assert p.problem_id.startswith('DEV02-') and p.N>=p.K>=2 and p.spread>0 and p.input_scale>0
    key=[*CFG['entropy'],p.N,p.D,p.K,*np.float64(p.spread).reshape(1).view('<u4').tolist(),p.seed]
    streams={name:key+[i] for i,name in enumerate(STREAMS)}
    c,m,z,a=[np.random.Generator(np.random.PCG64(np.random.SeedSequence(v))) for v in streams.values()]
    centers=c.normal(0,p.spread,(p.K,p.D))
    membership=m.integers(0,p.K,p.N)
    noise=z.normal(0,p.noise_sd,(p.N,p.D))
    init=a.choice(p.N,p.K,replace=False)
    if p.normalized:
        centers=centers-centers.mean(axis=0)
        centers*=p.spread*np.sqrt(2*CFG['normalized_reference_D'])/separation(centers)[0]
    x=centers[membership]+noise
    rms,minimum=separation(centers)
    return x,init,dict(**asdict(p),streams=streams,namespace=CFG['namespace'],rms_sep=rms,min_sep=minimum,
                       init_rms=separation(x[init])[0],noise_sha=digest(noise),membership_sha=digest(membership),
                       centers_sha=digest(centers))

def historical(seed):
    """Replay only listed legacy cases. No seed rule here is used by generate()."""
    if seed not in CFG['historical']:raise ValueError('Outside historical replay allowlist')
    g=np.random.default_rng(seed)
    d=int(g.choice([2,4,8,13])) if seed<4000 else 64
    k=int(g.choice([3,5]));factor=2**g.uniform(-8,9)
    spread=1.0 if seed<4000 else .125
    centers=g.normal(size=(k,d))*spread
    x=centers[g.integers(0,k,192)]+g.normal(size=(192,d))
    start=g.choice(192,k,replace=False)
    return x,start,dict(problem_id=f'history-{seed}',panel='history',seed=seed,N=192,K=k,D=d,
                        input_scale=factor,spread=spread,streams={'legacy':seed},rms_sep=separation(centers)[0])

def cases():
    for p in draws():yield generate(p)
    for seed in CFG['historical']:yield historical(seed)
    for peak in CFG['peaks']:
        yield np.array([[0.],[.01],[peak],[.009],[.001],[.011]]),np.arange(3),dict(
            problem_id=f'peak-{peak}',panel='outlier',seed=peak,N=6,K=3,D=1,
            input_scale=1.,spread=None,streams={})
