"""Precommitted one-shot evaluation. See protocol.md."""
import sys,hashlib,csv,json,time,traceback,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import groupby
P=Path(__file__).resolve().parent
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def guard(lock):
    f=P/'manifest.json'
    assert len(lock)==64 and digest(f)==lock
    cfg=json.loads(f.read_bytes())
    for name,h in cfg['files'].items():
        if digest(P/name)!=h:raise RuntimeError('digest mismatch '+name)
    return cfg
if not __debug__:raise RuntimeError('assertions required')
if __name__=='__main__' and sys.argv[1:2]==['confirm']:
    config=guard(sys.argv[2])
sys.path.insert(0,str(P.parent/'03'))
from policy import *
assert np.__version__=='2.5.0' and sys.version_info[:3]==(3,14,11)
BASE=[3391857101,20261225,5]
ORDER=('continuous','encoded','always','never','equal','one','two','tree2')
def rng(j,i,k):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(BASE+[j,i,k])))
def design():
    return [dict(cell=j,D=d,sd=s,repeats=list(range(30 if j==12 else 100)))
            for j,(d,s) in enumerate([(d,s) for d in (4,13,32,64) for s in (1,.5,.125)]+[(34,None)])]
def draw(cell,i):
    j=cell['cell'];d=cell['D'];s=cell['sd']
    if s is None:
        data=np.loadtxt(P/'ionosphere.csv',delimiter=',',usecols=range(34))
        assert data.shape==(351,34) and len(np.unique(data,axis=0))==350
        ids=np.sort(rng(12,0,4).choice(351,256,replace=False))
        a=np.ascontiguousarray(data[ids])
    else:
        c=rng(j,i,0).normal(0,s,(3,d))
        a=c[rng(j,i,1).integers(0,3,192)]+rng(j,i,2).normal(size=(192,d))
    return a,rng(j,i,3).choice(len(a),3,replace=False)
def path(a,x,shift,init,m):
    v=a if m=='continuous' else x
    c=v[init];prev=None;seen=set();out={};burst=tail=miss=raw=0;first=''
    sw=Selective()
    for t in range(1,101):
        if m in ('continuous','encoded'):
            y=fp_distance(v,c,'f8').argmin(1)
        else:
            y,r=sw.assign(v,c,m)
            yy,rr,h,d=audit(v,c,m)
            assert np.array_equal(y,yy) and np.array_equal(r,rr)
            wrong=np.flatnonzero(y!=h)
            if len(wrong) and not first:
                z=int(wrong[0]);first=f'{t}/{z}/{y[z]}/{h[z]}'
            miss+=len(wrong);raw+=int((d.argmin(1)!=h).sum())
            for flag,items in groupby(r.tolist()):
                tail=tail+sum(1 for _ in items) if flag else 0
                burst=max(burst,tail)
        c=update(v,c,y,m)
        key=(y.tobytes(),c.tobytes())
        status='stable' if np.array_equal(y,prev) else 'cycle' if key in seen else 'cap' if t==100 else ''
        seen.add(key);prev=y
        if t==5 or (status and 'stop' not in out):
            centers=c if m=='continuous' else np.ldexp(c,-shift)
            sse=float(((a-centers[y])**2).sum())
            result=(y,centers,dict(mode=m,passes=t,rows=t*len(a),status=status or 'fixed',calls=sw.calls,
                retries=sw.rows,centers32=sw.distances,burst=burst,raw=raw,miss=miss,first=first,sse=sse))
            if t==5:out['five']=result
            if status and 'stop' not in out:out['stop']=result
        if len(out)==2:break
    return out

def measure(cell,i,a,init):
    x,shift=encode(a)
    paths={m:path(a,x,shift,init,m) for m in ORDER}
    for panel in ('five','stop'):
        ref,c0,_=paths['always'][panel]
        orig,_,r0=paths['continuous'][panel]
        enc=paths['encoded'][panel][0]
        for m in ORDER:
            y,c,r=paths[m][panel]
            delta=r['sse']-r0['sse']
            yield dict(cell=cell['cell'],D=a.shape[1],sd=cell['sd'],rep=i,N=len(a),panel=panel,
                init='-'.join(map(str,init)),shift=shift,**r,matched=int((y!=ref).sum()),
                continuous=int((y!=orig).sum()),encoded=int((y!=enc).sum()),center_diff=int((c!=c0).sum()),
                ari=ari(y,ref),ari64=ari(y,orig),dsse=delta,relative=delta/r0['sse'] if r0['sse'] else '',
                labels=np.packbits(np.column_stack((y>>1,y&1)).astype('u1')).tobytes().hex(),
                center_hash=hashlib.sha256(c.tobytes()).hexdigest())
def job(arg):
    cell,i=arg
    try:return list(measure(cell,i,*draw(cell,i))),None
    except Exception:return [],traceback.format_exc()

def write(f,rows):
    with f.open('x',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
def mean(x):return float(np.mean(x))
def ci(vec,ix):
    if ix is None:return '',''
    return np.quantile(np.asarray(vec)[ix].mean(axis=1),[.025,.975]).tolist()
def summarize(rows,designs,dry=False):
    results=[];paired=[]
    for spec in designs:
        j=spec['cell'];n=256 if j==12 else 192
        ids=spec['repeats'];count=len(ids)
        ix=None if j==12 or dry else rng(j,0,5).integers(count,size=(10000,count))
        for panel in ('five','stop'):
            key=dict(cell=j,D=spec['D'],sd=spec['sd'],panel=panel,problems=count,labels=count*n)
            errors={};rates={};quality={}
            for m in ORDER:
                g=[r for r in rows if (r['cell'],r['panel'],r['mode'])==(j,panel,m)]
                assert [r['rep'] for r in g]==ids and all(r['N']==n and r['centers32']==3*r['retries'] for r in g)
                v=errors[m]=np.array([r['matched'] for r in g])
                rate=rates[m]=np.array([100*r['retries']/r['rows'] for r in g])
                quality[m]=np.array([r['sse'] for r in g])
                lo,hi=ci(v*100/n,ix);rl,rh=ci(rate,ix)
                total=lambda k:sum(r[k] for r in g)
                avg=lambda k:mean([r[k] for r in g])
                results.append(dict(**key,mode=m,errors=int(v.sum()),affected=int((v>0).sum()),
                    pct=mean(v)*100/n,lo=lo,hi=hi,upper_zero_pct=100*(1-.05**(1/count)) if not v.any() and ix is not None else '',
                    p95=float(np.quantile(v,.95)),worst=int(max(v)),retry_pct=mean(rate),rlo=rl,rhi=rh,
                    budgets=''.join('Y' if mean(rate)<b else 'N' for b in (.1,.5,1,2)),
                    retries=total('retries'),rows=total('rows'),centers32=total('centers32'),burst=max(r['burst'] for r in g),
                    misses=total('miss'),continuous=total('continuous'),encoded=total('encoded'),ari=avg('ari'),ari64=avg('ari64'),
                    sse=avg('sse'),dsse=avg('dsse'),passes=avg('passes'),cycles=sum(r['status']=='cycle' for r in g),
                    capped=sum(r['status']=='cap' for r in g)))
            delta=errors['two']-errors['tree2'];pp=delta*100/n
            ixmax=int(np.argmax(abs(delta)));lo,hi=ci(pp,ix)
            cost=rates['tree2']-rates['two'];cl,ch=ci(cost,ix)
            q=quality['tree2']-quality['two'];ql,qh=ci(q,ix)
            paired.append(dict(**key,serial=int(errors['two'].sum()),tree=int(errors['tree2'].sum()),
                gain=mean(pp),lo=lo,hi=hi,W=int(sum(delta>0)),T=int(sum(delta==0)),L=int(sum(delta<0)),
                omit=ids[ixmax],removed=int(delta[ixmax]),sensitivity=mean(np.delete(pp,ixmax)),
                cost_delta=mean(cost),cl=cl,ch=ch,sse_delta=mean(q),ql=ql,qh=qh,better_sse=int(sum(q<0)),worse_sse=int(sum(q>0))))
    return results,paired

def report(out):
    import gzip,io
    with gzip.open(out/'raw.csv.gz','rt',newline='') as f:raw=list(csv.DictReader(f))
    with (out/'paired.csv').open() as f:pairs=list(csv.DictReader(f))
    with (out/'summary.csv').open() as f:summary=list(csv.DictReader(f))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="730" font-family="Arial" font-size="14"><rect width="100%" height="100%" fill="white"/>']
    svg+=['<text x="20" y="35" font-size="20">Serial two minus tree2 | matched errors in percentage points</text>',
          '<text x="20" y="62">D / spread</text><text x="245" y="62">Five assignments</text><text x="650" y="62">At stopping</text>']
    scale=max(abs(float(t[k])) for t in pairs if t['lo'] for k in ('lo','hi')) or 1
    for t in pairs:
        j=int(t['cell']);p=t['panel'];y=100+44*j;x=262 if p=='five' else 660
        g=[r for r in raw if int(r['cell'])==j and r['panel']==p]
        for m,k in [('two','serial'),('tree2','tree')]:
            z=[r for r in g if r['mode']==m]
            assert len(z)==int(t['problems']) and sum(int(r['matched']) for r in z)==int(t[k])
            for r in z:
                def labels(row):
                    b=np.unpackbits(np.frombuffer(bytes.fromhex(row['labels']),dtype='u1')).reshape(-1,2)
                    return b[:,0]*2+b[:,1]
                ref=next(v for v in g if v['rep']==r['rep'] and v['mode']=='always')
                assert int((labels(r)!=labels(ref)).sum())==int(r['matched'])
        effect=100*(int(t['serial'])-int(t['tree']))/int(t['labels'])
        assert abs(effect-float(t['gain']))<1e-10
        unit=134/scale
        if x==262:svg.append(f'<text x="18" y="{y+4}">{t["D"]} / {t["sd"] or "radar"}</text>')
        svg.append(f'<path d="M{x},{y-17}v34" stroke="#a9b3bf"/>')
        if t['lo']:svg.append(f'<path d="M{x+unit*float(t["lo"])},{y} H{x+unit*float(t["hi"])}" stroke="#255778" stroke-width="3"/>')
        svg.append(f'<circle cx="{x+unit*effect}" cy="{y}" r="5" fill="#008477"/><text x="{x+145}" y="{y+5}">{effect:+.3f}</text>')
    svg.append('<text x="20" y="690">Right of zero favors tree2. Bars show paired 95% intervals. Radar uses 30 starts on one batch.</text></svg>')
    (out/'paired.svg').write_text(''.join(svg))
    h=next(t for t in pairs if t['cell']=='11' and t['panel']=='five')
    worst=max((r for r in summary if r['mode']=='tree2' and r['panel']=='five' and r['cell']!='12'),key=lambda r:float(r['retry_pct']))
    decision='Keep tree2' if float(h['lo'])>0 and float(worst['retry_pct'])<1 else 'Retain serial two'
    memo=f"""# {decision} under the frozen rule

The five-pass D64, spread 0.125 cell recorded {h['serial']} serial and {h['tree']} balanced differences per {h['labels']} labels against matched FP32. Improvement was {float(h['gain']):.4f} percentage points (paired 95% interval {float(h['lo']):.4f} to {float(h['hi']):.4f}). Removing repeat {h['omit']} gives {float(h['sensitivity']):.4f}. Wins/ties/losses were {h['W']}/{h['T']}/{h['L']}. The highest mean candidate retry rate was {float(worst['retry_pct']):.4f}% in cell {worst['cell']}. The gate requires a positive lower endpoint and a worst rate below 1%. It makes no hardware, continuous-accuracy or universal ranking claim.

Read [paired comparisons](paired.csv), [plot](paired.svg), [all controls](summary.csv), [raw rows](raw.csv.gz) and [protocol](../04/protocol.md). Positive gain favors tree2. Cost and SSE deltas are tree2 minus serial. The four budget flags are in ascending order. Row counts are point-passes. Raw labels pack two bits per row, high bit first. The first local miss uses pass (one-based), row (zero-based), selected ID and matched ID. The center hash records post-update original-unit binary64 bytes. Radar is descriptive. Bootstrap limits are pointwise. Empty uncertainty fields indicate no interval.
"""
    (out/'README.md').write_text(memo)

def confirm(cfg,lock):
    import gzip
    out=P.parent/'05'/'run';out.mkdir(parents=True,exist_ok=False)
    assert cfg['design']==design() and cfg['base']==BASE and cfg['order']==list(ORDER)
    start=time.monotonic();rows=[]
    tasks=[(s,i) for s in cfg['design'] for i in s['repeats']]
    with (out/'events.log').open('x') as log,ProcessPoolExecutor(4) as pool,gzip.open(out/'raw.csv.gz','xt',newline='') as f:
        print(lock,sys.version,np.__version__,file=log)
        for ix,((s,i),(data,error)) in enumerate(zip(tasks,pool.map(job,tasks,chunksize=4,buffersize=24),strict=True)):
            print(s['cell'],i,error or 'ok',file=log,flush=True)
            if error or time.monotonic()-start>1800:raise RuntimeError('stop, inspect events')
            if ix==0:w=csv.DictWriter(f,list(data[0]));w.writeheader()
            w.writerows(data);rows.extend(data)
            if i==0:print('cell',s['cell'],flush=True)
    assert len(rows)==19680 and guard(lock)==cfg
    a,b=summarize(rows,cfg['design'])
    write(out/'summary.csv',a);write(out/'paired.csv',b);report(out)
    print(len(rows),'rows, checked plot and label counts',time.monotonic()-start)

if __name__=='__main__':
    if sys.argv[1:]==['dry']:
        sample=[generate(p) for p in draws() if p.panel=='primary' and p.D==64 and p.spread==.125 and p.seed<2]
        dev=dict(cell=-1,D=64,sd=.125,repeats=[0,1])
        rows=[r for i,(a,init,_) in enumerate(sample) for r in measure(dev,i,a,init)]
        assert len(rows)==32 and len(summarize(rows,[dev],True)[0])==16
        print('PASS development schema',len(rows),'rows')
    elif len(sys.argv)==3 and sys.argv[1]=='confirm':confirm(config,sys.argv[2])
    else:raise SystemExit('dry or confirm LOCK_HASH')
