"""Range control study. All scaling is performed upstream of FP16 encoding."""
from experiment import *
import math
def prepare(raw,kind):
    m=float(abs(raw).max())
    shift=0 if not m else 3-math.ceil(math.log2(m))
    if kind=='raw': shift=0
    z=np.ldexp(raw,shift)
    y=half(z)
    if kind=='scaled':
        assert abs(y).max()<=8
    return y,shift,int(np.sum((raw!=0)&(y==0)))
def investigate():
    trials=[]; counts=[]
    for name,x in datasets():
        n=len(x); ids=np.arange(n)
        for seed in range(10):
            rng=np.random.default_rng(seed)
            init=rng.choice(n,3,replace=False)
            _,lr,sr,_=run(x,init,ids,'fp64',64)
            unit=prepare(x,'scaled')[0]
            ctrl=run(unit,init,ids,'q',37)
            for scale in [1/256,1/16,1,32,100,128,512]:
                for mode in ['raw','scaled']:
                    a,shift,zeros=prepare(x*scale,mode)
                    w=37 if mode=='scaled' else 49
                    c,l,s,h=run(a,init,ids,'q',w)
                    if mode=='scaled':
                        assert not h
                        assert abs(c).max()<=8
                        c64,l64,*_=run(a,init,ids,'q',64)
                        assert np.array_equal(c64,c) and np.array_equal(l64,l)
                        if scale!=100:
                            assert np.array_equal(a,unit) and np.array_equal(c,ctrl[0]) and np.array_equal(l,ctrl[1])
                    cost=((x-c[l]/(scale*2.**shift))**2).sum()
                    trials.append([name,seed,scale,mode,w,shift,h,15*n,zeros,int((l!=lr).sum()),n,float((l!=lr).mean()),cost/sr-1])
            for m in ('fp16','acc32','q'):
                c,l,*_=run(unit,init,ids,m,37)
                gen=np.random.default_rng(seed)
                gen.choice(n,3,replace=False)
                for j in range(1,10):
                    ac,al,*_=run(unit,init,gen.permutation(n),m,37)
                    counts.append([name,seed,j,m,int((c!=ac).any()),int((l!=al).any()),int((l!=al).sum())])
    save('range_trials.csv','dataset seed scale mode bits shift cap_hits evaluations flushed_coords wrong_ids N disagreement relative_SSE',trials)
    save('range_order.csv','dataset seed shuffle mode centroid_change label_change changed_ids',counts)
    summary=[]
    for name,x in datasets():
        for scale in [1/256,1/16,1,32,100,128,512]:
            stats=[]
            for m in ['raw','scaled']:
                rows=[r for r in trials if r[0]==name and r[2]==scale and r[3]==m]
                stats.extend([sum(r[6] for r in rows)/sum(r[7] for r in rows),np.mean([r[-2] for r in rows]),np.mean([r[-1] for r in rows])])
            summary.append([name,scale,*stats])
    save('range_summary.csv','dataset scale raw_cap raw_disagree raw_SSE scaled_cap scaled_disagree scaled_SSE',summary)
    # Imbalanced magnitudes: the third center is an isolated, distant point.
    probes=[]
    for peak in [8,128,1024,8192,32768]:
        x=np.array([[0.],[.01],[peak],[.009],[.001],[.011]])
        ids=np.arange(len(x)); init=ids[:3]
        lr=run(x,init,ids,'fp64',64)[1]
        for m in ['raw','scaled']:
            a,shift,zeros=prepare(x,m)
            l=run(a,init,ids,'q',37 if m=='scaled' else 49)[1]
            probes.append([peak,m,shift,zeros,''.join(map(str,lr)),''.join(map(str,l)),int((lr!=l).sum())])
    save('outlier.csv','peak mode shift flushed_coords reference labels wrong_ids',probes)
    for n in ['iris','wine_data','overlap']:
        for m in ['fp16','acc32','q']:
            print(n,m,np.sum([r[-3:] for r in counts if r[0]==n and r[3]==m],axis=0))
    assert len(trials)==420 and len(counts)==810
    assert not any(r[-2] for r in counts if r[3]=='q')
if __name__=='__main__': investigate()
