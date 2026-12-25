"""Independent continuous-valued mixtures with a paired bootstrap over problem seeds."""
from experiment import *
from range_study import prepare
import math
def main():
    rows=[]
    for seed in range(1000,1200):
        rng=np.random.default_rng(seed)
        n=192
        d=int(rng.choice([2,4,8,13]))
        k=int(rng.choice([3,5]))
        factor=2**rng.uniform(-8,9)
        centers=rng.normal(size=(k,d))
        a=centers[rng.integers(0,k,n)]+rng.normal(size=(n,d))
        init=rng.choice(n,k,replace=False)
        ids=np.arange(n)
        _,ref,sse,_=run(a,init,ids,'fp64',64)
        for mode in ['raw','B4','B8','B16','B32']:
            raw=a*factor
            if mode=='raw':
                w=49; shift=0
            else:
                b=int(mode[1:])
                shift=int(math.log2(b))-math.ceil(math.log2(abs(raw).max()))
                w=width(256,b)
            z=half(np.ldexp(raw,shift))
            c,l,_,h=run(z,init,ids,'q',w)
            if mode!='raw':
                assert abs(z).max()<=b and not h
                c64,l64,*_=run(z,init,ids,'q',64)
                assert np.array_equal(c,c64) and np.array_equal(l,l64)
            err=((a-c[l]/(factor*2**shift))**2).sum()/sse-1
            rows.append([seed,n,d,k,factor,mode,w,shift,h,n*k*5,(l!=ref).mean(),err])
    save('mixtures.csv','seed N D K factor mode width shift cap_hits evaluations disagreement relative_SSE',rows)
    out=[]
    boot=np.random.default_rng(94).integers(0,200,(10000,200))
    for mode in ['raw','B4','B8','B16','B32']:
        r=[t for t in rows if t[5]==mode]
        y=np.array([t[-2] for t in r])
        if mode=='raw': base=y
        diff=base-y
        lo,hi=np.quantile(diff[boot].mean(1),[.025,.975])
        out.append([mode,r[0][6],y.mean(),sum(y>0),sum(diff>0),sum(diff==0),sum(diff<0),diff.mean(),lo,hi,sum(t[8] for t in r),np.mean([t[-1] for t in r])])
    save('mixtures_summary.csv','mode W mean_disagreement affected wins ties losses reduction lo hi hits mean_relative_SSE',out)
if __name__=='__main__': main()
