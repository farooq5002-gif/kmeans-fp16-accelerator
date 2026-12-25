"""Reviewer sensitivity check. Place this file alongside replication/ and run with Python and NumPy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'replication'))
from range_study import prepare
from experiment import *
def trial(a,init,policy):
    c=a[init].copy()
    calls=0; misses=0; caught=0
    for _ in range(5):
        d=distance(a,c,'q')[0]
        full=distance(a,c,'fp32')[0]
        v=np.sort(d,axis=1)[:,:2].astype('f2').view('u2').astype(int)
        flag=(v[:,1]-v[:,0])<=policy
        wrong=(d.argmin(1)!=full.argmin(1))
        misses+=int(wrong.sum()); caught+=int((flag & wrong).sum())
        calls+=int(flag.sum())
        d[flag]=full[flag]
        l=d.argmin(1)
        for j in range(len(c)):
            if (l==j).any(): c[j]=mean(a[l==j],'q',37)
    return l,c,calls,misses,caught
def evaluate(seed):
    rng=np.random.default_rng(seed);n=192
    d=int(rng.choice([2,4,8,13])) if seed<4000 else 64
    k=int(rng.choice([3,5]))
    factor=2**rng.uniform(-8,9)
    centers=rng.normal(size=(k,d))*(1. if seed<4000 else .125)
    a=centers[rng.integers(0,k,n)]+rng.normal(size=(n,d))
    init=rng.choice(n,k,replace=False)
    _,ref,cost,_=run(a,init,np.arange(n),'fp64',64)
    x,e,_=prepare(a*factor,'scaled')
    full_labels=trial(x,init,65536)[0]
    for code,name in [(-1,'none'),(0,'ties'),(1,'one_step'),(2,'two_steps'),(65536,'all')]:
        l,c,calls,wrong,caught=trial(x,init,code)
        sse=((a-c[l]/(factor*2.**e))**2).sum()
        yield seed,name,calls,int((l!=ref).sum()),sse/cost-1,wrong,caught,int((l!=full_labels).sum())
if __name__=='__main__':
    target=Path(__file__).resolve().parent
    rows=[r for seed in [*range(2000,2200),*range(3000,4200)] for r in evaluate(seed)]
    with open(target/'review_trials.csv','w',newline='') as out:
        w=csv.writer(out);w.writerow('seed policy rows_using_FP32 mismatches relative_SSE local_disagreements locally_flagged differing_from_FP32_dist'.split());w.writerows(rows)
    for group in [rows[:1000],rows[1000:6000],rows[6000:]]:
        freq=len(group)//5
        print('problems',freq)
        for index in range(5):
            v=np.array([r[2:] for r in group[index::5]])
            print(group[index][1],v.sum(0),v[:,2].mean(),(v[:,1]>0).sum())
        base=np.array([r[3] for r in group[0::5]])
        ties=np.array([r[3] for r in group[1::5]])
        diff=(base-ties)/192
        print('paired 95% interval (pp)',np.quantile(diff[np.random.default_rng(94).integers(0,freq,(10000,freq))].mean(1)*100,[.025,.975]))
        print('better worse',sum(diff>0),sum(diff<0))
        print('top contributions',sorted(base-ties)[-5:])
        if group[0][0]==2000:
            assert (base.sum(),ties.sum())==(67,40)
