"""Experimental optional correction for repeated minima. No RTL implementation."""
from experiment import *
from range_study import prepare
def corrected(a,init):
    c=a[init].copy()
    calls=0
    for _ in range(5):
        d,_=distance(a,c,'q')
        tied=(d==d.min(1)[:,None]).sum(1)>1
        calls+=int(tied.sum())
        if tied.any(): d[tied]=distance(a[tied],c,'fp32')[0]
        l=d.argmin(1)
        for j in range(len(c)):
            if (l==j).any(): c[j]=mean(a[l==j],'q',37)
    return l,calls
def evaluate(x,init,key,refx):
    ids=np.arange(len(x))
    a,_,flushed=prepare(x,'scaled')
    lr=run(refx,init,ids,'fp64',64)[1]
    base=run(a,init,ids,'q',37)[1]
    l,calls=corrected(a,init)
    return [key,len(x),flushed,calls,int((base!=lr).sum()),int((l!=lr).sum())]
def main(start=1000):
    rows=[]
    for seed in range(start,start+200):
        rng=np.random.default_rng(seed)
        n=192
        d=int(rng.choice([2,4,8,13]))
        k=int(rng.choice([3,5]))
        factor=2**rng.uniform(-8,9)
        centers=rng.normal(size=(k,d))
        a=centers[rng.integers(0,k,n)]+rng.normal(size=(n,d))
        init=rng.choice(n,k,replace=False)
        rows.append(evaluate(a*factor,init,seed,a))
    r=np.array(rows)
    print('totals',r.sum(0),'better/same/worse',np.sign(r[:,4]-r[:,5]).tolist().count(1),sum(r[:,4]==r[:,5]),sum(r[:,4]<r[:,5]))
    for peak in [8,128,1024,8192,32768]:
        x=np.array([[0.],[.01],[peak],[.009],[.001],[.011]])
        rows.append(evaluate(x,np.arange(3),'peak'+str(peak),x))
    print(rows[-5:])
    save('ties.csv' if start==1000 else 'ties_new.csv','case N flushed_coords recomputed_rows base_errors corrected_errors',rows)
if __name__=='__main__':
    main()
    main(2000)
