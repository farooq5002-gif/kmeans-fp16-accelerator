"""Controlled arithmetic comparison. Run with Python 3.10+ and NumPy 2.x."""
from pathlib import Path
import csv, sys, platform, itertools, collections
import numpy as np
from python import golden_model as gm
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'
R=ROOT/'results'
R.mkdir(exist_ok=True)
Q=1<<24
M=65504
def width(n,b=M):
    return 1+(int(b*Q)*int(n)).bit_length()
def half(x):
    y=np.clip(x,-M,M).astype('f2').astype('f8')
    return np.where(abs(y)<2**-14,0.,y)
def distance(x,c,mode):
    if mode in ('fp64','fp32'):
        a=x.astype('f8' if mode=='fp64' else 'f4')[:,None,:]
        return ((a-c.astype(a.dtype))**2).sum(2),0
    if mode=='fixed':
        a=np.rint(x*256).astype('i8')
        b=np.rint(c*256).astype('i8')
        return ((a[:,None,:]-b)**2).sum(2)/65536,0
    delta=half(x[:,None,:]-c)
    sq=half(delta**2)
    d=sq[:,:,0]
    for j in range(1,x.shape[1]):
        d=half(d+sq[:,:,j])
    return d,int((d==M).sum())
def mean(a,mode,w):
    n=len(a)
    if mode=='acc32':
        return half(a.astype('f4').cumsum(0,dtype='f4')[-1].astype('f8')/n)
    if mode=='exact':
        return half(a.sum(0,dtype='f8')/n)
    if mode=='fp16':
        # Sequential round-to-nearest-even, saturation and flush to zero.
        s=np.zeros(a.shape[1])
        for v in a:
            s=half(s+v)
        return half(s/n)
    if mode=='fixed':
        return np.rint(np.rint(a*256).astype('i8').sum(0)/n)/256
    if mode in ('fp64','fp32'):
        return a.mean(0,dtype='f8' if mode=='fp64' else 'f4').astype('f8')
    z=np.rint(a*Q).astype('i8').cumsum(0)
    assert z.min()>=-(1<<(w-1)) and z.max()<(1<<(w-1))
    r=(Q+n//2)//n
    return half(np.array([(int(v)*r>>24)/Q for v in z[-1]]))
def run(x,init,order,mode,w,passes=5):
    c=x[init].copy()
    if mode=='fixed':
        assert abs(x).max()<128
        c=np.rint(c*256)/256
    hits=0
    for _ in range(passes):
        d,h=distance(x,c,mode)
        hits+=h
        l=d.argmin(1)
        for k in range(len(c)):
            ids=order[l[order]==k]
            if len(ids): c[k]=mean(x[ids],mode,w)
    # Labels from last ASSIGN, SSE after UPDATE with same membership.
    return c,l,((x-c[l])**2).sum(),hits
def read(name):
    return np.array([[gm.fp16_from_bits(int(v,16)) for v in line.split()] for line in (D/name).read_text().splitlines()])
def save(name,header,rows):
    with (R/name).open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(header.split())
        out.writerows(rows)
def baseline():
    x=read('points.mem')
    labels=np.loadtxt(D/'expected_labels.mem',dtype=int)
    assert np.array_equal(read('init_centroids.mem'),x[:3])
    lab,cent,_=gm.kmeans(list(map(tuple,x)))
    assert np.array_equal(lab,labels)
    assert np.array_equal(cent,run(x,[0,1,2],np.arange(32),'q',46)[0])
    # Same linear congruential generator and Fisher-Yates shuffle as the pilot.
    state=42
    orders=np.tile(np.arange(32),(10001,1))
    for row in orders[1:]:
        for i in range(31,0,-1):
            state=(1664525*state+1013904223)%2**32
            j=state*(i+1)//2**32
            row[i],row[j]=row[j],row[i]
    cs=[]
    for k in range(3):
        a=x[orders[labels[orders]==k].reshape(len(orders),-1)]
        s=np.zeros_like(a[:,0])
        for v in a.transpose(1,0,2): s=half(s+v)
        cs.append(half(s/a.shape[1]))
        sums=(a*Q).astype('i8').sum(1)
        assert (sums==sums[0]).all()
        assert np.array_equal(mean(a[0],'q',46),cent[k])
    c=np.hstack(cs)
    assert np.array_equal(c[0],read('expected_centroids.mem').ravel())
    freq=collections.Counter(map(tuple,c[1:]))
    save('permutations.csv','x0 y0 x1 y1 x2 y2 count original', [(*v,n,int(v==tuple(c[0]))) for v,n in freq.most_common()])
    print('Pilot',len(freq),freq[tuple(c[0])])
    save('baseline.csv','mode x0 y0 x1 y1 x2 y2 SSE',[(m,*a.ravel(),s) for m in ['fp64','fp16','q'] for a,_,s,_ in [run(x,[0,1,2],np.arange(32),m,46)]])
def datasets():
    for name in ['iris','wine_data']:
        a=np.loadtxt(D/(name+'.csv'),delimiter=',',skiprows=1)[:,:-1]
        yield name,half((a-a.mean(0))/a.std(0))
    rng=np.random.default_rng(125)
    yield 'overlap',half(rng.normal(size=(256,2))+np.array([[0,0],[1,1],[2,0]])[np.arange(256)%3])
def main():
    baseline()
    rows=[]; widths=[]; stress=[]
    for name,x in datasets():
        n=len(x)
        w=width(n); b=width(n,abs(x).max())
        widths.append([name,n,x.shape[1],abs(x).max(),w,b])
        for seed in range(10):
            rng=np.random.default_rng(seed)
            init=rng.choice(n,3,replace=False)
            identity=np.arange(n)
            cr,lr,sr,_=run(x,init,identity,'fp64',64)
            for scale in [1,32,128,512]:
                a,l,s,h=run(x*scale,init,identity,'q',w)
                stress.append([name,seed,scale,h,15*n,(lr!=l).mean(),s/scale**2/sr-1])
            first={}
            for rep in range(10):
                order=identity if rep==0 else rng.permutation(n)
                for m,bits in [('fp16',16),('acc32',32),('exact',53),('fp32',32),('fixed',16),('q64',64),('qsafe',w),('qbound',b)]:
                    a,l,s,h=run(x,init,order,m,bits)
                    if m=='q64': ref=a,l
                    if m.startswith('q'):
                        assert np.array_equal(ref[0],a) and np.array_equal(ref[1],l)
                    if rep==0: first[m]=a,l
                    change=int(not np.array_equal(first[m][0],a))
                    drift=(first[m][1]!=l).mean()
                    if m.startswith('q'): assert not change and not drift
                    rows.append([name,seed,rep,m,bits,change,drift,(lr!=l).mean(),abs(a-cr).max(),s,sr,s/sr-1,h])
        print('completed',name,flush=True)
    save('runs.csv','dataset seed order mode bits centroid_changed label_drift label_disagreement max_centroid_error SSE SSE64 relative_SSE cap_hits',rows)
    save('widths.csv','dataset N D max_abs safe_width bounded_width',widths)
    save('scale.csv','dataset seed scale cap_hits evaluations disagreement relative_SSE',stress)
    summary=[]
    for name,*_ in widths:
        for m in ['fp16','acc32','exact','fp32','fixed','q64','qsafe','qbound']:
            subset=[r for r in rows if r[0]==name and r[3]==m]
            shuffled=[r for r in subset if r[2]]
            summary.append([name,m,subset[0][4],sum(r[5] for r in shuffled),sum(r[6]>0 for r in shuffled),*[np.mean([r[j] for r in subset]) for j in (7,8,11)]])
    save('summary.csv','dataset mode bits centroids_changed_of_90 labels_changed_of_90 mean_disagreement mean_max_error mean_relative_SSE',summary)
    (R/'environment.txt').write_text(platform.python_version()+' NumPy '+np.__version__+' '+platform.system())
if __name__=='__main__': main()
