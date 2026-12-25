"""Rank stored half data. The audit and selective runner have distinct FP32 paths."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'02'))
from model import half,serial,tree,update,fp_distance,ari
from generator import draws,generate

MODES=('never','equal','one','two','dim','interval','tree2','always')

def trigger(d,D,mode):
    if mode not in MODES or not 1<=D<=64:raise ValueError('policy or dimension')
    if not np.isfinite(d).all() or np.signbit(d).any() or not np.array_equal(half(d),d):
        raise ValueError('canonical positive half or +0 required')
    n,k=d.shape
    if mode=='always':return np.ones(n,bool)
    if k==1 or mode=='never':return np.zeros(n,bool)
    cap=(d==65504).any(axis=1)
    codes=d.astype('f2').view('u2').astype('i4')
    pair=np.partition(codes,1,axis=1)[:,:2]
    if mode=='interval':
        # Dyadic amounts: exact binary64 endpoints in the supported range.
        radius=d*((D+2)/1024.)+D/4096.
        w=d.argmin(axis=1)
        lo=d-radius
        lo[np.arange(n),w]=np.inf
        return cap|((d+radius)[np.arange(n),w]>=lo.min(axis=1))
    gap=pair[:,1]-pair[:,0]
    return cap|(gap<=dict(equal=0,one=1,two=2,dim=(D+15)//16,tree2=2)[mode])

def low(x,c,mode):
    if x.ndim!=2 or c.ndim!=2 or not len(c) or c.shape[1]!=x.shape[1]:raise ValueError('shape')
    for a in (x,c):
        if a.dtype!=np.float64 or not (abs(a)<=8).all() or not np.array_equal(a,half(a)):
            raise ValueError('stored coordinates required')
    sq=half(half(x[:,None,:]-c)**2)
    return (tree if mode=='tree2' else serial)(sq)

def audit(x,c,mode):
    d=low(x,c,mode)
    hi=fp_distance(x,c,'f4').argmin(1)
    retry=trigger(d,x.shape[1],mode)
    return np.where(retry,hi,d.argmin(1)),retry,hi,d

class Selective:
    def __init__(self):
        self.calls=self.rows=self.distances=0
    def invoke(self,x,c):
        assert len(x)
        self.calls+=1
        self.rows+=len(x)
        self.distances+=len(x)*len(c)
        diff=x.astype('f4')[:,None,:]-c.astype('f4')
        return np.sum(diff*diff,axis=-1,dtype='f4').argmin(axis=1)
    def assign(self,x,c,mode):
        d=low(x,c,mode)
        retry=trigger(d,x.shape[1],mode)
        y=d.argmin(1)
        if retry.any(): y[retry]=self.invoke(x[retry],c)
        return y,retry

def encode(a):
    if not np.isfinite(a).all() or not 1<=len(a)<=256:raise ValueError('unsupported batch')
    peak=abs(a).max()
    shift=3-int(np.ceil(np.log2(peak))) if peak else 0
    x=half(np.ldexp(a,shift))
    assert abs(x).max()<=8
    return x,shift
