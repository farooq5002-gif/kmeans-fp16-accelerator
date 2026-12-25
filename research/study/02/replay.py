"""Replay a single point from stored half coordinates, with no generator or prior passes."""
from pathlib import Path
import sys,json
import numpy as np

def run(path):
    e=json.loads(path.read_text())
    x=np.array(e['x'])
    c=np.array(e['centers'])
    def rnd(a):
        h=np.clip(a,-65504,65504).astype('f2').astype('f8')
        return np.where(abs(h)<2**-14,0.,h)
    diff=rnd(x-c)
    sq=rnd(diff*diff)
    d=np.zeros(len(c))
    for j in range(len(x)):
        d=rnd(d+sq[:,j])
        np.testing.assert_array_equal(d,[v[j] for v in e['prefix16']])
    codes=d.astype('f2').view('u2').astype(int)
    a,b=np.argsort(codes,kind='stable')[:2]
    gap=codes[b]-codes[a]
    f32=((x.astype('f4')-c.astype('f4'))**2).sum(axis=1)
    f64=((x-c)**2).sum(axis=1)
    exact=[sum((int(u*2**24)-int(v*2**24))**2 for u,v in zip(x,k)) for k in c]
    np.testing.assert_array_equal(f32,e['distances']['matched32'])
    np.testing.assert_array_equal(f64,e['distances']['stored64'])
    assert exact==e['exact_Q48'] and gap==e['gap']
    chosen=int(f32.argmin() if gap<=2 else a)
    if e['policy']=='two_steps':assert e['chosen']==chosen
    print(e['problem_id'],e['event'],'pass',e['pass_id'],'row',e['row'],'candidates',int(a),int(b),
          'codes',hex(codes[a]),hex(codes[b]),'gap',gap,'FP16',a,'FP32',f32.argmin(),
          'exact',exact.index(min(exact)),'two-step',chosen)
    return int(a),int(f32.argmin()),chosen
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    p=Path(sys.argv[1])
    if p.is_file():run(p)
    else:
        assert run(p/'two_missed.json')==(4,1,4)
        assert run(p/'two_repaired.json')==(4,1,1)
        for f in sorted([*p.glob('DEV02*.json'),*p.glob('history-*.json')]):run(f)
