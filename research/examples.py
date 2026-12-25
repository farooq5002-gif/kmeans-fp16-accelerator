"""Minimal counterexamples on historical cases only. No new problem draws."""
from pathlib import Path
import sys,csv
from run import FULL,check_sources
import numpy as np
if not __debug__:raise RuntimeError('Keep assertions enabled')
r=Path(sys.argv[1]).resolve()
check_sources(r)
w=r/'work'
sys.path.insert(0,str(w/'review'))
import reviewer as rev
with (w/'review/review_trials.csv').open() as f:
 refs={(int(x['seed']),x['policy']):x for x in csv.DictReader(f)}
for seed,policy in [(2115,'two_steps'),(2161,'ties'),(3257,'ties'),(3586,'two_steps'),(4005,'two_steps')]:
 rows=list(rev.evaluate(seed))
 for row in rows:
  x=refs[row[:2]]
  assert [float(y) for y in row[2:]]==[float(y) for y in list(x.values())[2:]]
 row=next(t for t in rows if t[1]==policy)
 print(seed,policy,'FP64 mismatches, none -> selected',rows[0][3],row[3],
       'selections',row[2],'missed local',row[5]-row[6],'final vs matched',row[7])
# Separate module resolution for the full runner. No cross-import of the review copy.
for module in ('reviewer','experiment','range_study','python.golden_model','python'):
 sys.modules.pop(module,None)
sys.path.insert(0,str(w/FULL))
import experiment as e, tie_test as tt
assert e.ROOT==w/FULL and tt.ROOT==w/FULL
for peak in (128,8192):
 x=np.array([[0.],[.01],[peak],[.009],[.001],[.011]])
 ids=np.arange(6); init=ids[:3]
 y,shift,flush=tt.prepare(x,'scaled')
 ref=e.run(x,init,ids,'fp64',64)[1]
 base=e.run(y,init,ids,'q',37)[1]
 corrected,calls=tt.corrected(y,init)
 print('peak',peak,'shift',shift,'encoded',y.ravel().tolist(),'flushed',flush)
 print('d2 first two samples to first two centers',e.distance(y[:2],y[:2],'q')[0].tolist(),
       'fp32',e.distance(y[:2],y[:2],'fp32')[0].tolist())
 print('FP64',ref.tolist(),'base',base.tolist(),'corrected',corrected.tolist(),'calls',calls)
 assert (flush,int(sum(base!=ref)),int(sum(corrected!=ref)))==((0,3,0) if peak==128 else (4,3,3))
# Recreate the single loss in the historical scaling sweep.
g=np.random.default_rng(1094);n=192;d=int(g.choice([2,4,8,13]));k=int(g.choice([3,5]))
factor=2**g.uniform(-8,9);c=g.normal(size=(k,d))
a=c[g.integers(0,k,n)]+g.normal(size=(n,d));init=g.choice(n,k,replace=False)
ref=e.run(a,init,np.arange(n),'fp64',64)[1]
for kind,bits,expected in [('raw',49,0),('scaled',37,1)]:
 y,shift,flush=tt.prepare(a*factor,kind)
 labels=e.run(y,init,np.arange(n),'q',bits)[1]
 print(1094,kind,'shift',shift,'wrong IDs (zero based)',np.flatnonzero(labels!=ref).tolist())
 assert sum(labels!=ref)==expected
# The pilot fixture used by experiment.baseline is the sequential FP16 result.
x=e.read('points.mem')
gold=e.read('expected_centroids.mem')
for mode in ('fp16','q'):
 a=e.run(x,[0,1,2],np.arange(32),mode,46)[0]
 print(mode,'centroid 0 y',a[0,1],e.gm.fp16_hex(a[0,1]),'fixture',gold[0,1],
       'coordinates differing',np.argwhere(a!=gold).tolist())
 assert np.array_equal(a,gold)==(mode=='fp16')
 if mode=='q':assert np.array_equal(a,e.gm.kmeans(list(map(tuple,x)))[1])
check_sources(r)
