"""Post-lock audit. This script reads records only and never regenerates cases."""
import csv,gzip,collections,hashlib,statistics
from pathlib import Path
from xml.etree import ElementTree
p=Path(__file__).resolve().parent
assert __debug__ and hashlib.sha256((p.parent/'04/manifest.json').read_bytes()).hexdigest()==(p/'events.log').read_text().split()[0]
events=(p/'events.log').read_text().splitlines()[1:]
assert events==[f'{j} {i} ok' for j in range(13) for i in range(30 if j==12 else 100)]
groups=collections.defaultdict(dict)
with gzip.open(p/'raw.csv.gz','rt') as f:
    for r in csv.DictReader(f):
        key=(int(r['cell']),int(r['rep']),r['panel'])
        assert r['mode'] not in groups[key]
        groups[key][r['mode']]=r
assert len(groups)==2460
def decode(r):
    y=[(v>>k)&3 for v in bytes.fromhex(r['labels']) for k in (6,4,2,0)]
    assert len(y)==int(r['N']) and max(y)<3
    return y
for (j,i,t),g in groups.items():
    assert len(g)==8 and len({r['init'] for r in g.values()})==1
    y={m:decode(r) for m,r in g.items()}
    for m,r in g.items():
        for column,control in [('matched','always'),('continuous','continuous'),('encoded','encoded')]:
            assert sum(a!=b for a,b in zip(y[m],y[control]))==int(r[column])
        assert int(r['centers32'])==3*int(r['retries'])
        assert t!='five' or int(r['passes'])==5
        assert t!='stop' or r['status'] in ('stable','cycle','cap')
    assert g['tree2']['center_hash']==g['always']['center_hash']
for r in csv.DictReader((p/'summary.csv').open()):
    v=[groups[int(r['cell']),i,r['panel']][r['mode']] for i in range(int(r['problems']))]
    for a,b in [('errors','matched'),('retries','retries'),('continuous','continuous'),('encoded','encoded'),('misses','miss')]:
        assert int(r[a])==sum(int(x[b]) for x in v)
    assert abs(float(r['retry_pct'])-statistics.mean(100*int(x['retries'])/int(x['rows']) for x in v))<1e-10
marks=ElementTree.parse(p/'paired.svg').findall('.//{*}circle')
assert len(marks)==26
for r in csv.DictReader((p/'paired.csv').open()):
    j=int(r['cell']);t=r['panel'];g=[groups[j,i,t] for i in range(int(r['problems']))]
    delta=[int(x['two']['matched'])-int(x['tree2']['matched']) for x in g]
    assert abs(sum(delta)*100/int(r['labels'])-float(r['gain']))<1e-10
    assert int(r['W'])==sum(x>0 for x in delta) and int(r['L'])==sum(x<0 for x in delta)
print('PASS 1230 complete cases, 19680 unique records, three decoded comparisons each, all selected center hashes, 26 plot marks and 26 paired effects')
