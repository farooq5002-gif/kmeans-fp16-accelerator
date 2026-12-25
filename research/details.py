"""Task 01 evidence indexing. Reads completed outputs, writes supplementary reports."""
from compare import *
def build(r):
 check_sources(r)
 w=r/'work';d=r/'historical'
 records=json.loads((r/'ledger.json').read_text())
 assert len(records)==8 and all(i['exit']==0 for i in records)
 collisions=[]
 for p in sorted((d/'review/replication').rglob('*')):
  if p.is_file():
   rel=p.relative_to(d/'review/replication')
   q=d/FULL/rel
   collisions.append([rel.as_posix(),sha(q),sha(p),sha(q)==sha(p)])
 assert len(collisions)==7 and all(x[-1] for x in collisions)
 dump(r/'overlap.csv','replication_path full_sha256 reviewer_sha256 identical',collisions)
 with (w/'review/review_trials.csv').open() as f:rows=list(csv.DictReader(f))
 neg=[]
 for start,stop in [(2000,2200),(3000,4000),(4000,4200)]:
  for policy in POL:
   z=[x for x in rows if start<=int(x['seed'])<stop and x['policy']==policy]
   m=[int(x['differing_from_FP32_dist']) for x in z]
   neg.append([start,stop-1,policy,len(z),sum(i>0 for i in m),sum(m),max(m),z[m.index(max(m))]['seed'] if max(m) else '',next((x['seed'] for x in z if int(x['differing_from_FP32_dist'])),'')])
 dump(r/'matched_cases.csv','start end policy problems affected total_errors max_errors first_worst_seed first_nonzero_seed',neg)
 # Distinguish the two types of non-CSV artefacts and retain both versions.
 tests=d/FULL/'results/checks.txt';actual=r/'logs/validate.log'
 norm=lambda p:re.sub(r'Ran 5 tests in [\d.]+s','Ran 5 tests in TIME',p.read_text())
 assert norm(tests)==norm(actual)
 for p in [tests,actual]:
  print(p.relative_to(r),sha(p),re.search(r'Ran 5 tests in [\d.]+s',p.read_text())[0])
 print('Environment file equals original:',sha(w/FULL/'results/environment.txt')==sha(d/FULL/'results/environment.txt'))
 print('All',len(collisions),'common paths have identical contents.')
 print('Observed command runtime sum in seconds',sum(x['elapsed_s'] for x in records))
 print('Per-script outputs verified by ledger')
 for j in records:
  for path,digest in j['outputs'].items():
   if sha(r/path)!=digest:raise RuntimeError(path)
 print('Historical tree unchanged:',len(inventory_lines:=(r/'source.sha256').read_text().splitlines()),'files')
if __name__=='__main__':build(Path(sys.argv[1]))
