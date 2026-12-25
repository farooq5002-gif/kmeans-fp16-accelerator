"""Compare two completed Task 01 directories, including their independent source manifests."""
from compare import *
def cross(a,b):
 for r in (a,b):
  check_sources(r)
  jobs=json.loads((r/'ledger.json').read_text())
  assert len(jobs)==8 and all(j['exit']==0 for j in jobs)
  assert all(sha(r/p)==h for j in jobs for p,h in j['outputs'].items())
  assert all(x['status']=='PASS' for x in read(r/'claims.csv')[1])
 assert sha(a/'source.sha256')==sha(b/'source.sha256')
 paths=[Path('work')/('review' if n in ('review_trials','real_trials') else FULL+'/results')/(n+'.csv') for n in KEYS]
 paths.extend(Path(n+'.csv') for n in ['baseline_diff','differences','claims','bands','paired','policies','missed_local'])
 rows=[[p.as_posix(),sha(a/p),sha(b/p),sha(a/p)==sha(b/p)] for p in paths]
 dump(Path('crosscheck.csv'),'relative_path run_A run_B byte_equal',rows)
 print('Cross-run byte equality:',sum(x[-1] for x in rows),'/',len(rows))
 assert all(x[-1] for x in rows)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 cross(*map(Path,sys.argv[1:]))
