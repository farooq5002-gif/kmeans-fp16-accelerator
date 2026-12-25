"""Task 01 runner. Run from the directory containing this file."""
from pathlib import Path
import os, sys, time, shutil, platform, subprocess, json, datetime
from stage import stage,sha,inventory
FULL='full/FP16-KMeans/replication'
def check_sources(r):
 if inventory(r/'historical')!=(r/'source.sha256').read_text(encoding='utf8'):raise RuntimeError('historical input changed')
def execute(r):
 if not __debug__ or sys.flags.optimize:raise RuntimeError("Run without -O")
 check_sources(r)
 d=r/'historical'; w=r/'work'; w.mkdir()
 logs=r/'logs';logs.mkdir()
 shutil.copytree(d/FULL,w/FULL,ignore=shutil.ignore_patterns('results'))
 shutil.copytree(d/'review',w/'review',ignore=shutil.ignore_patterns('review_trials.csv','real_trials.csv'))
 tools={}
 for tool,flag in [('iverilog','-V'),('vvp','-V'),('verilator','--version'),('yosys','-V'),('vivado','-version')]:
  path=shutil.which(tool)
  tools[tool]=subprocess.getoutput(f'"{path}" {flag}') if path else 'not found on PATH'
 import numpy as np
 env=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),machine=platform.machine(),numpy=np.__version__,debug=__debug__,tools=tools,historical=(d/FULL/'results/environment.txt').read_text())
 (r/'environment.json').write_text(json.dumps(env,indent=2))
 jobs=[
 ('experiment','42 pilot, 125 overlap, 0:9','permutations baseline runs widths scale summary environment.txt'),
 ('validate','125, 0:9','cancellation'),
 ('range_study','125, 0:9','range_trials range_order range_summary outlier'),
 ('holdout','1000:1199, bootstrap 94','mixtures mixtures_summary'),
 ('tie_test','1000:1199, 2000:2199, peaks','ties ties_new'),
 ('audit_extension','checks prior files',''),
 ('reviewer','2000:2199, 3000:4199, bootstrap 94','review_trials'),
 ('real_review','5000:5099 per dataset','real_trials')]
 records=[]
 for i,(name,seeds,outs) in enumerate(jobs):
  cwd=w/(FULL if i<6 else 'review')
  dest=cwd/'results' if i<6 else cwd
  files=[dest/(s if '.' in s else s+'.csv') for s in outs.split()]
  assert all(not p.exists() for p in files)
  cmd=[sys.executable,'-B',name+'.py']
  log=logs/(name+'.log')
  start=time.monotonic()
  rec=dict(script=name,cwd=cwd.relative_to(r).as_posix(),argv=cmd,seed_inclusive=seeds,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),before='all target files absent',log=log.relative_to(r).as_posix())
  print('Running',name,flush=True)
  with log.open('wb') as f:
   rc=subprocess.run(cmd,cwd=cwd,env={**os.environ,'PYTHONUTF8':'1','PYTHONNOUSERSITE':os.environ.get('PYTHONNOUSERSITE',''),'PYTHONPATH':'','PYTHONOPTIMIZE':''},stdout=f,stderr=subprocess.STDOUT).returncode
  rec.update(exit=rc,elapsed_s=round(time.monotonic()-start,4),outputs={p.relative_to(r).as_posix():sha(p) if p.exists() else None for p in files},warnings=[s for s in log.read_text(encoding='utf8',errors='replace').splitlines() if 'warning' in s.lower()])
  records.append(rec)
  (r/'ledger.json').write_text(json.dumps(records,indent=2))
  print(name,rc,rec['elapsed_s'],flush=True)
  check_sources(r)
  if rc or any(not p.is_file() or p.stat().st_size==0 for p in files):raise SystemExit(rc or 2)
 if __name__=='__main__':
  subprocess.run([sys.executable,'-B',str(Path(__file__).resolve().with_name('compare.py')),str(r)],check=True)
if __name__=='__main__':
 if len(sys.argv)!=2:raise SystemExit('python -B run.py NEW_RUN_DIRECTORY')
 r=Path(sys.argv[1])
 stage(Path(__file__).resolve().with_name('evidence.zip'),r)
 execute(r)
