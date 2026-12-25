"""Run the Task 02 development design and retain all inputs, all trajectories and first events."""
import sys,os,platform,datetime,subprocess,hashlib,shutil,time,io,json,csv,gzip
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from generator import CFG,ROOT,cases,digest
from model import MODES,P,evaluate

def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(files):
    return ''.join(sha(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in sorted(files))
def work(data):
    a,i,meta=data
    meta.update(input_sha=digest(a),initial_sha=digest(i))
    results=evaluate(a,i,meta)
    arrays=results[-1]
    meta.update(encoded_sha=digest(arrays['encoded']))
    buf=io.BytesIO()
    np.savez_compressed(buf,**arrays)
    return *results[:-1],buf.getvalue()

def main(out):
    if not __debug__ or sys.flags.optimize:raise ValueError('Assertions required')
    assert sha(ROOT/'history/reviewer.py')=='2560659623cd1360bb143812b81ecdfE85b1ab17a508b112856b7a34508fa675'.lower()
    out.mkdir(parents=True,exist_ok=False)
    inputs=[ROOT/f for f in ('run.py','config.json','generator.py','model.py')]+[p for p in (ROOT/'history').rglob('*') if p.is_file()]
    before=manifest(inputs)
    (out/'source.sha256').write_text(before)
    now=time.monotonic()
    cfg=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=sys.version,
        numpy=np.__version__,platform=platform.platform(),assertions=__debug__,workers=4,
        modes=MODES,policy_order=list(P),namespace=CFG['namespace'],simulators={k:shutil.which(k) for k in ['iverilog','vvp','vivado']})
    (out/'environment.json').write_text(json.dumps(cfg,indent=2))
    print(json.dumps(cfg),flush=True)
    problems=[];paired=[];trajectory=[];stage=[];index=[]
    with ProcessPoolExecutor(max_workers=4) as pool, ZipFile(out/'paths.zip','x') as store, gzip.open(out/'events.jsonl.gz','wt',encoding='utf8') as ev:
        for j,(meta,rows,passes,steps,events,arr) in enumerate(pool.map(work,cases(),chunksize=2,buffersize=16)):
            pid=meta['problem_id']
            store.writestr(pid+'.npz',arr)
            for e in events:
                ev.write(json.dumps(e,allow_nan=False,separators=(',',':'))+'\n')
                index.append({k:e[k] for k in ['problem_id','event','policy','pass_id','row','gap','selected','chosen','exact_winner']}|
                             dict(fp16=e['winners']['serial'],fp32=e['winners']['matched32'],code1=e['top_codes'][0],code2=e['top_codes'][1]))
            problems.append(meta);paired.extend(rows);trajectory.extend(passes);stage.extend(steps)
            if j%60==0:print(j+1,pid,round(time.monotonic()-now,2),'seconds',flush=True)
    assert len({r['problem_id'] for r in problems})==len(problems)
    with (out/'problems.jsonl').open('w',encoding='utf8') as f:
        for item in problems:f.write(json.dumps(item,allow_nan=False)+'\n')
    write(out/'paired.csv',paired);write(out/'trajectory.csv',trajectory);write(out/'stages.csv',stage);write(out/'events.csv',index)
    assert before==manifest(inputs)
    print('COMPLETE',len(problems),'cases',len(paired),'mode rows',len(trajectory),'trajectory rows',len(index),'events',round(time.monotonic()-now,2),'seconds')
if __name__=='__main__':main(Path(sys.argv[1]))
