"""Run before confirmation. Validate in disposable storage, never replace a seal."""
import sys,subprocess,tempfile,shutil,json
from pathlib import Path
from study import P,BASE,ORDER,design,digest
from generator import CFG,draws
files=['study.py','seal.py','protocol.md','ionosphere.csv','../03/policy.py','../02/model.py','../02/generator.py','../02/config.json']
def inputs():return {f:digest(P/f) for f in files}
if __name__=='__main__':
    assert __debug__
    initial=inputs()
    assert initial['ionosphere.csv']=='fd6dd7864b55d56dac0a1e6e24af9ccc35bf2555ac79af8ab9f3d1daa065ab83'
    keys=[tuple(BASE+[s['cell'],i,k]) for s in design() for i in s['repeats'] for k in ([3] if s['cell']==12 else range(4))]
    keys+=[tuple(BASE+[12,0,4])]+[tuple(BASE+[j,0,5]) for j in range(12)]
    assert len(keys)==len(set(keys))==4843
    assert all(len(k)>1 and k[0]!=CFG['entropy'][0] for k in keys)
    print('No shared stream keys with any scalar or DEV02. Unique keys',len(keys),flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);w=root/'04';w.mkdir()
        for f in files:
            dest=w/f;dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(P/f,dest)
        (w/'manifest.json').write_text('sentinel')
        # Instrument the normal development entry points in a copy.
        test="""import sys,runpy
from pathlib import Path
target=Path.cwd().parent
def track(event,args):
    if event!='open' or not isinstance(args[0],str):return
    f=Path(args[0]).resolve()
    assert not f.is_relative_to(target/'05'),f
    if f.is_relative_to(target) and args[1]:assert not set('wx+a')&set(args[1]),f
sys.addaudithook(track)
sys.argv=['study.py','dry']
runpy.run_path('study.py',run_name='__main__')
"""
        subprocess.run([sys.executable,'-B','-c',test],cwd=w,check=True)
        assert (w/'manifest.json').read_text()=='sentinel'
        result=subprocess.run([sys.executable,'-B','study.py','confirm','0'*64],cwd=w,capture_output=True)
        assert result.returncode!=0 and b'AssertionError' in result.stderr and not (root/'05').exists()
        print('PASS no results reads, lock writes or invalid-hash execution')
    assert initial==inputs()
    m=dict(base=BASE,order=ORDER,design=design(),candidate='tree2',control='two',primary_cell=11,
           budget_pct=1,bootstrap=10000,files=initial)
    with (P/'manifest.json').open('x',newline='\n') as h:json.dump(m,h,sort_keys=True)
    print('SHA256',digest(P/'manifest.json'))
