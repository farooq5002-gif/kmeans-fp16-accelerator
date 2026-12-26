"""Create deterministic full-system and reranker parity checks. Use a new output path."""
from build import build,P
import numpy as np,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(P.parent/'03'))
from policy import encode,half,update,fp_distance,low,trigger
Q=1<<24
def bits(x):return x.astype('f2').view('u2')
def bounded(x):
    if not np.isfinite(x).all() or len(x)>256 or abs(x).max()>8:raise ValueError('outside 37 bit contract')
    return half(x)
def pack(v,w):
    return ''.join(f'{int(k)%2**w:0{(w+3)//4}x}' for k in np.asarray(v).flatten()[::-1])
def emit(f,items):
    f.write_text('\n'.join(items)+'\n')
def trace(folder,x,centers,mode,se,early,iterations):
    emit(folder/'x.mem',[pack(r,16) for r in bits(x).ravel()])
    emit(folder/'c.mem',[pack(r,16) for r in bits(centers).ravel()])
    records=[];posts=[];n=len(x);repairs=requests=0
    for t in range(iterations):
        policy=['never','tree2','always'][mode]
        dist=low(x,centers,policy)
        mask=trigger(dist,x.shape[1],policy);hi=fp_distance(x,centers,'f4')
        y=np.where(mask,hi.argmin(1),dist.argmin(1))
        repairs+=int((y!=dist.argmin(1)).sum());requests+=int(mask.sum())
        sums=np.zeros((3,x.shape[1]),'i8');cnt=np.zeros(3,int);sse=0
        for i,label in enumerate(y):
            sums[label]+=np.rint(x[i]*Q).astype('i8');cnt[label]+=1
            assert sums.min()>=-2**36 and sums.max()<2**36
            if se:sse+=int(dist[i,label]*Q)
            # 3 x 64-bit FP32 diagnostics, 3*D x 40-bit signed sums,
            # 3 x 12-bit counts, 64-bit SSE and 8-bit request/ID.
            records.append(pack(np.ldexp(hi[i].astype(float),48).astype('i8'),64)+
              pack(sums,40)+pack(cnt,12)+pack([sse],64)+pack([int(mask[i])*4+label],8))
        new=update(x,centers,y,'tree2')
        posts.append(pack(bits(new),16))
        if early and np.array_equal(new,centers):break
        centers=new
    emit(folder/'gold.mem',records);emit(folder/'means.mem',posts)
    return len(posts),requests,repairs

def wide_cases(root):
    from generator import draws,generate as sample
    for d in (13,64):
        problem=next(p for p in draws() if p.panel=='primary' and p.D==d and p.spread==.125 and p.seed==0)
        a,init,_=sample(problem)
        x,shift=encode(a)
        assert x.shape==(192,d)
        for mode in (0,1,2):
            name=f'd{d}_m{mode}'
            folder=root/name
            folder.mkdir()
            passes,requests,repairs=trace(folder,x,x[init],mode,0,0,5)
            assert passes==5 and (mode!=0 or requests==0) and (mode!=2 or requests==960)
            print('FIXTURE',problem.problem_id,name,'shift',shift,'requests',requests,'repairs',repairs)
            yield name,192,mode,0,0,passes,requests,repairs,d,5

def generate(root):
    assert 256*8*Q==1<<35 and ((1<<35)-1)<256*8*Q<1<<36
    for bad in [np.zeros((257,2)),np.array([[8.001]]),np.array([[np.nan]])]:
        try:bounded(bad)
        except ValueError:pass
        else:raise AssertionError('accepted invalid host input')
    for peak in (0,2,8,128,8192):
        x,s=encode(np.array([[0.,float(peak)]]))
        assert x.max()==(8 if peak else 0)
    runs=[]
    for name,v,c in [
        ('plus',[8]*256,[8,8,-8]),('minus',[-8]*256,[-8,-8,8]),
        ('cancel',[8,-8]*128,[0,0,0]),('zero',[0]*256,[0,0,0]),
        ('negative',[-8,-4,-2]*85+[-1],[-4,-4,8]),
        ('clean',[-4,0,4]*85+[-4],[-4,0,4]),
        ('mixed',[0,0,2,-2,0],[-1,1,5]),
        ('repair',[0,.009,.011,.001,0],[.004,0,2])]:
        for mode,se,early in ([(1,0,0),(1,1,0),(1,0,1),(1,1,1),(0,1,0),(2,1,0)] if name in ('mixed','zero') else [(1,1,0)]):
            case=f'{name}_{mode}{se}{early}';folder=root/case;folder.mkdir()
            x=bounded(np.column_stack((v,np.zeros(len(v)))))
            centers=bounded(np.column_stack((c,np.zeros(3))))
            n=len(x)
            passes,requests,repairs=trace(folder,x,centers,mode,se,early,3)
            runs.append((case,n,mode,se,early,passes,requests,repairs))
    assert any(r[-1]>0 for r in runs)
    emit(root/'cases.csv',['id,N,mode,SSE,early,passes,requests,repairs']+[','.join(map(str,r)) for r in runs])
    g=np.random.default_rng(90305)
    for d in (4,13,32,64):
        cases=[]
        for _ in range(48):
            v=half(g.uniform(-8,8,(4,d))*np.exp2(-g.integers(0,15,(4,d))))
            dist=fp_distance(v[:1],v[1:],'f4')[0]
            cases.append(pack(np.ldexp(dist.astype(float),48).astype('i8'),64)+pack(bits(v),16))
        emit(root/f'fp{d}.mem',cases)
    print('PASS host bounds and width, generated',len(runs),'system fixtures and 192 FP32 vectors',flush=True)
    return runs
def run(root,simulate):
    build(root)
    def call(*args,cwd=root):
        print('RUN',*args,flush=True)
        subprocess.run(args,cwd=cwd,check=True,timeout=180)
    call(sys.executable,'-B','rtl_check.py','--generate')
    assert len(list((root/'fixtures').glob('*.sv')))==26
    runs=generate(root)
    matrix=list(wide_cases(root))
    if not simulate:return
    call('iverilog','-V');call('vvp','-V')
    call(sys.executable,'-B','rtl_check.py')
    src=[str(f) for f in sorted((root/'rtl').glob('*.v'))]+[str(root/'study_top.sv'),str(root/'retry.sv'),str(P/'test.sv')]
    for d in (4,13,32,64):
        call('iverilog','-g2012','-s','fpcheck',f'-Pfpcheck.D={d}','-o','sim',*src)
        call('vvp','sim')
    for case,n,mode,se,early,passes,requests,repairs,d,iters in [(*r,2,3) for r in runs]+matrix:
        params=[f'-Pcheck.{k}={v}' for k,v in zip(('N','MODE','SSE','EARLY','PASSES','REQ','D','ITERS'),(n,mode,se,early,passes,requests,d,iters))]
        call('iverilog','-g2012','-s','check',*params,'-o','sim',*src,cwd=root/case)
        call('vvp','sim',cwd=root/case)
    print('PASS 26 legacy benches, 192 FP32 rows,',len(runs),'D2 system cases and',len(matrix),'D13/D64 system cases')
if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ('generate','simulate')
    run(Path(sys.argv[1]).resolve(),sys.argv[2]=='simulate')
