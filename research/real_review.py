"""Sensitivity to starting centers on two fixed UCI datasets. No class labels used."""
from reviewer import *
with open(Path(__file__).parent/'real_trials.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('dataset seed mode retried mismatches differing_from_FP32_dist rel_SSE'.split())
    for name,a in datasets():
        if name=='overlap': continue
        x,e,_=prepare(a,'scaled')
        rows=[]
        for seed in range(5000,5100):
            init=np.random.default_rng(seed).choice(len(a),3,replace=False)
            _,r,s,_=run(a,init,np.arange(len(a)),'fp64',64)
            ref=trial(x,init,65536)[0]
            for code,m in [(-1,'none'),(0,'ties'),(1,'one_step'),(2,'two_steps'),(65536,'all')]:
                l,c,t,*_=trial(x,init,code)
                row=[name,seed,m,t,int((r!=l).sum()),int((ref!=l).sum()),((a-c[l]/2.**e)**2).sum()/s-1]
                w.writerow(row);rows.append(row)
        for i in range(5):
            print(name,rows[i][2],np.array([r[3:6] for r in rows[i::5]]).sum(0))
