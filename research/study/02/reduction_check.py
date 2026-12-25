"""Second implementation of the balanced ablation using a zero-padded power-of-two tree.
Recheck against stored primary runs and already published, development-only stress cases."""
from analysis import *
import tempfile
def historical_stress(seed):
    assert 4000<=seed<4200
    g=np.random.default_rng(seed);d=64;n=192;k=int(g.choice([3,5]));scale=2**g.uniform(-8,9)
    centers=g.normal(size=(k,d))*.125
    a=centers[g.integers(0,k,n)]+g.normal(size=(n,d))
    return a,scale,g.choice(n,k,replace=False)

def verify(out,orig):
    trees={(r['problem_id']):r for r in rows(out/'reduction.csv') if r['order']=='tree'}
    archived={(int(x['seed']),x['policy']):x for x in rows(ROOT/'history/review_trials.csv')}
    def cases2():
        with ZipFile(out/'paths.zip') as paths:
            for m in map(json.loads,(out/'problems.jsonl').read_text().splitlines()):
                if m['panel'] not in ('primary','normalized','k5'):continue
                pid=m['problem_id']
                with np.load(io.BytesIO(paths.read(pid+'.npz')),allow_pickle=False) as z:
                    yield pid,m['panel'],z['encoded'],z['init'],z['labels'][8],z['labels'][7,-1]
        for seed in range(4000,4200):
            a,scale,init=historical_stress(seed);x,e,_=orig.prepare(a*scale,'scaled')
            full=orig.trial(x,init,65536)[0];serial=orig.trial(x,init,2)
            l,c,sel,wrong,caught=serial
            r=archived[seed,'two_steps']
            expect=tuple(int(r[k]) for k in ('rows_using_FP32','local_disagreements','locally_flagged','differing_from_FP32_dist','mismatches'))
            ref=orig.run(a,init,np.arange(192),'fp64',64)[1]
            assert expect==(sel,wrong,caught,int(sum(l!=full)),int(sum(l!=ref)))
            yield 'review-'+str(seed),'review_stress',x,init,np.expand_dims(full,0),l
    rec=[];first={}
    for pid,panel,x,init,control,ser in cases2():
        c=x[init].copy();calls=local=misses=0
        for t in range(5):
            sq=orig.half(orig.half(x[:,None,:]-c)**2)
            dim=x.shape[1]
            padded=np.zeros((len(x),len(c),1<<(dim-1).bit_length()))
            padded[:,:,:dim]=sq
            while padded.shape[2]>1:
                padded=orig.half(padded.reshape(len(x),len(c),-1,2).sum(axis=-1))
            d=padded[:,:,0]
            a,b=np.partition(d.astype('<f2').view('<u2').astype(int),1,axis=1)[:,:2].T
            flag=b-a<=2
            high=orig.distance(x,c,'fp32')[0]
            l=np.where(flag[:,None],high,d).argmin(1)
            wrong=l!=high.argmin(1)
            if wrong.any() and panel not in first:
                i=int(np.flatnonzero(wrong)[0])
                first[panel]=dict(problem_id=pid,pass_id=t+1,row=i,x=x[i].tolist(),centers=c.tolist(),
                    tree=d[i].tolist(),fp32=high[i].tolist(),gap=int(b[i]-a[i]),chosen=int(l[i]),control=int(high[i].argmin()))
            calls+=int(sum(flag));local+=int(sum(d.argmin(1)!=high.argmin(1)));misses+=int(sum(wrong))
            for j in range(len(c)):
                if (l==j).any():c[j]=orig.mean(x[l==j],'q',37)
            if panel=='primary':assert np.array_equal(l,control[t])
        gap=int(sum(l!=control[-1]))
        if pid in trees:
            assert (calls,local,misses,gap)==tuple(int(trees[pid][k]) for k in ['selected','local_wrong','missed','vs_matched'])
        rec.append(dict(problem_id=pid,panel=panel,D=dim,K=len(init),tree_selected=calls,
                        tree_wrong=local,tree_missed=misses,tree_final=gap,serial_final=int(sum(ser!=control[-1]))))
    write(out/'reduction_check.csv',rec)
    (out/'tree_misses.json').write_text(json.dumps(first,indent=2)+'\n')
    for panel in ['primary','normalized','k5','review_stress']:
        z=[x for x in rec if x['panel']==panel]
        print(panel,len(z),{k:sum(x[k] for x in z) for k in list(z[0])[4:]},
             'tree affected',sum(x['tree_final']>0 for x in z))
    assert len(rec)==1040 and sum(x['serial_final'] for x in z)==245
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    with tempfile.TemporaryDirectory() as tmp:
        td=Path(tmp)/'legacy';shutil.copytree(ROOT/'history',td)
        sys.path.insert(0,str(td))
        import reviewer
        verify(Path(sys.argv[1]),reviewer)
