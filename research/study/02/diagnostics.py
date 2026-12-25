"""Development-only reduction ablations, direct-scale control and trace replay."""
from analysis import *
from model import half,update,tree,serial,fp_distance
def diag(out):
    meta={x['problem_id']:x for x in map(json.loads,(out/'problems.jsonl').read_text().splitlines())}
    reduction=[];raw=[];top=[];edges=[];differences=[]
    with ZipFile(out/'paths.zip') as paths:
        for pid,m in meta.items():
            if m['panel'] not in ('primary','scale','outlier'):continue
            with np.load(io.BytesIO(paths.read(pid+'.npz')),allow_pickle=False) as z:
                a,x,i,ll,cc,mask=[z[k] for k in ('input64','encoded','init','labels','centers','selections')]
            if m['panel'] in ('scale','outlier') or m['seed']<CFG['scale_repeats']:
                # Unshifted no-retry reference using the full-range Q24 width.
                y=half(a*m['input_scale']);c=y[i].copy()
                hits=0
                for t in range(5):
                    d=serial(half(half(y[:,None,:]-c)**2))
                    hits+=int((d==65504).sum())
                    l=d.argmin(1)
                    for j in range(len(c)):
                        b=y[l==j]
                        if not len(b):continue
                        pref=(b*2**24).astype('i8').cumsum(axis=0)
                        assert pref.min()>=-2**48 and pref.max()<2**48
                        r=((1<<24)+len(b)//2)//len(b)
                        # Large unshifted products require Python integers.
                        c[j]=half(np.array([(int(v)*r>>24)/2**24 for v in pref[-1]]))
                raw.append(dict(problem_id=pid,factor=m['input_scale'],panel=m['panel'],caps=hits,
                     distances=m['N']*m['K']*5,raw_vs_continuous=int(sum(l!=ll[0,-1])),
                     scaled_vs_continuous=int(sum(ll[4,-1]!=ll[0,-1]))))
            if m['panel']!='primary':continue
            diff=ll[6]!=ll[7]
            differences.append(dict(problem_id=pid,one_vs_matched=int(sum(ll[6,-1]!=ll[8,-1])),
                two_vs_matched=int(sum(ll[7,-1]!=ll[8,-1])),one_vs_two=int(diff[-1].sum()),
                selections_one=int(mask[2].sum()),selections_two=int(mask[3].sum()),
                first_pass=int(np.argwhere(diff)[0,0]+1) if diff.any() else '',
                first_row=int(np.argwhere(diff)[0,1]) if diff.any() else ''))
            for mode in ('serial','tree'):
                c=x[i].copy();selected=wrong=missed=0
                for t in range(5):
                    sq=half(half(x[:,None,:]-c)**2)
                    d=serial(sq) if mode=='serial' else tree(sq)
                    rank=np.sort(d.astype('f2').view('u2').astype('i4'),axis=1)
                    flag=rank[:,1]-rank[:,0]<=2
                    lo=d.argmin(1);hi=fp_distance(x,c,'f4').argmin(1)
                    l=np.where(flag,hi,lo)
                    selected+=int(flag.sum());wrong+=int((lo!=hi).sum());missed+=int((l!=hi).sum())
                    if mode=='serial':
                        assert np.array_equal(l,ll[7,t]) and np.array_equal(flag,mask[3,t])
                        assert np.array_equal(c,cc[7,t])
                        new=tree(sq).argmin(1)
                        edges.append(dict(problem_id=pid,pass_id=t+1,serial_wrong=int((lo!=hi).sum()),
                            repaired=int(((lo!=hi)&(new==hi)).sum()),introduced=int(((lo==hi)&(new!=hi)).sum()),
                            balanced_wrong=int((new!=hi).sum())))
                    c=update(x,c,l,'two_steps')
                reduction.append(dict(problem_id=pid,D=m['D'],spread=m['spread'],order=mode,
                    depth=m['D']-1 if mode=='serial' else (m['D']-1).bit_length(),selected=selected,
                    local_wrong=wrong,missed=missed,vs_matched=int((l!=ll[8,-1]).sum()),
                    vs_continuous=int((l!=ll[0,-1]).sum()),vs_serial=int((l!=ll[7,-1]).sum())))
    write(out/'reduction.csv',reduction);write(out/'balanced_local.csv',edges)
    write(out/'scale_direct.csv',raw);write(out/'one_vs_two.csv',differences)
    for mode in ('serial','tree'):
        items=[r for r in reduction if r['order']==mode]
        print(mode,{k:sum(x[k] for x in items) for k in ['selected','local_wrong','missed','vs_matched','vs_continuous']})
        for d in CFG['dimensions']:
            z=[x for x in items if x['D']==d]
            print(d,sum(x['vs_matched'] for x in z),sum(x['selected'] for x in z))
    print('local',{k:sum(x[k] for x in edges) for k in list(edges[0])[2:]})
    v=np.array([r['vs_matched'] for r in reduction]).reshape(-1,2)
    print('tree W/T/L',sum(v[:,0]>v[:,1]),sum(v[:,0]==v[:,1]),sum(v[:,0]<v[:,1]))
    for s in [1,*CFG['scale_factors']]:
        z=[r for r in raw if r['factor']==s and r['panel']!='outlier']
        print('direct vs scaled',s,len(z),sum(x['raw_vs_continuous'] for x in z),sum(x['scaled_vs_continuous'] for x in z))
    for r in differences:
        if r['two_vs_matched']>r['one_vs_matched']:print('worse',r)
    assert len(differences)==360 and len(reduction)==720 and len(raw)==245
    with gzip.open(out/'events.jsonl.gz','rt') as f:
        for line in f:
            e=json.loads(line)
            if (e['problem_id'],e['event']) in [('DEV02-D64-S0125-K3-R11','two_missed'),
                    ('DEV02-D64-S0125-K3-R11','one_vs_two_trajectory'),('history-3586','two_missed')]:
                (out/(e['problem_id']+'-'+e['event']+'.json')).write_text(json.dumps(e,indent=2)+'\n')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    diag(Path(sys.argv[1]))
