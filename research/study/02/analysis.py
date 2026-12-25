"""Problem-level summaries, unpooled panels and matched contrasts."""
from run import *
from validate import rows
from collections import defaultdict,Counter
from model import state,trace
from statistics import mean
from itertools import product

def analyze(out):
    meta={x['problem_id']:x for x in map(json.loads,(out/'problems.jsonl').read_text().splitlines())}
    table={(r['problem_id'],r['mode']):r for r in rows(out/'paired.csv')}
    groups=defaultdict(list)
    for pid,m in meta.items():
        if m['panel'] in ('primary','normalized','k5'):groups[m['panel'],m['D'],m['spread']].append(pid)
    stage=defaultdict(Counter)
    for r in rows(out/'stages.csv'):
        stage[r['problem_id'],r['state']].update({k:int(v) for k,v in list(r.items())[3:]})
    gen=np.random.default_rng(CFG['bootstrap_seed'])
    grid=[];allm=[];st=[];bs={};contrast=[]
    for key,names in groups.items():
        panel,d,s=key
        base=dict(panel=panel,D=d,spread=s,problems=len(names),labels=192*len(names),passes_rows=960*len(names))
        a=lambda k,m:np.array([int(table[pid,m][k]) for pid in names])
        idx=gen.integers(0,len(names),(CFG['bootstrap_resamples'],len(names)))
        for mode in P:
            final=a('vs_matched',mode)
            data=dict(**base,mode=mode,vs_matched=int(final.sum()),affected=int((final>0).sum()),
                max_single=int(final.max()),pct=100*final.mean()/192,
                selected=a('selected',mode).sum(),selected_pct=100*a('selected',mode).mean()/960,
                local=a('local',mode).sum(),missed=a('missed',mode).sum(),
                vs_continuous=a('vs_continuous',mode).sum(),vs_encoded=a('vs_encoded',mode).sum(),
                mean_ari_matched=mean(float(table[n,mode]['ari_matched']) for n in names),
                mean_rel_sse=mean(float(table[n,mode]['relative_sse']) for n in names))
            allm.append(data)
            if mode!='two_steps':continue
            one=a('vs_matched','one_step')
            calc=final[idx].mean(1)*100/192
            lo,hi=np.quantile(calc,[.025,.975])
            for stat,v,den in [('final_pp',final,192),('local_miss_pp',a('missed',mode),960),('affected_pp',final>0,1)]:
                bs[panel,d,s,stat]=(v.mean()*100/den,v[idx].mean(1)*100/den)
            grid.append(dict(**data,lo_pct=lo,hi_pct=hi,without_worst_pct=(sum(final)-max(final))*100/(192*(len(names)-1)),
                mean_rms_separation=mean(meta[n]['rms_sep'] for n in names),
                mean_min_separation=mean(meta[n]['min_sep'] for n in names),
                mean_gap_median=mean(meta[n]['median_gap'] for n in names),
                one_errors=one.sum(),one_two_different=sum(meta[n]['one_vs_two'] for n in names),
                two_better=sum(one>final),tied=sum(one==final),two_worse=sum(one<final),
                **{k:sum(meta[n][k] for n in names) for k in ('input_effect','center_storage_effect','reciprocal_effect','fp32_effect','flushed')}))
        for mode in ('all','two_steps'):
            vals=Counter()
            for pid in names:vals.update(stage[pid,mode])
            st.append(dict(**base,state=mode,**vals))
    for panel,stat in product(('primary','normalized','k5'),('final_pp','local_miss_pp','affected_pp')):
        for title,weights in [
            ('D64-D4 at .125',[(64,.125,1),(4,.125,-1)]),
            ('D64-D4 at 1',[(64,1,1),(4,1,-1)]),
            ('spread .125-1 at 64',[(64,.125,1),(64,1,-1)]),
            ('spread .125-1 at 4',[(4,.125,1),(4,1,-1)]),
            ('corner interaction',[(64,.125,1),(4,.125,-1),(64,1,-1),(4,1,1)]),
            ('D64-D4 averaged over spreads',[(d,s,w/3) for d,w in [(64,1),(4,-1)] for s in CFG['spreads']]),
            ('spread .125-1 averaged over D',[(d,s,w/4) for s,w in [(.125,1),(1,-1)] for d in CFG['dimensions']])]:
            estimate,boot=[sum(bs[panel,d,s,stat][i]*w for d,s,w in weights) for i in (0,1)]
            lo,hi=np.quantile(boot,[.025,.975])
            contrast.append(dict(panel=panel,measure=stat,contrast=title,estimate=estimate,lo=lo,hi=hi))
    write(out/'cells.csv',grid);write(out/'modes.csv',allm);write(out/'stage_cells.csv',st);write(out/'contrasts.csv',contrast)
    scale=[];outliers=[];splits=[];features=[]
    with ZipFile(out/'paths.zip') as paths, gzip.open(out/'control_events.jsonl.gz','wt',encoding='utf8') as ctrl:
        for pid,m in meta.items():
            with np.load(io.BytesIO(paths.read(pid+'.npz')),allow_pickle=False) as z:
                lab=z['labels'];cc=z['centers'];x=z['encoded'];i=z['init'];a=z['input64']
            gain=m['input_scale']*2.**m['shift']
            # Changes along a sequence of isolated, full-trajectory controls.
            for left,right in [(0,1),(1,2),(2,3),(3,8),(6,7),(7,8)]:
                delta=lab[left]!=lab[right]
                if not delta.any():continue
                t,j=map(int,np.argwhere(delta)[0])
                splits.append(dict(problem_id=pid,from_mode=MODES[left],to_mode=MODES[right],pass_id=t+1,row=j,
                    from_label=lab[left,t,j],to_label=lab[right,t,j],pass_counts=' '.join(map(str,delta.sum(1))),
                    final_count=int(delta[-1].sum())))
            if m['panel']=='outlier':
                # Even when encoding destroys a distinction, store both pre- and post-encoding winners.
                ss=state(x,cc[-1,0]);idiff=np.flatnonzero((lab[0,0]!=lab[1,0])|(lab[0,0]!=lab[4,0]))
                j=int(idiff[0]) if len(idiff) else 1
                e=trace(x,cc[-1,0],a*gain,ss,j,'ties',lab[5,0,j],ss['gap'][j]==0)
                e.update(problem_id=pid,pass_id=1,original=a[:,0].tolist(),encoded=x[:,0].tolist(),
                         fp64_original_distances=((a[j]-a[i])**2).sum(1).tolist(),original_winner=int(lab[0,0,j]))
                ctrl.write(json.dumps(e)+'\n')
                outliers.append(dict(peak=m['seed'],shift=m['shift'],inputs_lost=m['flushed'],
                    **{mode:table[pid,mode]['vs_continuous'] for mode in ['encoded',*P]},
                    original_labels=''.join(map(str,lab[0,-1])),tie_labels=''.join(map(str,lab[5,-1]))))
            if m['panel']=='scale' or (m['panel']=='primary' and m['seed']<CFG['scale_repeats']):
                orig=pid.split('-scale')[0]
                scale.append(dict(problem_id=pid,source=orig,D=m['D'],spread=m['spread'],factor=m['input_scale'],
                    shift=m['shift'],same_encoded=int(meta[orig]['encoded_sha']==m['encoded_sha']),
                    **{mode:table[pid,mode]['vs_matched'] for mode in ['none','one_step','two_steps']},
                    two_vs_continuous=table[pid,'two_steps']['vs_continuous'],selected=table[pid,'two_steps']['selected']))
            if m['panel']=='primary':
                for t in range(5):
                    # Record every miss, including those after a trajectory has already diverged.
                    if not stage[pid,'two_steps']['missed']:break
                    ss=state(x,cc[7,t]);w=ss['winners']
                    for j in np.flatnonzero(lab[7,t]!=w['matched32']):
                        assert ss['gap'][j]>2
                        features.append(dict(problem_id=pid,pass_id=t+1,row=j,gap=ss['gap'][j],
                            **{k:v[j] for k,v in w.items()},differences_this_pass=int((lab[7,t]!=lab[8,t]).sum()),
                            final_vs_matched=table[pid,'two_steps']['vs_matched']))
    write(out/'trajectory_splits.csv',splits);write(out/'scale.csv',scale);write(out/'outliers.csv',outliers);write(out/'primary_misses.csv',features)
    assert len(features)==sum(r['missed'] for r in grid if r['panel']=='primary')
    with gzip.open(out/'events.jsonl.gz','rt') as fi:
        for line in fi:
            e=json.loads(line)
            if e['problem_id']=='history-4005' and e['event'] in ('two_missed','two_repaired'):
                (out/(e['event']+'.json')).write_text(json.dumps(e,indent=2)+'\n')
    for r in grid:
        if r['panel']=='primary':print(r['D'],r['spread'],r['vs_matched'],r['affected'],r['max_single'],r['one_errors'])
    for r in contrast:
        if r['measure']=='final_pp' and r['panel']!='k5':print(*r.values())
    for factor in [1,*CFG['scale_factors']]:
        rs=[r for r in scale if r['factor']==factor]
        print('scale',factor,len(rs),*[sum(int(r[k]) for r in rs) for k in ('same_encoded','none','one_step','two_steps','two_vs_continuous','selected')])
    print('PASS: derived tables complete')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    analyze(Path(sys.argv[1]))
