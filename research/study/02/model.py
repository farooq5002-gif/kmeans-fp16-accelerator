"""Five-pass audit. The archived reviewer is never imported into the new numerical model."""
import numpy as np
from generator import CFG
P=CFG['policies']
MODES=['continuous','encoded','direct_mean','q64',*P]
M=65504.
Q=2**24

def rounded(x):
    return np.clip(x,-M,M).astype('f2').astype('f8')

def half(x):
    x=rounded(x)
    return np.where(abs(x)<2**-14,0.,x)

def update(x,c,l,mode):
    out=c.copy()
    for j in range(len(c)):
        a=x[l==j]
        n=len(a)
        if not n: continue
        if mode in ('continuous','encoded'):
            out[j]=a.mean(axis=0)
        elif mode=='direct_mean':
            out[j]=half(a.mean(axis=0))
        else:
            pref=np.rint(a*Q).astype('i8').cumsum(axis=0)
            assert pref.min()>=-(1<<36) and pref.max()<(1<<36)
            recip=(Q+n//2)//n
            out[j]=half((pref[-1]*recip >> 24)/Q)
    return out

def fp_distance(x,c,dtype):
    diff=x.astype(dtype)[:,None,:]-c.astype(dtype)
    return (diff**2).sum(2)

def serial(squares,history=False):
    state=squares[...,0]
    saved=[state] if history else None
    for i in range(1,squares.shape[-1]):
        state=half(state+squares[...,i])
        if history:saved.append(state)
    return np.stack(saved,axis=-1) if history else state

def tree(sq):
    while sq.shape[-1]>1:
        n=sq.shape[-1]
        combined=half(sq[...,:n-1:2]+sq[...,1:n:2])
        sq=np.concatenate((combined,sq[...,-1:]),axis=-1) if n%2 else combined
    return sq[...,0]

def state(x,c):
    raw=x[:,None,:]-c
    sub=half(raw)
    before=rounded(sub**2)
    sq=half(sub**2)
    d=serial(sq)
    assert np.isfinite(d).all() and not np.signbit(d).any()
    codes=d.astype('f2').view('u2').astype('i4')
    pair=np.argsort(codes,axis=1,kind='stable')[:,:2]
    top=np.take_along_axis(codes,pair,axis=1)
    gap=top[:,1]-top[:,0]
    d32=fp_distance(x,c,'f4')
    d64=(raw**2).sum(2)
    stages={'stored64':d64,'sub16':(sub**2).sum(2),'square_rne':before.sum(2),
            'square_ftz':sq.sum(2),'serial':d,'balanced':tree(sq),'matched32':d32}
    winners={name:v.argmin(1) for name,v in stages.items()}
    return dict(dist=stages,winners=winners,codes=codes,pair=pair,gap=gap,
                square_flushes=int(((sub!=0)&(sq==0)).sum()),sub_flushes=int(((raw!=0)&(sub==0)).sum()),
                caps=int((d==M).sum()))

def trace(x,c,unrounded,s,i,policy,chosen,selected):
    """Reconstruct all feature operations for a single row at one shared state."""
    delta=x[i]-c
    sub=half(delta)
    square=sub**2
    sq=half(square)
    prefix=serial(sq,True)
    assert np.array_equal(prefix[:,-1],s['dist']['serial'][i])
    # A scaled stored coordinate is an exact integer multiple of 2^-24.
    exact=[sum((int(u*Q)-int(v*Q))**2 for u,v in zip(x[i],center)) for center in c]
    best=min(range(len(c)),key=exact.__getitem__)
    def floats(a):return np.asarray(a,dtype=float).tolist()
    def codes(v):return ['0x%04x'%int(k) for k in v]
    return dict(policy=policy,row=int(i),chosen=int(chosen),selected=bool(selected),
        candidates=s['pair'][i].tolist(),top_codes=codes(s['codes'][i,s['pair'][i]]),
        gap=int(s['gap'][i]),codes=codes(s['codes'][i]),x=floats(x[i]),before_encoding=floats(unrounded[i]),
        input_flush=((unrounded[i]!=0)&(x[i]==0)).tolist(),centers=floats(c),
        distances={k:floats(v[i]) for k,v in s['dist'].items()},
        winners={k:int(v[i]) for k,v in s['winners'].items()},exact_Q48=exact,exact_winner=best,
        exact_tied_ids=[j for j,n in enumerate(exact) if n==exact[best]],
        subtraction=floats(sub),exact_delta=floats(delta),sub_flush=((delta!=0)&(sub==0)).tolist(),
        exact_square_of_sub=floats(square),square16=floats(sq),square_rounded_zero=((sub!=0)&(rounded(square)==0)).tolist(),
        square_subnormal_flushed=((rounded(square)!=0)&(sq==0)).tolist(),square_lost=((sub!=0)&(sq==0)).tolist(),
        cap_hit=(prefix==M).tolist(),prefix16=floats(prefix),prefix64_on_sq16=floats(sq.cumsum(1)),
        prefix64_on_stored=floats((delta**2).cumsum(1)),prefix32_serial_diagnostic=floats(
            ((x[i].astype('f4')-c.astype('f4'))**2).cumsum(1,dtype='f4')))

def ari(a,b):
    m=np.zeros((int(max(a))+1,int(max(b))+1),dtype='i8')
    np.add.at(m,(a,b),1)
    pairs=lambda t:float((t*(t-1)).sum())/2
    u,v=pairs(m.sum(0)),pairs(m.sum(1))
    exp=u*v/(len(a)*(len(a)-1)/2)
    return (pairs(m)-exp)/((u+v)/2-exp) if (u+v)/2!=exp else 1.

def evaluate(a,init,meta):
    raw=a*meta['input_scale']
    peak=float(np.abs(raw).max())
    shift=3-int(np.ceil(np.log2(peak))) if peak else 0
    gain=meta['input_scale']*2.**shift
    unrounded=np.ldexp(raw,shift)
    x=half(unrounded)
    assert abs(x).max()<=8
    pid=meta['problem_id']
    meta.update(shift=shift,flushed=int(((raw!=0)&(x==0)).sum()),initial_ids=init.tolist())
    paths={m:[(a if m=='continuous' else x)[init]] for m in MODES}
    labels={m:[] for m in MODES}
    masks={m:[] for m in P}
    counters={m:[] for m in P}
    events={};passrows=[];steps=[];gaps=[]
    def capture(kind,m,mask,t,s):
        if kind in events or not mask.any():return
        i=int(np.flatnonzero(mask)[0])
        rec=trace(x,paths[m][t-1],unrounded,s,i,m,labels[m][-1][i],masks[m][-1][i])
        rec.update(problem_id=pid,event=kind,pass_id=t,labels_same_pass={j:int(labels[j][-1][i]) for j in MODES})
        events[kind]=rec
    for t in range(1,CFG['passes']+1):
        active={}
        for m in MODES:
            v=a if m=='continuous' else x
            c=paths[m][-1]
            if m not in P:
                l=fp_distance(v,c,'f8').argmin(1)
            else:
                key=c.tobytes()
                if key not in active:active[key]=state(x,c)
                s=active[key]
                low=s['winners']['serial'];high=s['winners']['matched32']
                mask=s['gap']<=P[m]
                l=np.where(mask,high,low)
                masks[m].append(mask)
                counters[m].append([int(mask.sum()),int((low!=high).sum()),int((l!=high).sum())])
            labels[m].append(l)
            paths[m].append(update(v,c,l,m))
        for m in P:
            s=active[paths[m][-2].tobytes()]
            w=s['winners'];lo=w['serial'];hi=w['matched32'];l=labels[m][-1];full=labels['all'][-1]
            if m=='all':
                capture('first_local','all',lo!=hi,t,s)
                capture('first_one_two','all',
                        (lo!=hi)&(s['gap']==2),t,s)
                capture('first_tie_repair_at_control','all',(lo!=hi)&(s['gap']==0),t,s)
                gaps.extend(s['gap'].tolist())
            if m=='two_steps':
                capture('two_missed',m,l!=hi,t,s)
                capture('two_repaired',m,(lo!=hi)&(l==hi),t,s)
                capture('one_vs_two_trajectory',m,labels['one_step'][-1]!=l,t,s)
            if m!='all':capture('first_vs_matched_'+m,m,l!=full,t,s)
            # At the all-row state, count adjacent ablation changes and local missed decisions.
            if m in ('all','two_steps'):
                miss=(lo!=hi)&(s['gap']>2)
                chain=['stored64','sub16','square_rne','square_ftz','serial']
                edges=np.stack([w[u]!=w[v] for u,v in zip(chain,chain[1:])])
                stages=dict(problem_id=pid,pass_id=t,state=m,rows=len(x),
                      caps=s['caps'],square_losses=s['square_flushes'],sub_losses=s['sub_flushes'],
                      fp32_vs_stored64=int((hi!=w['stored64']).sum()),local=int((lo!=hi).sum()),
                      missed=int(miss.sum()),balanced_wrong=int((w['balanced']!=hi).sum()),
                      balanced_repairs=int((miss&(w['balanced']==hi)).sum()),
                      multi_edge_miss=int((miss&(edges.sum(0)>1)).sum()),
                      serial_only_miss=int((miss&edges[3]&(edges.sum(0)==1)&(hi==w['stored64'])).sum()),
                      wide_sum_repairs=int((miss&(w['square_ftz']==hi)).sum()))
                for name,edge in zip(['sub','square','flush','sum'],edges):
                    stages[name+'_flip']=int(edge.sum());stages[name+'_flip_on_miss']=int((miss&edge).sum())
                steps.append(stages)
        for m in MODES:
            post=paths[m][-1]
            fac=1 if m=='continuous' else gain
            prev=paths[m][-2]
            passrows.append(dict(problem_id=pid,pass_id=t,mode=m,
                diff_matched=int((labels[m][-1]!=labels['all'][-1]).sum()),
                diff_continuous=int((labels[m][-1]!=labels['continuous'][-1]).sum()),
                diff_encoded=int((labels[m][-1]!=labels['encoded'][-1]).sum()),
                pre_diff_centers=int((prev/fac!=paths['all'][-2]/gain).sum()),
                post_diff_centers=int((post/fac!=paths['all'][-1]/gain).sum()),
                max_center_delta=float(abs(post/fac-paths['all'][-1]/gain).max()),
                vs_previous_pass=int((labels[m][-1]!=labels[m][-2]).sum()) if t>1 else '',
                **dict(zip(['selected','local','missed'],counters[m][-1] if m in P else ['','','']))))
    labels={m:np.stack(v) for m,v in labels.items()}
    out=[]
    ref=labels['continuous'][-1]
    sse64=float(((a-paths['continuous'][-1][ref])**2).sum())
    for m in MODES:
        l=labels[m][-1];fac=1 if m=='continuous' else gain
        cost=float(((a-paths[m][-1][l]/fac)**2).sum())
        out.append(dict(problem_id=pid,panel=meta['panel'],D=meta['D'],K=meta['K'],N=len(x),
            spread=meta['spread'],scale=meta['input_scale'],mode=m,
            **dict(zip(['selected','local','missed'],np.sum(counters[m],axis=0).tolist() if m in P else ['','',''])),
            vs_matched=int((l!=labels['all'][-1]).sum()),vs_continuous=int((l!=ref).sum()),
            vs_encoded=int((l!=labels['encoded'][-1]).sum()),ari_matched=ari(l,labels['all'][-1]),
            ari_continuous=ari(l,ref),sse=cost,sse64=sse64,relative_sse=cost/sse64-1 if sse64 else '',absolute_sse_difference=cost-sse64))
    total=lambda m,n:int((labels[m][-1]!=labels[n][-1]).sum())
    meta.update(median_gap=float(np.median(gaps)),p01_gap=float(np.quantile(gaps,.01)),min_gap=int(min(gaps)),
        input_effect=total('encoded','continuous'),center_storage_effect=total('direct_mean','encoded'),
        reciprocal_effect=total('q64','direct_mean'),fp32_effect=total('all','q64'),
        one_vs_two=total('one_step','two_steps'),one_only_retries=int((np.array(masks['one_step'])&~np.array(masks['two_steps'])).sum()),
        two_only_retries=int((np.array(masks['two_steps'])&~np.array(masks['one_step'])).sum()))
    arrays=dict(input64=a,encoded=x,init=init,labels=np.stack(list(labels.values())).astype('u1'),
        centers=np.stack(list(paths.values())),selections=np.stack(list(masks.values())))
    return meta,out,passrows,steps,list(events.values()),arrays
