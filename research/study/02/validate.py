"""Verify experimental design, raw arrays, event indexing and original reviewer parity."""
from run import *
from generator import draws,generate,replace
from collections import Counter
import tempfile,unittest

def rows(p):
    with p.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))

class Design(unittest.TestCase):
    def test_seed_cannot_select_family(self):
        for p in list(draws())[::19]:
            for seed in (0,3999,4000,4199,999999):
                q=replace(p,seed=seed)
                x,i,m=generate(q)
                self.assertEqual(x.shape,(p.N,p.D))
                self.assertEqual(len(set(i)),p.K)
                self.assertEqual((m['D'],m['spread'],m['noise_sd'],m['input_scale'],m['K'],m['normalized']),
                                 (p.D,p.spread,p.noise_sd,p.input_scale,p.K,p.normalized))
                self.assertEqual(len({tuple(v) for v in m['streams'].values()}),4)
                # Independently reconstruct the specified normal families from the stored keys.
                gen=lambda k:np.random.default_rng(m['streams'][k])
                centers=gen('centers').normal(size=(p.K,p.D))*p.spread
                if p.normalized:
                    centers-=centers.mean(0)
                    u,v=np.triu_indices(p.K,1)
                    # Each pairwise norm is formed before its square enters RMS.
                    norms=np.sqrt(((centers[u]-centers[v])**2).sum(1))
                    centers*=p.spread*np.sqrt(26)/np.sqrt(np.mean(norms**2))
                    # Independent squared-distance identity for the target geometry.
                    self.assertAlmostEqual(float(((centers[u]-centers[v])**2).sum(1).mean()),26*p.spread**2,places=11)
                intended=centers[gen('membership').integers(0,p.K,p.N)]+gen('noise').normal(size=x.shape)
                np.testing.assert_array_equal(intended,x)
                np.testing.assert_array_equal(gen('initialization').choice(p.N,p.K,replace=False),i)

    def test_reject_foreign_namespace(self):
        with self.assertRaises(AssertionError):generate(replace(next(draws()),problem_id='outside'))
        from generator import historical
        with self.assertRaises(ValueError):historical(9999999)

def verify(out):
    assert __debug__
    for line in (out/'source.sha256').read_text().splitlines():
        h,f=line.split('  ',1);assert sha(ROOT/f)==h
    meta={m['problem_id']:m for m in map(json.loads,(out/'problems.jsonl').read_text().splitlines())}
    assert len(meta)==1031
    counts=Counter((v['panel'],v['D'],v['spread']) for v in meta.values())
    for d in CFG['dimensions']:
        for s in CFG['spreads']:
            for name,number in [('primary',30),('normalized',30),('k5',10),('scale',15)]:
                assert counts[name,d,s]==number
    keys=set();ids=set()
    for m in meta.values():
        if m['panel'] in ('primary','k5'):
            assert m['input_sha'] not in ids;ids.add(m['input_sha'])
            for stream in m['streams'].values():
                key=tuple(stream)
                assert key not in keys and len(key)>1 and key[:3]==tuple(CFG['entropy'])
                keys.add(key)
        if m['panel'] in ('normalized','scale'):
            p=meta[m['problem_id'].rsplit('-',1)[0]]
            for field in ['noise_sha','membership_sha','initial_sha','streams']:assert m[field]==p[field]
            if m['panel']=='normalized':assert abs(m['rms_sep']-m['spread']*np.sqrt(26))<1e-12
            else:
                assert m['input_sha']==p['input_sha']
                if m['input_scale'] in (1/256,512):assert m['encoded_sha']==p['encoded_sha']
    assert len(keys)==1920 and len(ids)==480
    print('PASS: 12 x 30 primary, 12 x 30 normalized, 12 x 10 K5 and 60 x 3 scale variants. 480 independent draws, 1920 unique keys.',flush=True)
    rr=rows(out/'paired.csv');paired={(x['problem_id'],x['mode']):x for x in rr}
    assert len(paired)==len(rr)==len(meta)*9
    tr=rows(out/'trajectory.csv')
    assert len({(x['problem_id'],x['mode'],x['pass_id']) for x in tr})==len(tr)==len(meta)*45
    idx=rows(out/'events.csv')
    events={(x['problem_id'],x['event']):x for x in idx}
    assert len(events)==len(idx)
    for z in [x for x in rows(ROOT/'history/review_trials.csv') if int(x['seed']) in CFG['historical']]:
        row=paired['history-'+z['seed'],z['policy']]
        for k,l in [('rows_using_FP32','selected'),('mismatches','vs_continuous'),('differing_from_FP32_dist','vs_matched'),('local_disagreements','local')]:
            assert z[k]==row[l],(z,k,row)
        assert int(row['local'])-int(row['missed'])==int(z['locally_flagged'])
        assert float(row['relative_sse'])==float(z['relative_SSE'])
    for x in rows(ROOT/'history/ties.csv'):
        if x['case']=='1094' or x['case'].startswith('peak'):
            name='history-1094' if x['case']=='1094' else 'peak-'+x['case'][4:]
            assert int(x['flushed_coords'])==meta[name]['flushed']
            assert x['recomputed_rows']==paired[name,'ties']['selected']
            assert x['base_errors']==paired[name,'none']['vs_continuous']
            assert x['corrected_errors']==paired[name,'ties']['vs_continuous']
    print('PASS: archived reviewer values for five seeds, plus seed 1094 and all five peaks',flush=True)
    with tempfile.TemporaryDirectory() as td, ZipFile(out/'paths.zip') as paths:
        # The legacy import creates a results/ directory. Keep it off the evidence tree.
        shutil.copytree(ROOT/'history',Path(td)/'check')
        sys.path.insert(0,str(Path(td)/'check'))
        import reviewer as old
        assert len(paths.namelist())==len(meta)
        for j,(pid,m) in enumerate(meta.items()):
            with np.load(io.BytesIO(paths.read(pid+'.npz')),allow_pickle=False) as sample:
                a,x,i,ll,cc,sel=[sample[f] for f in ('input64','encoded','init','labels','centers','selections')]
            assert digest(a)==m['input_sha'] and digest(i)==m['initial_sha'] and digest(x)==m['encoded_sha']
            y,e,flush=old.prepare(a*m['input_scale'],'scaled')
            assert (e,flush)==(m['shift'],m['flushed']) and np.array_equal(y,x)
            assert ll.shape==(9,5,m['N']) and cc.shape==(9,6,m['K'],m['D'])
            for k,mode in enumerate(MODES):
                assert np.array_equal(cc[k,0],(a if k==0 else x)[i])
                row=paired[pid,mode]
                assert int(row['vs_matched'])==int((ll[k,-1]!=ll[-1,-1]).sum())
                assert int(row['vs_continuous'])==int((ll[k,-1]!=ll[0,-1]).sum())
                if mode in P:
                    l,c,calls,wrong,caught=old.trial(x,i,P[mode])
                    assert np.array_equal(l,ll[k,-1]) and np.array_equal(c,cc[k,-1]),(pid,mode)
                    assert calls==sel[k-4].sum()==int(row['selected']) and wrong==int(row['local']) and wrong-caught==int(row['missed'])
                    if mode!='all':
                        changed=np.argwhere(ll[k]!=ll[-1])
                        ev=events.get((pid,'first_vs_matched_'+mode))
                        assert (ev is None)==(len(changed)==0)
                        if ev:
                            t,r=changed[0];assert (int(ev['pass_id']),int(ev['row']))==(t+1,r)
                            assert np.array_equal(cc[k,t],cc[-1,t])
                elif mode in ('continuous','encoded'):
                    c,l,*_=old.run(a if k==0 else x,i,np.arange(len(x)),'fp64',64)
                    assert np.array_equal(l,ll[k,-1]) and np.array_equal(c,cc[k,-1])
            if j%200==0:print('Parity checked',j+1,flush=True)
    n=0
    with gzip.open(out/'events.jsonl.gz','rt') as f:
        for line in f:
            x=json.loads(line);n+=1
            assert x['chosen']==x['winners']['matched32' if x['selected'] else 'serial']
            assert all(v[-1]==w for v,w in zip(x['prefix16'],x['distances']['serial']))
            assert x['exact_winner']==int(np.argmin(x['exact_Q48']))
            assert x['gap']==int(x['top_codes'][1],16)-int(x['top_codes'][0],16)
    assert n==len(idx)
    print('PASS:',n,'event records, all first trajectory split IDs, 5155 original reviewer policy trials and 2062 FP64 references')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    if not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Design)).wasSuccessful():sys.exit(1)
    verify(Path(sys.argv[1]))
