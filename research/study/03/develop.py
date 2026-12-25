"""Run from 03 with python -B develop.py fresh. Fresh must not exist."""
from policy import *
import csv,hashlib,json
from concurrent.futures import ProcessPoolExecutor

def write(f,rows):
    with f.open('x',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)

def check():
    def bits(*b):return np.array([b],'u2').view('f2').astype(float)
    assert trigger(bits(0x3bff,0x3c01),13,'two')[0]
    assert not trigger(bits(0x3bff,0x3c01),13,'one')[0]
    assert trigger(bits(0,0),4,'equal')[0] and trigger(bits(0,0x7bff),64,'interval')[0]
    for z in [-0.,-1.,np.inf,np.nan,2**-23]:
        try:trigger(np.array([[z,1.]]),4,'two')
        except ValueError:pass
        else:raise AssertionError(z)
    x=np.zeros((1,4))
    for m in MODES:
        assert audit(x,x,m)[1][0]==(m=='always')
        assert audit(x,np.vstack((x,x)),m)[0][0]==0
    # Three individually lost squares beat one surviving square in exact arithmetic.
    c=half(np.array([[.007,.007,.007,0.],[.009,0.,0.,0.]]))
    for m in ['two','dim','tree2']:
        y,r,hi,d=audit(x,c,m)
        assert not r[0] and y[0]==0 and hi[0]==1
    assert audit(x,c,'interval')[0][0]==1
    print('fixed-gap counterexample',c.tolist(),d.tolist(),fp_distance(x,c,'f4').tolist())
    c=np.array([[1.,2**-14,0.,0.],[1.,0.,0.,0.]])
    assert fp_distance(x,c,'f4').argmin()==0 and fp_distance(x,c,'f8').argmin()==1
    print('PASS: boundary checks, duplicate centers, single center and FP32 tie')

def run(p):
    a,init,meta=generate(p)
    x,_=encode(a)
    results=[]
    for mode in ('always',)+MODES[:-1]:
        c=x[init];s=Selective();miss=selected=nonempty=0
        for t in range(5):
            y,r=s.assign(x,c,mode)
            v,q,h,d=audit(x,c,mode)
            assert np.array_equal(y,v) and np.array_equal(r,q)
            miss+=int((y!=h).sum());selected+=int(r.sum());nonempty+=int(r.any())
            if mode=='interval':
                assert not miss
                exact=np.square((x[:,None,:]-c)*2**24).astype('i8').sum(2)
                assert np.array_equal(y[~r],exact[~r].argmin(1))
            c=update(x,c,y,mode)
        assert (s.calls,s.rows,s.distances)==(nonempty,selected,selected*p.K)
        if mode=='always':ref=y.copy()
        results.append(dict(id=p.problem_id,D=p.D,spread=p.spread,mode=mode,errors=int((y!=ref).sum()),
                            missed=miss,retries=s.rows,calls=s.calls,centers=s.distances))
    return results

def plot(rows,path):
    colors=['#20354e','#df7800','#8651a8','#d13a42','#1384c2','#708326','#00846c','#7e8293']
    g=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="810" font-family="Arial" font-size="13"><rect width="100%" height="100%" fill="white"/>',
       '<text x="24" y="28" font-size="20">Five passes | final errors per 5,760 labels vs retry share (%)</text>']
    for i,m in enumerate(MODES):
        g.append(f'<text x="{30+124*i}" y="55" fill="{colors[i]}">{i+1}  {m}</text>')
    for j,(D,S) in enumerate(dict.fromkeys((r['D'],r['spread']) for r in rows)):
        x=54+j%3*340;y=200+j//3*183
        g.append(f'<text x="{x}" y="{y-121}">D = {D}   spread = {S}</text><path d="M{x} {y-110} V{y} h273" fill="none" stroke="#808790"/>')
        for f in (0,.1,1,10,100):
            u=x+90*np.log10(1+10*f)
            g.append(f'<text x="{u}" y="{y+21}" text-anchor="middle">{f}</text>')
        for e in [0,10,100,200]:
            v=y-46*np.log10(1+e)
            g.append(f'<text x="{x-9}" y="{v+4}" text-anchor="end">{e}</text>')
        for r in rows:
            if (D,S)!=(r['D'],r['spread']):continue
            i=MODES.index(r['mode']);u=x+90*np.log10(1+10*r['pct']);v=y-46*np.log10(1+r['errors'])
            g.append(f'<circle cx="{u}" cy="{v}" r="{3+i%3}" fill="none" stroke="{colors[i]}" stroke-width="2"><title>{r["mode"]}: {r["errors"]} errors at {r["pct"]:.3f}%</title></circle>')
    path.write_text(''.join(g)+'<text x="24" y="798">Both axes use shifted log scales. Rings can overlap. Exact values in cells.csv.</text></svg>')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    out=ROOT/'fresh'
    out.mkdir()
    sources=[Path(__file__),ROOT/'policy.py',*[ROOT.parent/'02'/s for s in ['generator.py','model.py','config.json']]]
    (out/'sources.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sources))
    print(sys.version,np.__version__);check()
    with ProcessPoolExecutor(4) as pool:
        raw=sum(pool.map(run,(p for p in draws() if p.panel=='primary'),chunksize=6),[])
    write(out/'problems.csv',raw)
    rows=[]
    for d,s,m in dict.fromkeys((r['D'],r['spread'],r['mode']) for r in raw):
        group=[r for r in raw if (r['D'],r['spread'],r['mode'])==(d,s,m)]
        assert len(group)==30
        totals={k:sum(t[k] for t in group) for k in ('errors','missed','retries','calls','centers')}
        rows.append(dict(D=d,spread=s,mode=m,**totals,pct=totals['retries']/288))
    assert len(rows)==96
    for m in MODES:
        g=[r for r in rows if r['mode']==m]
        print(m,*[sum(t[k] for t in g) for k in ('errors','missed','retries','calls','centers')],max(t['pct'] for t in g))
    assert [sum(t['errors'] for t in raw if t['mode']==m) for m in ('never','equal','one','two','tree2')]==[573,388,182,76,0]
    write(out/'cells.csv',rows);plot(rows,out/'cost.svg')
