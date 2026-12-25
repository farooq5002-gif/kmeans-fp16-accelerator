"""Check the extended manuscript results after running the numerical scripts."""
from experiment import *
def readrows(path):
    with open(R/(path+'.csv')) as f: return list(csv.DictReader(f))
def main():
    assert __debug__, 'Run without -O'
    assert width(256,8)==37 and width(256)==49
    for w,ok in [(37,True),(36,False)]:
        try: mean(np.full((256,1),8.),'q',w)
        except AssertionError: assert not ok
        else: assert ok
    rows=readrows('mixtures')
    assert len(rows)==1000
    for i in range(0,len(rows),5):
        assert len({x['disagreement'] for x in rows[i+1:i+5]})==1
    assert len(readrows('range_trials'))==420
    assert len(readrows('range_order'))==810
    for t in readrows('range_trials'):
        if t['mode']=='scaled': assert int(t['cap_hits'])==0
    for path,expected in [('ties',(72,92,48)),('ties_new',(50,67,40))]:
        r=readrows(path)
        assert len(r)==205
        assert tuple(sum(int(y[k]) for y in r[:200]) for k in ['recomputed_rows','base_errors','corrected_errors'])==expected
        if path=='ties':
            for j,y in enumerate(r[:200]):
                assert int(y['base_errors'])==round(192*float(rows[5*j+2]['disagreement']))
        assert [int(x['corrected_errors']) for x in r[200:]]==[0,0,0,3,3]
    a=readrows('mixtures_summary')[2]
    assert tuple(int(a[k]) for k in ['wins','ties','losses'])==(69,130,1)
    print('PASS: accumulator boundary, scale controls, holdout pairing, selective retries and outlier counterexample')
if __name__=='__main__': main()
