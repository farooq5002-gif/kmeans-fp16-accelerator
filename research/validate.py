"""Independent checks and controlled cancellation and width stress tests."""
from experiment import *
import unittest
class Checks(unittest.TestCase):
    def test_model(self):
        for name,x in datasets():
            for seed in range(10):
                init=np.random.default_rng(seed).choice(len(x),3,replace=False)
                ids=np.r_[init,np.setdiff1d(np.arange(len(x)),init)]
                p=x[ids]
                lab,c,_=gm.kmeans(list(map(tuple,p)))
                a,l,_,_=run(p,np.arange(3),np.arange(len(p)),'q',width(len(p)))
                np.testing.assert_array_equal(l,lab)
                np.testing.assert_array_equal(a,c)
    def test_bounds(self):
        for n in (1,3,32,150,178,256,1024):
            w=width(n)
            self.assertTrue(2**(w-2)<=n*M*Q<2**(w-1))
            for sign in (-1,1):
                a=np.full((n,1),sign*M,dtype=float)
                mean(a,'q',w)
                with self.assertRaises(AssertionError): mean(a,'q',w-1)
        self.assertEqual(width(32),46)
    def test_distance(self):
        x=np.zeros((1,2))
        c=np.array([[400.,0],[300.,0]])
        self.assertEqual(distance(x,c,'fp16')[0].argmin(),0)
        self.assertEqual(distance(x,c,'fp64')[0].argmin(),1)
    def test_cancellation(self):
        rows=[]
        for mode in ('fp16','acc32','q'):
            for order in itertools.permutations([65504.,2**-10,-65504.]):
                a=np.array(order)[:,None]
                rows.append([mode,*order,mean(a,mode,43)[0]])
            self.assertEqual(len(set(r[-1] for r in rows[-6:])),1 if mode=='q' else 2)
        save('cancellation.csv','mode first second third centroid',rows)
    def test_report(self):
        with open(R/'runs.csv') as f: rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),2400)
        self.assertEqual(sum(int(r['labels_changed_of_90']) for r in csv.DictReader((R/'summary.csv').read_text().splitlines()) if r['mode']=='fp16'),36)
        for r in rows:
            if r['mode'].startswith('q'): self.assertEqual(float(r['label_drift']),0)
if __name__=='__main__': unittest.main(verbosity=2)
