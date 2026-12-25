"""Adversarial checks on temporary CSVs, never on experimental data."""
from compare import compare
import unittest,tempfile
from pathlib import Path
class Comparator(unittest.TestCase):
 def setUp(self):
  tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
  self.a=Path(tmp.name)/'a';self.b=Path(tmp.name)/'b'
  self.header='seed,labels,score\n';self.body='1,001,0.5\n2,100,1\n'
  self.a.write_bytes((self.header+self.body).encode())
 def check(self,body):
  self.b.write_bytes((self.header+body).encode())
  return compare(self.a,self.b,['seed'])[0]
 def test_exact(self):self.assertEqual(self.check(self.body)[-1],'BYTE_MATCH')
 def test_serialization(self):self.assertEqual(self.check(self.body.replace('0.5','0.500'))[-1],'SERIALIZATION')
 def test_line_endings(self):self.assertEqual(self.check(self.body.replace('\n','\r\n'))[-1],'SERIALIZATION')
 def test_changed_numeric(self):self.assertEqual(self.check(self.body.replace('0.5','0.50000000000000001'))[-1],'FAIL')
 def test_missing_leading_zeros(self):self.assertEqual(self.check(self.body.replace('001','1'))[-1],'FAIL')
 def test_reordered(self):self.assertEqual(self.check('2,100,1\n1,001,0.5\n')[-1],'REORDERED')
 def test_duplicate(self):self.assertEqual(self.check(self.body+'2,100,1\n')[-1],'FAIL')
 def test_replaced_key(self):self.assertEqual(self.check(self.body.replace('2,100','3,100'))[4:6],[1,1])
 def test_nonfinite(self):
  with self.assertRaises(ValueError):self.check(self.body.replace('0.5','NaN'))
if __name__=='__main__':unittest.main(verbosity=2)
