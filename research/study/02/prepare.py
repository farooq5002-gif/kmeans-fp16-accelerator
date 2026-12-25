"""Recover executable inputs from the pinned public Task 01 bundle."""
from pathlib import Path
from zipfile import ZipFile
import sys,hashlib
p=Path(__file__).parent
z=Path(sys.argv[1]) if len(sys.argv)>1 else p.parent.parent/'evidence.zip'
with ZipFile(z) as src:
    for dest in ['reviewer.py','review_trials.csv','replication/experiment.py','replication/range_study.py','replication/python/golden_model.py','ties.csv']:
        name='review/'+dest if dest!='ties.csv' else 'full/FP16-KMeans/replication/results/ties.csv'
        a=p/'history'/dest
        a.parent.mkdir(exist_ok=True,parents=True)
        data=src.read(name)
        if a.exists():
            assert data==a.read_bytes()
        else:
            with a.open("xb") as f:f.write(data)
        print(hashlib.sha256(data).hexdigest(),dest)
