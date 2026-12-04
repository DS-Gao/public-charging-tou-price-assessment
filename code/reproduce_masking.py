"""Run all 900 arithmetic-mean masks using the original experiment algorithm."""
from pathlib import Path
import importlib.util,sys,numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'code/vendor/e2_masking.py'
spec=importlib.util.spec_from_file_location('masking',p);m=importlib.util.module_from_spec(spec);sys.modules['masking']=m;spec.loader.exec_module(m)
def row_mean(a,mask):
 a=np.asarray(a,float);mask=np.asarray(mask,bool)
 return np.ma.mean(np.ma.array(a,mask=~mask),axis=1).filled(np.nan),mask.sum(axis=1).astype(np.int64)
m._row_median=row_mean
d=ROOT/'data/masking_mean';out=ROOT/'generated/masking_mean';out.mkdir(parents=True,exist_ok=True)
m.run_experiment(d/'e2_reference.npz',d/'reference_ledger.csv',out,repetitions=100,rates=(.1,.3,.5),base_seed=2026091302)
print('Completed all 900 arithmetic-mean masks')
