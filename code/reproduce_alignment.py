"""Linear-price alignment sensitivities. Raw records and frozen code read-only."""
import sys, json, importlib.util
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import duckdb
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'generated';R=OUT/'results';R.mkdir(parents=True,exist_ok=True)
cfg=json.loads((ROOT/'legacy/config/price_construction.json').read_text())
d=pd.read_parquet(ROOT/'data/current/A1_daily_charger_sums.parquet')
keys=['month','boundary_hour','station_id'];rows=[]
def endpoints(data,group):
 ag=data.groupby(group,dropna=False)[['n','kwh','E_fee','S_fee','T_fee']].sum().reset_index()
 return ag
for mo,b,left,right,_,__,___,q,sel in cfg['boundary_layers']:
 if sel!='PURE_TOU':continue
 z=d[d.month.eq(mo)];l=z[z.segment_id.eq(left)].copy();r=z[z.segment_id.eq(right)].copy()
 dl=endpoints(l,['station_id','tariff_day']);dr=endpoints(r,['station_id','tariff_day'])
 common=dl.merge(dr,on=['station_id','tariff_day'],suffixes=('_L','_R'))
 samemonth=l[l.pile_id.notna()][['station_id','pile_id']].drop_duplicates().merge(r[r.pile_id.notna()][['station_id','pile_id']].drop_duplicates(),on=['station_id','pile_id'])
 ml=l.merge(samemonth,on=['station_id','pile_id']);mr=r.merge(samemonth,on=['station_id','pile_id'])
 ml=endpoints(ml,['station_id','tariff_day']);mr=endpoints(mr,['station_id','tariff_day'])
 same=l[l.pile_id.notna()].merge(r[r.pile_id.notna()],on=['station_id','tariff_day','pile_id'],suffixes=('_L','_R'))
 same=same.groupby(['station_id','tariff_day'])[[c+'_'+s for c in ['n','kwh','E_fee','S_fee','T_fee'] for s in ['L','R']]].sum().reset_index()
 for method,pair in [('CD_VWAP',common),('DW_daily_VWAP',common),('same_date_charger',same)]:
  a=pair.groupby('station_id').agg(days=('tariff_day','nunique'),**{c+'_'+s:(c+'_'+s,'sum') for c in ['n','kwh','E_fee','S_fee','T_fee'] for s in ['L','R']}).reset_index()
  a=a[a.days.ge(5)&a.n_L.ge(20)&a.n_R.ge(20)].copy()
  if method=='DW_daily_VWAP':
   pair=pair.copy()
   for c in ['E','S','T']:
    for side in ['L','R']:pair[c+'_'+side]=pair[c+'_fee_'+side]/pair['kwh_'+side]
   means=pair.groupby('station_id')[[c+'_'+s for c in ['E','S','T'] for s in ['L','R']]].mean().reset_index();a=a.merge(means,on='station_id')
  else:
   for c in ['E','S','T']:
    for side in ['L','R']:a[c+'_'+side]=a[c+'_fee_'+side]/a['kwh_'+side]
  for c in ['E','S','T']:a[c]=q*(a[c+'_R']-a[c+'_L'])
  a['month']=mo;a['boundary_hour']=b;a['construction']=method;rows.append(a)
 ag=[]
 for side,df in [('L',ml),('R',mr)]:
  a=df.groupby('station_id').agg(days=('tariff_day','nunique'),**{c:(c,'sum') for c in ['n','kwh','E_fee','S_fee','T_fee']}).add_suffix('_'+side);ag.append(a)
 a=ag[0].join(ag[1],how='inner').reset_index();a=a[a.days_L.ge(5)&a.days_R.ge(5)&a.n_L.ge(20)&a.n_R.ge(20)].copy()
 for c in ['E','S','T']:
  for side in ['L','R']:a[c+'_'+side]=a[c+'_fee_'+side]/a['kwh_'+side]
  a[c]=q*(a[c+'_R']-a[c+'_L'])
 a['month']=mo;a['boundary_hour']=b;a['construction']='same_month_charger';rows.append(a)
 print(mo,b,'aligned',flush=True)
p=pd.concat(rows,ignore_index=True);p['R']=p.E>.01;p['H']=p.R&(p['T']>.03);p['D30']=30*(p['T']-p.E)
assert (p['T']-p.E-p.S).abs().max()<1e-12
p.to_csv(R/'A1_date_charger_units.csv',index=False,float_format='%.16g')
primary=pd.read_csv(ROOT/'data/current/A1_fullmonth_units_v2.csv',dtype={'station_id':str})
summary=[]
for method,g in p.groupby('construction'):
 for scope,z in [('ALL',g)]+list(g.groupby('month')):
  h=z[z.H];j=z.merge(primary,on=keys,validate='one_to_one',suffixes=('','_primary'))
  summary.append(dict(construction=method,scope=scope,A=len(z),R=int(z.R.sum()),H=len(h),retention_pct=100*len(h)/z.R.sum(),large_H_pct=100*h.D30.abs().gt(.9).mean(),shared_primary_A=len(j),median_abs_T_shift=(j['T']-j.T_vwap).abs().median()))
pd.DataFrame(summary).to_csv(R/'A1_date_charger_summary.csv',index=False,float_format='%.16g')
print(pd.DataFrame(summary).to_string(index=False))

