"""Regenerate monthly contrasts from bundled daily endpoints under both operators."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'generated/results';R.mkdir(parents=True,exist_ok=True)
ep=pd.read_parquet(ROOT/'data/current/A2_daily_endpoints_v2.parquet')
STARTS=np.array([0,480,600,660,720,840,900,1020,1140]);BOUNDS={0:-1,480:1,600:1,720:-1,840:1,1140:-1}
months=pd.period_range('2022-09','2023-02',freq='M').astype(str);rows=[]
for b,q in BOUNDS.items():
 ri=int(np.where(STARTS==b)[0][0]);li=(ri-1)%9
 l=ep[ep.supported&ep.segment.eq(li)].copy();r=ep[ep.supported&ep.segment.eq(ri)].copy()
 l['boundary_day']=l.day+pd.Timedelta(days=1) if ri==0 else l.day;r['boundary_day']=r.day
 z=l.merge(r,on=['station_id','boundary_day'],suffixes=('_L','_R'));z['month']=z.boundary_day.dt.strftime('%Y-%m');z=z[z.month.isin(months)]
 for (sid,month),g in z.groupby(['station_id','month'],sort=True):
  row=dict(station_id=sid,month=month,boundary_minute=b,paired_days=g.boundary_day.nunique(),complete_days=int(g.complete_R.sum()),q=q)
  for m in ['median','mean']:
   for c in ['E','S','T']:
    for side in ['L','R']:row[f'{c}_{m}_{side}']=getattr(g[f'{c}_{m}_{side}'],m)()
    row[f'{c}_{m}']=round(q*(row[f'{c}_{m}_R']-row[f'{c}_{m}_L']),12)
   row[f'D30_{m}']=round(30*(row[f'T_{m}']-row[f'E_{m}']),10)
  rows.append(row)
p=pd.DataFrame(rows)
ref=pd.read_csv(ROOT/'data/current/A2_monthly_units_v2.csv',dtype={'station_id':str})
p=p.merge(ref[['station_id','month','boundary_minute','price_availability']],on=['station_id','month','boundary_minute'],validate='one_to_one')
p.to_csv(R/'A2_monthly_units_v2.csv',index=False,float_format='%.16g')
print('Regenerated Shenzhen monthly units:',len(p))
