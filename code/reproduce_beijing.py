"""R4.30 continuation: only R4.30_Revision outputs, frozen sources read-only.
Usage: python complete_phase_a.py [beijing|shenzhen|all]
Daily grid >=80%, >=10 paired dates; midnight paired before month grouping.
Shenzhen arithmetic daily endpoints are averaged equally over matched dates.
The frozen median pipeline is reconstructed alongside to audit support fidelity.
"""
from __future__ import annotations
import sys, json, hashlib, importlib.util, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'generated'
PKG=ROOT/'legacy'
RESULT=OUT/'results'
RAW=ROOT/'doi_10_5061_dryad_np5hqc04z__v20260204/UrbanEVDataset/UrbanEVDataset/20220901-20230228_station-raw/charge_5min'
KEY=['month','boundary_hour','station_id']
STARTS=np.array([0,480,600,660,720,840,900,1020,1140])
BOUNDS={0:-1,480:1,600:1,720:-1,840:1,1140:-1}
MONTHS=pd.period_range('2022-09','2023-02',freq='M').astype(str).tolist()
SOURCES=[]

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def source(p,reason):
 p=Path(p);SOURCES.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=digest(p),purpose=reason));return p

def save(x,n):
 p=RESULT/n;p.parent.mkdir(exist_ok=True,parents=True)
 if isinstance(x,pd.DataFrame):
  if p.suffix=='.parquet':x.to_parquet(p,index=False)
  else:x.to_csv(p,index=False,float_format='%.16g')
 else:p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')

def load_module(p,name):
 source(p,'Frozen algorithm imported read-only')
 sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m

def subsets(x):
 yield 'ALL',x
 for month,g in x.groupby('month'):yield month,g

def service_summary(g,m):
 r=g[g[f'R_{m}']];h=g[g[f'H_{m}']];s=r[f'S_{m}'];o=-s/r[f'E_{m}']
 return dict(n_A=len(g),n_R=len(r),n_H=len(h),stations_A=g.station_id.nunique(),stations_R=r.station_id.nunique(),
     stations_H=h.station_id.nunique(),retention_pct=100*len(h)/len(r) if len(r) else np.nan,
     large_H_n=int((h[f'D30_{m}'].abs()>.9).sum()),large_H_pct=100*(h[f'D30_{m}'].abs()>.9).mean(),
     flat_S_n=int((s.abs()<=.01).sum()),offset_S_n=int((s<-.01).sum()),amplify_S_n=int((s>.01).sum()),
     flat_S_pct=100*(s.abs()<=.01).mean(),offset_S_pct=100*(s<-.01).mean(),amplify_S_pct=100*(s>.01).mean(),
     o_median=o.median(),o_p10=o.quantile(.1),o_p90=o.quantile(.9),o_gt_zero_pct=100*(o>0).mean(),
     o_positive_median=o[o>0].median(),median_E_R=r[f'E_{m}'].median(),median_T_R=r[f'T_{m}'].median(),
     median_D30_R=r[f'D30_{m}'].median(),median_abs_D30_H=h[f'D30_{m}'].abs().median())

def beijing():
 x=pd.read_csv(source(PKG/'data/additions/targeted/task3/analysis_unit_attributes.csv','Fullmonth all supported units'),dtype={'station_id':str})
 # Features are reconstructed for every supported station-month, including new R.
 feat=pd.read_csv(source(ROOT/'data/current/A1_station_month_power_v2.csv','Reconstructed observed station-month power'))
 save(feat,'A1_station_month_power_v2.csv')
 old=pd.read_csv(source(PKG/'data/additions/batch2/taskB/R_unit_features_and_outcomes.csv','Original observed-power reference'))
 ck=old.merge(feat,on=['month','station_id'],suffixes=('_old','_new'))
 assert np.allclose(ck.observed_max_power_old,ck.observed_max_power_new,equal_nan=True)
 x=x.merge(feat,on=['month','station_id'],validate='many_to_one')
 for m in ['median','mean','vwap']:
  x[f'R_{m}']=x.support&(x[f'E_{m}']>.01);x[f'H_{m}']=x[f'R_{m}']&(x[f'T_{m}']>.03)
  assert np.allclose(x[f'D30_{m}'],30*(x[f'T_{m}']-x[f'E_{m}']))
 # Original full-menu definition, independent of price statistic.
 ep=pd.read_parquet(source(ROOT/'inputs/endpoint_prices.parquet','All native endpoint supports'))
 ep['passing']=np.where(ep.period.eq('fullmonth'),(ep.n>=20)&(ep.days>=5),(ep.n>=10)&(ep.days>=3))
 menu=ep.groupby(['month','station_id','period']).agg(segments=('segment_id','nunique'),passing=('passing','sum')).reset_index()
 menu['complete']=(menu.segments==8)&(menu.passing==8)
 x=x.merge(menu[menu.period.eq('fullmonth')][['month','station_id','complete']],on=['month','station_id'],validate='many_to_one')
 assert x.complete.sum()==3916
 save(x,'A1_fullmonth_units_v2.csv')
 sr=[];pr=[];sup=[];example=[]
 for m in ['median','mean','vwap']:
  for scope,g in subsets(x):
   sr.append(dict(method=m,scope=scope,boundary_hour='ALL',power_group='ALL',**service_summary(g,m)))
   sup.append(dict(method=m,scope=scope,n_A=len(g),n_C=int(g.complete.sum()),excluded_n=int((~g.complete).sum()),excluded_pct=100*(~g.complete).mean()))
   for b,h in g.groupby('boundary_hour'):sr.append(dict(method=m,scope=scope,boundary_hour=b,power_group='ALL',**service_summary(h,m)))
   for cuts,labels,label in [([-np.inf,30,120,np.inf],['<30','30-<120','>=120'],'30_120'),([-np.inf,60,180,np.inf],['<60','60-<180','>=180'],'60_180')]:
    g=g.copy();g['power_group']=pd.cut(g.observed_max_power,cuts,labels=labels,right=False).astype(object).fillna('Missing')
    for group,h in g.groupby('power_group'):
     hh=h[h[f'H_{m}']].copy();hh['exceed']=hh[f'D30_{m}'].abs()>.9
     st=hh.groupby('station_id').exceed.agg(['max','mean'])
     pr.append(dict(method=m,scope=scope,thresholds=label,power_group=group,**service_summary(h,m),
         stations_any_exceed=int(st['max'].sum()),stations_any_exceed_pct=100*st['max'].mean(),station_fraction_median=st['mean'].median()))
     if label=='30_120':sr.append(dict(method=m,scope=scope,boundary_hour='ALL',power_group=group,**service_summary(h,m)))
     for b,hb in h.groupby('boundary_hour'):
      if label=='30_120':sr.append(dict(method=m,scope=scope,boundary_hour=b,power_group=group,**service_summary(hb,m)))
   if scope=='2025-07':
    g=g.copy();g['power_group']=pd.cut(g.observed_max_power,[-np.inf,30,120,np.inf],labels=['<30','30-<120','>=120'],right=False).astype(object).fillna('Missing')
    for b,h in g.groupby('boundary_hour'):
     if int(h.q.iloc[0])!=-1:continue
     for group,hb in [('ALL',h)]+list(h.groupby('power_group')):
      r=hb[hb[f'R_{m}']]
      example.append(dict(method=m,boundary_hour=b,power_group=group,n_R=len(r),median_E=r[f'E_{m}'].median(),median_T=r[f'T_{m}'].median(),
        median_E_30=30*r[f'E_{m}'].median(),median_T_30=30*r[f'T_{m}'].median(),large_H_pct=service_summary(hb,m)['large_H_pct']))
 save(pd.DataFrame(sr),'A1_service_and_amount_v2.csv');save(pd.DataFrame(pr),'A1_power_heterogeneity_v2.csv');save(pd.DataFrame(sup),'A1_menu_support_v2.csv');save(pd.DataFrame(example),'A1_energy_example_v2.csv')
 # First supported nonzero electricity comparison in original sort order.
 examples=[]
 first=x.sort_values(KEY).loc[lambda d:d.E_median.abs()>.01].iloc[0]
 for m in ['median','mean','vwap']:
  examples.append(dict(method=m,**{k:first[k] for k in KEY},**{f'{c}_{s}':first[f'{c}_{m}_{s}'] for c in ['E','S','T'] for s in ['L','R']},
                       **{c+'_star':first[f'{c}_{m}'] for c in ['E','S','T']}))
 save(pd.DataFrame(examples),'A1_table1_example_v2.csv')
 # Exact original monitoring grid/tie functions are used read-only.
 scr=load_module(PKG/'src/distribution/analyze_input_application.py','frozen_screen')
 sr=[]
 for m in ['median','mean','vwap']:
  for pop in ['A','R']:
   frame=x if pop=='A' else x[x[f'R_{m}']]
   for frac in [.2,.1]:
    for (month,b),g in frame.groupby(['month','boundary_hour']):
     es=scr.select_score(scr.round_score_grid(g[f'E_{m}']),frac)['selected'];ts=scr.select_score(scr.round_score_grid(g[f'T_{m}']),frac)['selected']
     sr.append(dict(method=m,population=pop,fraction=frac,month=month,boundary_hour=b,n=len(g),E_n=int(es.sum()),T_n=int(ts.sum()),both=int((es&ts).sum()),different=int((es^ts).sum())))
 sr=pd.DataFrame(sr);save(sr,'A1_monitoring_by_layer_v2.csv')
 pools=[]
 for key,g in sr.groupby(['method','population','fraction']):
  for scope,h in [('ALL',g)]+list(g.groupby('month')):
   z=h[['n','E_n','T_n','both','different']].sum().to_dict()
   pools.append(dict(method=key[0],population=key[1],fraction=key[2],scope=scope,**z,E_not_T_pct=100*(z['E_n']-z['both'])/z['E_n'],different_pct=100*z['different']/z['n']))
 save(pd.DataFrame(pools),'A1_monitoring_pooled_v2.csv')
 # Check author's causal explanation of neutral-to-same switch.
 five=x[x.month.eq('2025-01')&x.boundary_hour.eq(7)&x.R_median&x.T_median.abs().le(.03)&x.T_vwap.gt(.03)].copy()
 five['median_component_sum']=five.E_median+five.S_median
 five['median_sum_still_neutral']=five.median_component_sum.abs()<=.03
 save(five[KEY+['E_median','S_median','T_median','median_component_sum','median_sum_still_neutral','E_mean','S_mean','T_mean','E_vwap','S_vwap','T_vwap']], 'A3_neutral_explanation_v2.csv')
 print('Beijing fullmonth and power complete',flush=True)
 crosswindow(menu)

def crosswindow(menu):
 p=pd.read_parquet(source(ROOT/'inputs/boundary_prices.parquet','All crosswindow candidates'))
 f=p[p.period.eq('formation')&p.support].copy();v=p[p.period.eq('validation')&p.support].copy()
 for m in ['median','mean','vwap']:
  f['cal_'+m]=np.nan
  for _,g in f.groupby(['month','boundary_hour']):
   vals=(g[f'T_{m}']-g[f'E_{m}']).to_numpy();order=np.argsort(vals,kind='stable');a=vals[order];n=len(a)
   mid=np.array([np.median(np.delete(a,k)) for k in range(n)]);iv=np.empty(n,int);iv[order]=np.arange(n)
   f.loc[g.index,'cal_'+m]=mid[iv]
 f=f.merge(menu[menu.period.eq('formation')][['month','station_id','complete']],on=['month','station_id'],validate='many_to_one')
 for weight,prefix in [('TX','n'),('KWH','kwh')]:
  f[weight]=f.groupby(['month','boundary_hour'])[prefix+'_L'].transform(lambda q:q/q.sum())*.5+f.groupby(['month','boundary_hour'])[prefix+'_R'].transform(lambda q:q/q.sum())*.5
 j=f.merge(v,on=KEY,suffixes=('_f','_v'),validate='one_to_one').reset_index(drop=True)
 save(j,'A1_crosswindow_units_v2.csv')
 pts=[];persist=[]
 for m in ['median','mean','vwap']:
  pred={'E':j[f'E_{m}_f'].to_numpy(),'E_plus_S':(j[f'E_{m}_f']+j[f'S_{m}_f']).to_numpy(),'CAL':(j[f'E_{m}_f']+j['cal_'+m]).to_numpy()}
  y=j[f'T_{m}_v'].to_numpy();err={k:np.abs(val-y) for k,val in pred.items()}
  for scope,g in subsets(j):
   for weight in ['ST','TX','KWH']:
    for group,gg in [('all',g),('complete',g[g.complete]),('additional',g[~g.complete]),('without_ST_003774',g[g.station_id.ne('ST_003774')])]:
     layer=[]
     for (mo,b),h in gg.groupby(['month','boundary_hour']):
      w=np.ones(len(h)) if weight=='ST' else h[weight].to_numpy()
      idx=h.index.to_numpy();vals={k+'_mae':float(np.average(e[idx],weights=w)) for k,e in err.items()}
      vals['E_to_E_plus_S']=vals['E_mae']-vals['E_plus_S_mae'];vals['E_to_CAL']=vals['E_mae']-vals['CAL_mae']
      layer.append(vals)
      if scope!='ALL' and group=='all' and weight=='ST':pts.append(dict(method=m,scope=mo,boundary_hour=b,weight=weight,group=group,n=len(h),**vals))
     vals={c:float(np.mean([r[c] for r in layer])) for c in layer[0]} if layer else {}
     pts.append(dict(method=m,scope=scope,boundary_hour='ALL',weight=weight,group=group,n=len(gg),**vals))
   a=np.select([g[f'S_{m}_f']>.03,g[f'S_{m}_f']<-.03],[1,-1],default=0);b=np.select([g[f'S_{m}_v']>.03,g[f'S_{m}_v']<-.03],[1,-1],default=0)
   persist.append(dict(method=m,scope=scope,n=len(g),same=int((a==b).sum()),same_pct=100*(a==b).mean()))
 save(pd.DataFrame(pts),'A1_crosswindow_points_v2.csv');save(pd.DataFrame(persist),'A1_persistence_v2.csv')
 # Paired station bootstrap, same sorted IDs and RNG as original protocol.
 pts=pd.DataFrame(pts);summary=[];rng_audit=[]
 layers=list(j.groupby(['month','boundary_hour','layer_order_f'],sort=True));layers.sort(key=lambda z:z[0][2])
 for frame,seed in [('formation_2342',20260920),('evaluation_2147',2026111601)]:
  ids=sorted(pd.read_csv(source(PKG/f'analysis/phase_a/task1/{frame}_station_frame.csv','Frozen sampling frame'),dtype={'station_id':str}).station_id.unique())
  lookup={s:i for i,s in enumerate(ids)};rng=np.random.default_rng(seed);N=len(ids)
  mult=np.empty((2000,N),np.int16)
  for b in range(2000):mult[b]=np.bincount(rng.choice(N,size=N,replace=True),minlength=N)
  rng_audit.append(dict(frame=frame,seed=seed,sha256=hashlib.sha256(mult.tobytes()).hexdigest(),draws=2000,N=N))
  for m in ['median','mean','vwap']:
   arr=[]
   for key,g in layers:
    w=mult[:,[lookup[s] for s in g.station_id]].astype(float);den=w.sum(axis=1);w/=den[:,None]
    y=g[f'T_{m}_v'].to_numpy();pred=np.column_stack([g[f'E_{m}_f'],g[f'E_{m}_f']+g[f'S_{m}_f'],g[f'E_{m}_f']+g['cal_'+m]])
    loss=abs(pred-y[:,None]);mae=w@loss
    arr.append(np.column_stack([mae,mae[:,0]-mae[:,1],mae[:,0]-mae[:,2]]))
   arr=np.stack(arr,axis=1);dr=[]
   for scope,idx in [('2025-01',list(range(6))),('2025-07',list(range(6,10))),('ALL',list(range(10)))]:
    values=arr[:,idx,:].mean(axis=1);point=pts[(pts.method==m)&(pts.scope==scope)&(pts.boundary_hour=='ALL')&(pts.weight=='ST')&(pts.group=='all')].iloc[0]
    for k,metric in enumerate(['E_mae','E_plus_S_mae','CAL_mae','E_to_E_plus_S','E_to_CAL']):
     lo,hi=np.quantile(values[:,k],[.025,.975]);summary.append(dict(method=m,frame=frame,scope=scope,metric=metric,point=point[metric],ci_low=lo,ci_high=hi,draws=2000,seed=seed))
     dr.append(pd.DataFrame(dict(draw=np.arange(2000),scope=scope,metric=metric,value=values[:,k])))
   save(pd.concat(dr,ignore_index=True),f'A1_bootstrap_{m}_{frame}_v2.csv.gz')
 save(pd.DataFrame(summary),'A1_bootstrap_summary_v2.csv');save(rng_audit,'A1_bootstrap_streams_v2.json')
 print('Crosswindow, CAL and bootstrap complete',flush=True)


if __name__=='__main__':
 (OUT/'provenance').mkdir(parents=True,exist_ok=True)
 beijing()
