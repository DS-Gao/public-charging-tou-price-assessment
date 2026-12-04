"""Independent numerical and integrity checks using only package-relative inputs."""
from pathlib import Path
import sys,json,hashlib,re
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];D=P/'data/current';checks=[]
def check(name,a,b,tol=1e-9):
 aa=np.asarray(a,dtype=float);bb=np.asarray(b,dtype=float)
 ok=aa.shape==bb.shape and np.allclose(aa,bb,atol=tol,rtol=tol,equal_nan=True)
 checks.append({'check':name,'passed':bool(ok)})
 if not ok:raise AssertionError(f'{name}: computed {str(a)[:160]}, expected {str(b)[:160]}')
def read(name):return pd.read_csv(D/name,dtype={'station_id':str},float_precision='round_trip')
def scope(x,s):return x if s=='ALL' else x[x.month.eq(s)]
def compare(name,actual,expected,keys):
 a=actual.sort_values(keys).reset_index(drop=True);b=expected.sort_values(keys).reset_index(drop=True)
 check(name+' rows',len(a),len(b),0)
 for k in keys:
  assert a[k].astype(str).tolist()==b[k].astype(str).tolist(),(name,k)
 for col in b.select_dtypes(include='number').columns:
  if col in a:check(name+' '+col,a[col],b[col])

def integrity():
 for line in (P/'MANIFEST.sha256').read_text().splitlines():
  sha,rel=line.split('  ',1);f=P/rel
  actual=hashlib.sha256(f.read_bytes()).hexdigest()
  checks.append({'check':'sha256 '+rel,'passed':actual==sha})
  if actual!=sha:raise AssertionError(rel)
 claims=pd.read_csv(P/'CLAIMS_TO_FILES.csv').fillna('')
 for cell in claims.file:
  for rel in cell.split(';'):
   if rel:assert (P/rel).is_file(),rel
 checks.append({'check':'all mapped claim sources exist','passed':True})

def beijing():
 x=read('A1_fullmonth_units_v2.csv')
 for m in ['median','mean','vwap']:
  for c in ['E','S','T']:check(f'{m} {c} contrast',x[f'{c}_{m}'],x.q*(x[f'{c}_{m}_R']-x[f'{c}_{m}_L']))
  check(m+' R',(x[f'E_{m}']>.01).astype(int),x['R_'+m].astype(int),0)
  check(m+' H',((x[f'E_{m}']>.01)&(x[f'T_{m}']>.03)).astype(int),x['H_'+m].astype(int),0)
  check(m+' D30',x['D30_'+m],30*(x['T_'+m]-x['E_'+m]))
  if m!='median':check(m+' additivity',x['T_'+m],x['E_'+m]+x['S_'+m])
 for i,r in read('A1_service_and_amount_v2.csv').iterrows():
  z=scope(x,r.scope);m=r.method
  if r.boundary_hour!='ALL':z=z[z.boundary_hour.eq(int(r.boundary_hour))]
  if r.power_group!='ALL':
   grp=pd.cut(z.observed_max_power,[-np.inf,30,120,np.inf],labels=['<30','30-<120','>=120'],right=False).astype(object).fillna('Missing');z=z[grp.eq(r.power_group)]
  rr=z[z['E_'+m]>.01];hh=rr[rr['T_'+m]>.03];s=rr['S_'+m];o=-s/rr['E_'+m]
  vals={'n_A':len(z),'n_R':len(rr),'n_H':len(hh),'large_H_n':int((hh['D30_'+m].abs()>.9).sum()),'retention_pct':100*len(hh)/len(rr) if len(rr) else np.nan,'large_H_pct':100*(hh['D30_'+m].abs()>.9).mean(),'flat_S_pct':100*(s.abs()<=.01).mean(),'offset_S_pct':100*(s<-.01).mean(),'amplify_S_pct':100*(s>.01).mean(),'o_median':o.median(),'o_p10':o.quantile(.1),'o_p90':o.quantile(.9),'o_gt_zero_pct':100*(o>0).mean(),'o_positive_median':o[o>0].median()}
  for k,v in vals.items():check(f'service row {i} {k}',v,r[k])
 for i,r in read('A1_power_heterogeneity_v2.csv').iterrows():
  z=scope(x,r.scope);cuts= [30,120] if r.thresholds=='30_120' else [60,180];labs=[f'<{cuts[0]}',f'{cuts[0]}-<{cuts[1]}',f'>={cuts[1]}']
  grp=pd.cut(z.observed_max_power,[-np.inf,*cuts,np.inf],labels=labs,right=False).astype(object).fillna('Missing');z=z[grp.eq(r.power_group)];h=z[(z['E_'+r.method]>.01)&(z['T_'+r.method]>.03)].copy();h['gap']=h['D30_'+r.method].abs()>.9
  st=h.groupby('station_id').gap.agg(['mean','max'])
  for k,v in {'n_H':len(h),'large_H_pct':100*h.gap.mean(),'stations_H':len(st),'stations_any_exceed_pct':100*st['max'].mean(),'station_fraction_median':st['mean'].median()}.items():check(f'power {i} {k}',v,r[k])
 for i,r in read('A1_menu_support_v2.csv').iterrows():
  z=scope(x,r.scope);check(f'support {i}',[len(z),z.complete.sum(),(~z.complete).sum()],[r.n_A,r.n_C,r.excluded_n])
 for i,r in read('A1_monitoring_by_layer_v2.csv').iterrows():
  z=x[x.month.eq(r.month)&x.boundary_hour.eq(r.boundary_hour)]
  if r.population=='R':z=z[z['E_'+r.method]>.01]
  def select(c):
   vals=np.round(z[c].abs().to_numpy()/1e-6)*1e-6;k=int(np.ceil(len(vals)*r.fraction));cut=np.sort(vals)[-k]
   return set(z.loc[vals>=cut,'station_id'])
  e,t=select('E_'+r.method),select('T_'+r.method)
  for k,v in {'E_n':len(e),'T_n':len(t),'both':len(e&t)}.items():
   if k in r:check(f'monitor {i} {k}',v,r[k])

def history():
 j=read('A1_crosswindow_units_v2.csv');pts=read('A1_crosswindow_points_v2.csv')
 for i,r in pts.iterrows():
  z=scope(j,r.scope)
  if r.boundary_hour!='ALL':z=z[z.boundary_hour.eq(int(r.boundary_hour))]
  if r.group=='complete':z=z[z.complete]
  elif r.group=='additional':z=z[~z.complete]
  elif r.group=='without_ST_003774':z=z[z.station_id.ne('ST_003774')]
  m=r.method;out=[]
  for _,g in z.groupby(['month','boundary_hour']):
   w=np.ones(len(g)) if r.weight=='ST' else g[r.weight].to_numpy()
   preds=np.column_stack([g['E_'+m+'_f'],g['E_'+m+'_f']+g['S_'+m+'_f'],g['E_'+m+'_f']+g['cal_'+m]])
   out.append(np.average(abs(preds-g['T_'+m+'_v'].to_numpy()[:,None]),weights=w,axis=0))
  e,s,c=np.mean(out,axis=0)
  check(f'history {i}',[len(z),e,s,c,e-s,e-c],[r.n,r.E_mae,r.E_plus_S_mae,r.CAL_mae,r.E_to_E_plus_S,r.E_to_CAL])
 for i,r in read('A1_persistence_v2.csv').iterrows():
  z=scope(j,r.scope);m=r.method
  cat=lambda a:np.where(a>.03,1,np.where(a<-.03,-1,0))
  n=int((cat(z['S_'+m+'_f'])==cat(z['S_'+m+'_v'])).sum());check(f'persistence {i}',[len(z),n,100*n/len(z)],[r.n,r.same,r.same_pct])
 boots=read('A1_bootstrap_summary_v2.csv');streams=json.loads((D/'A1_bootstrap_streams_v2.json').read_text())
 layers=sorted(j.groupby(['month','boundary_hour','layer_order_f']),key=lambda z:z[0][2])
 for stream in streams:
  frame=stream['frame'];ids=sorted(pd.read_csv(P/f'legacy/analysis/phase_a/task1/{frame}_station_frame.csv').station_id.unique());n=len(ids);index={s:i for i,s in enumerate(ids)}
  rng=np.random.default_rng(stream['seed']);mult=np.array([np.bincount(rng.choice(n,n,replace=True),minlength=n) for _ in range(2000)],dtype=np.int16)
  assert hashlib.sha256(mult.tobytes()).hexdigest()==stream['sha256']
  checks.append({'check':frame+' RNG stream','passed':True})
  for m in ['median','mean','vwap']:
   arrays=[]
   for key,g in layers:
    w=mult[:,[index[s] for s in g.station_id]].astype(float);w/=w.sum(axis=1)[:,None]
    loss=np.abs(np.column_stack([g['E_'+m+'_f'],g['E_'+m+'_f']+g['S_'+m+'_f'],g['E_'+m+'_f']+g['cal_'+m]])-g['T_'+m+'_v'].to_numpy()[:,None]);mae=w@loss
    arrays.append(np.column_stack([mae,mae[:,0]-mae[:,1],mae[:,0]-mae[:,2]]))
   ar=np.stack(arrays,axis=1)
   for s,ix in [('ALL',range(10)),('2025-01',range(6)),('2025-07',range(6,10))]:
    vals=ar[:,list(ix),:].mean(axis=1)
    for k,metric in enumerate(['E_mae','E_plus_S_mae','CAL_mae','E_to_E_plus_S','E_to_CAL']):
     row=boots[(boots.method==m)&(boots.frame==frame)&(boots.scope==s)&(boots.metric==metric)].iloc[0]
     check(f'bootstrap {frame} {m} {s} {metric}',np.quantile(vals[:,k],[.025,.975]),[row.ci_low,row.ci_high])
 print('Historical points and both bootstrap streams passed',flush=True)

def shenzhen():
 x=read('A2_monthly_units_v2.csv')
 check('Shenzhen mean additivity',x.T_mean,x.E_mean+x.S_mean,2e-11)
 for i,r in read('A2_populations_v2.csv').iterrows():
  z=x[x.paired_days>=10]
  if r.support_rule=='monthly_80pct':z=z[z.price_availability>=.8]
  a=z[z['E_'+r.method]>.01];h=a[a['T_'+r.method]>.03]
  check(f'Shenzhen populations {i}',[len(z),len(a),a.station_id.nunique(),len(h),sum(z.complete_days>=10),sum(h.complete_days<10)],[r.n_A,r.n_R,r.stations_R,r.n_H,r.n_C,r.lost_H])
 for i,r in read('A2_boundary_summary_v2.csv').iterrows():
  z=x[(x.paired_days>=10)&(x.boundary_minute==r.boundary_minute)&(x['E_'+r.method]>.01)]
  if r.support_rule=='monthly_80pct':z=z[z.price_availability>=.8]
  t=z['T_'+r.method];o=-z['S_'+r.method]/z['E_'+r.method]
  check(f'Shenzhen boundary {i}',[len(z),100*(t>.03).mean(),100*(t.abs()<=.03).mean(),100*(t<-.03).mean(),z['D30_'+r.method].median(),o.median()],[r.n_R,r.same_pct,r.neutral_pct,r.opposite_pct,r.median_D30,r.o_median])
 for i,r in read('A1_date_charger_summary.csv').iterrows():
  z=read('A1_date_charger_units.csv');z=scope(z[z.construction==r.construction],r.scope);h=z[(z.E>.01)&(z['T']>.03)]
  check(f'Alignment {i}',[len(z),(z.E>.01).sum(),len(h),100*len(h)/(z.E>.01).sum(),100*(h.D30.abs()>.9).mean()],[r.A,r.R,r.H,r.retention_pct,r.large_H_pct])

def masking():
 d=P/'data/masking_mean';draws=pd.concat([pd.read_csv(p) for p in (d/'draws').glob('*.csv')],ignore_index=True)
 summary=pd.read_csv(d/'scenario_summary.csv')
 for i,r in summary.iterrows():
  g=draws[(draws.mechanism==r.mechanism)&(draws.p==r.p)&(draws.method==r.method)&(draws.group==r.group)]
  check(f'mask count {i}',len(g),r.n_repetitions,0)
  for k in ['availability','dabs_mae','selection_bias_dabs','recovery_bias_dabs','total_bias_dabs']:
   check(f'mask {i} {k}',g[k].mean(),r[k+'_mean'])
  check(f'mask identity {i}',g.selection_bias_dabs+g.recovery_bias_dabs,g.total_bias_dabs)

def generated():
 for name,keys in [('A1_fullmonth_units_v2.csv',['month','boundary_hour','station_id']),('A1_crosswindow_units_v2.csv',['month','boundary_hour','station_id']),('A1_service_and_amount_v2.csv',['method','scope','boundary_hour','power_group']),('A1_bootstrap_summary_v2.csv',['method','frame','scope','metric']),('A1_power_heterogeneity_v2.csv',['method','scope','thresholds','power_group']),('A1_persistence_v2.csv',['method','scope']),('A1_date_charger_summary.csv',['construction','scope']),('A2_monthly_units_v2.csv',['station_id','month','boundary_minute'])]:
  compare('generated '+name,pd.read_csv(P/'generated/results'/name,dtype={'station_id':str},float_precision='round_trip'),read(name),keys)
 compare('generated masking',pd.read_csv(P/'generated/masking_mean/scenario_summary.csv'),pd.read_csv(P/'data/masking_mean/scenario_summary.csv'),['mechanism','p','method','group'])

try:
 integrity();beijing();history();shenzhen();masking()
 if '--generated' in sys.argv:generated()
except Exception as e:
 (P/'validation_report.json').write_text(json.dumps({'passed':False,'error':str(e),'checks':checks},indent=2));raise
(P/'validation_report.json').write_text(json.dumps({'passed':True,'check_count':len(checks),'checks':checks,'scope':'Package integrity, derived-input numerical checks and regenerated results' if '--generated' in sys.argv else 'Package integrity and derived-input numerical checks','raw_ingestion_rerun':False},indent=2))
print('PASS',len(checks),'checks')
