"""Locked descriptive E1/E3: released station-average snapshots, not billed prices."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json,hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from urbanev_adapter import daily_endpoints,paired_boundaries

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/09_price_architecture/urbanev_external_analysis_20260913'
PREV=ROOT/'outputs/09_price_architecture/urbanev_feasibility_20260913'
RAW=ROOT/'doi_10_5061_dryad_np5hqc04z__v20260204/UrbanEVDataset/UrbanEVDataset/20220901-20230228_station-raw/charge_5min'
MONTHS=[str(m) for m in pd.period_range('2022-09','2023-02',freq='M')]
BOUNDARIES={0:-1,480:1,600:1,720:-1,840:1,1140:-1}


def reduce_pairs(ep):
    if ep.empty:return pd.DataFrame()
    full_days=ep.loc[ep.supported].groupby('day').size()
    ep=ep.copy();ep['full_day_supported']=ep.day.isin(full_days[full_days==9].index)
    pairs=paired_boundaries(ep,BOUNDARIES)
    if pairs.empty:return pd.DataFrame()
    pairs=pairs.loc[pairs.month.isin(MONTHS)].copy()
    keys=['station_id','month','boundary_minute']
    agg={'paired_days':('boundary_day','nunique'),'complete_days':('full_day_supported_right','sum'),
         'orientation':('orientation','first')}
    for c in ['E','S','T']:
        for side in ['left','right']:agg[f'{c}_{side}']=(f'{c}_{side}','median')
    r=pairs.groupby(keys).agg(**agg).reset_index()
    for c in ['E','S','T']:r[c+'_star']=np.round(r.orientation*(r[c+'_right']-r[c+'_left']),12)
    r['residual_star']=r.T_star-r.E_star-r.S_star
    r['B30']=np.round(30*r.T_star,10)
    r['D30']=np.round(30*(r.T_star-r.E_star),10)
    return r


def reference_tensor(ep,sid):
    if ep.empty:return [],[]
    good=ep.loc[ep.supported]
    lookup={}
    for day,g in good.groupby('day'):
        v=np.full((9,3),np.nan)
        v[g.segment.to_numpy(dtype=int)]=g[['E','S','T']].to_numpy()
        lookup[day]=v
    arrays=[];ledger=[]
    for month in MONTHS:
        period=pd.Period(month);v=np.full((31,10,3),np.nan)
        for d in pd.date_range(period.start_time,period.end_time,freq='D'):
            now=lookup.get(d);before=lookup.get(d-pd.Timedelta(days=1))
            if now is not None and before is not None and np.isfinite(now).all() and np.isfinite(before[8]).all():
                v[d.day-1]=np.vstack([before[8],now])
        valid=np.isfinite(v).all(axis=(1,2))
        if valid.sum()>=20:
            current=v[valid,1:,:]
            dynamic=bool(((np.ptp(current[:,:,0],axis=1)>1e-10)|(np.ptp(current[:,:,2],axis=1)>1e-10)).any())
            ledger.append({'station_id':sid,'month':month,'calendar_days':period.days_in_month,
                           'reference_days':int(valid.sum()),'dynamic_reference':dynamic})
            arrays.append(v)
    return arrays,ledger


def process_station(sid):
    x=pd.read_csv(RAW/f'{sid}.csv',usecols=['time','e_price','s_price'])
    x['station_id']=sid
    ep=daily_endpoints(x)
    base=reduce_pairs(ep)
    variants=[]
    for name,mask in [('base',np.ones(len(x),dtype=bool)),('exclude_zero_E',x.e_price!=0),
                       ('exclude_any_zero_component',(x.e_price!=0)&(x.s_price!=0))]:
        m=base.copy() if bool(np.asarray(mask).all()) else reduce_pairs(daily_endpoints(x.loc[mask]))
        if len(m):m['variant']=name;variants.append(m)
    arrays,ledger=reference_tensor(ep,sid)
    return ep,variants,arrays,ledger


def main():
    lock=json.loads((OUT/'analysis_lock.json').read_text(encoding='utf-8'))
    for rel,digest in lock['e1_code_hashes'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
    split=json.loads((OUT/'sample_split.json').read_text())
    ids=split['validation_station_ids'];assert len(ids)==1652 and not set(ids)&set(split['engineering_station_ids'])
    start=datetime.now(timezone.utc).isoformat();writer=None
    monthly=[];arrays=[];ledger=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(process_station,sid) for sid in ids]
        for k,f in enumerate(as_completed(futures),1):
            ep,mm,aa,ll=f.result();monthly.extend(mm);arrays.extend(aa);ledger.extend(ll)
            if len(ep):
                table=pa.Table.from_pandas(ep,preserve_index=False)
                if writer is None:writer=pq.ParquetWriter(OUT/'daily_endpoints.parquet',table.schema,compression='zstd')
                writer.write_table(table)
            if k%150==0:print(json.dumps({'e1_stations_completed':k}),flush=True)
    if writer:writer.close()
    estimates=pd.concat(monthly,ignore_index=True)
    skeleton=pd.MultiIndex.from_product([['base','exclude_zero_E','exclude_any_zero_component'],ids,MONTHS,list(BOUNDARIES)],
                                        names=['variant','station_id','month','boundary_minute']).to_frame(index=False)
    panel=skeleton.merge(estimates,on=['variant','station_id','month','boundary_minute'],how='left',validate='one_to_one')
    panel[['paired_days','complete_days']]=panel[['paired_days','complete_days']].fillna(0).astype(int)
    qc=pd.read_csv(PREV/'validation_observability_station_months.csv',dtype={'station_id':str})
    qc['price_availability']=qc.pair_rows/qc.expected_slots
    # Zero is a distinct category, and exact 80% belongs to the high-availability group.
    qc['availability_group']=np.select([qc.price_availability==0,qc.price_availability<.5,qc.price_availability<.8],
                                       ['none','below_50pct','50_to_80pct'],default='80pct_or_more')
    qc['variation_group']=np.select([qc.supported_days_e_varies==0,qc.supported_days_e_varies<10],
                                    ['no_supported_day_variation','1_to_9_variable_days'],default='10plus_variable_days')
    panel=panel.merge(qc[['station_id','month','price_availability','availability_group','variation_group']],on=['station_id','month'],validate='many_to_one')
    panel.to_parquet(OUT/'monthly_boundary_panel.parquet',index=False)
    ledger=pd.DataFrame(ledger)
    if len(ledger):
        order=ledger.sort_values(['station_id','month']).index.to_numpy()
        values=np.stack(arrays)[order];ledger=ledger.loc[order].reset_index(drop=True)
        ledger.insert(0,'reference_index',np.arange(len(ledger)))
        np.savez_compressed(OUT/'e2_reference.npz',values=values,valid_days=np.isfinite(values).all(axis=(2,3)))
    else:
        np.savez_compressed(OUT/'e2_reference.npz',values=np.empty((0,31,10,3)),valid_days=np.empty((0,31),dtype=bool))
    ledger.to_csv(OUT/'reference_ledger.csv',index=False)
    run={'started_utc':start,'completed_utc':datetime.now(timezone.utc).isoformat(),'stations':len(ids),
         'base_population_units':1652*6*6,'panel_rows_all_variants':len(panel),'reference_station_months':len(ledger),
         'reference_stations':int(ledger.station_id.nunique()) if len(ledger) else 0,
         'reference_dynamic_station_months':int(ledger.dynamic_reference.sum()) if len(ledger) else 0,
         'reference_selection':'at least20 days with all9 current endpoints and previous-day final endpoint supported',
         'interpretation':'Released-field descriptive analysis; code and parameters locked after prior observability QC'}
    (OUT/'extraction_run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    print(json.dumps(run),flush=True)


if __name__=='__main__':main()
