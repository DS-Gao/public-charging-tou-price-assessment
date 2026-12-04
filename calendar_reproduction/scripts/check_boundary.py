"""Count month-end starts and energy in the frozen Beijing evaluation window.

Uses raw session timestamps, the R4.34 eligibility rules and existing native periods.
No unit prices, predictions, models, or support sets are estimated.
"""
from pathlib import Path
from datetime import date, timedelta
from decimal import Decimal
import argparse
import csv
import hashlib
import json
import os
import sys

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'inputs/boundary'
MONTHS = ('2025-01', '2025-07')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw-dir', type=Path,
                    default=Path(os.environ.get('EV_PRICE_PROJECT', ROOT.parent))/'31952289')
parser.add_argument('--output', type=Path, default=ROOT/'delivery/checks')
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(exist_ok=True, parents=True)
rules = json.loads((DATA/'rules.json').read_text(encoding='utf-8'))
files = {m:args.raw_dir/f'orders_{m}_public.parquet' for m in MONTHS}
hashes = {}
for m,p in files.items():
    with p.open('rb') as f:
        hashes[m]=hashlib.file_digest(f, 'sha256').hexdigest()
    assert hashes[m]==rules['expected_raw_sha256'][m], f'Wrong raw input: {p.name}'
c = duckdb.connect()
c.execute('SET threads=4')
def df(sql, params=None):
    return c.execute(sql, params or []).df()
def records(sql, params=None):
    cur=c.execute(sql,params or [])
    columns=[x[0] for x in cur.description]
    return [dict(zip(columns,row)) for row in cur.fetchall()]
def save(obj,name):
    if isinstance(obj,pd.DataFrame):
        obj.to_csv(out/name, index=False, encoding='utf-8-sig',float_format='%.12g')
    else:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(obj[0]));w.writeheader();w.writerows(obj)
seg=pd.DataFrame([(m,*row) for m in MONTHS for row in rules['native_8_segments'][m]],
                 columns=['month','segment','lo','hi','hours'])
for m in MONTHS:
    periods=seg[seg.month==m]
    assert len(periods)==8 and all(sum(((r.lo<=h<r.hi) if r.lo<r.hi else
                                             (h>=r.lo or h<r.hi)) for r in periods.itertuples())==1 for h in range(24))
c.register('periods',seg)
c.read_parquet(str(files['2025-01'].resolve())).create_view('tx_jan')
c.read_parquet(str(files['2025-07'].resolve())).create_view('tx_jul')
c.execute("""CREATE TEMP VIEW src AS
 SELECT '2025-01' AS month,* FROM tx_jan UNION ALL SELECT '2025-07' AS month,* FROM tx_jul""")
# Finite inputs within these measured bounds imply finite fee/kWh whenever kWh>0.
# This lets us apply the frozen finiteness condition without calculating any price.
bounds=records("""SELECT count(*) FILTER(WHERE
 (total_fee IS NOT NULL AND NOT isfinite(total_fee)) OR
 (total_service_fee IS NOT NULL AND NOT isfinite(total_service_fee)) OR
 (total_elec_fee IS NOT NULL AND NOT isfinite(total_elec_fee)) OR
 (total_elec_kwh IS NOT NULL AND NOT isfinite(total_elec_kwh))) nonfinite,
 min(total_elec_kwh) FILTER(WHERE total_elec_kwh>0) min_positive_kwh,
 greatest(max(abs(total_fee)),max(abs(total_service_fee)),max(abs(total_elec_fee))) max_abs_fee,
 max(abs(total_elec_kwh-round(total_elec_kwh,8))) kwh_storage_check FROM src""")[0]
assert bounds['nonfinite']==0 and bounds['min_positive_kwh']>=1e-12 and bounds['max_abs_fee']<1e15
assert bounds['kwh_storage_check']==0 and rules['tariff_day_origin_hour']==23 and rules['evaluation_first_tariff_day']==16
c.execute("""CREATE TEMP TABLE calendar AS
 WITH flagged AS (
  SELECT r.month, cast(r.month||'-01' AS date) m_first, cast(r.month||'-01' AS date)+interval 1 month m_next,
    r.charge_start_time t,r.charge_end_time e,cast(r.transaction_date AS date) d_tx,
    cast(r.charge_start_time AS date) d_start,cast(r.charge_end_time AS date) d_end,
    hour(r.charge_start_time) AS start_hour,cast(r.charge_start_time-interval 23 hour AS date) tariff_day,
    cast(r.total_elec_kwh AS decimal(30,8)) kwh,
    date_trunc('day',r.charge_start_time)+s.lo*interval 1 hour
      -case when s.lo>s.hi and hour(r.charge_start_time)<s.hi then interval 1 day else interval 0 day end segstart,
    s.hours,coalesce(r.station_id is not null and r.charge_start_time>=m_first and r.charge_start_time<m_next
      and r.duration_min>0 and r.total_elec_kwh>0 and r.total_elec_fee>=0 and r.total_service_fee>=0 and r.total_fee>=0
      and abs(r.total_fee-r.total_elec_fee-r.total_service_fee)<=0.0100001,false) eligible
  FROM src r LEFT JOIN periods s ON s.month=r.month AND (
    (s.lo<s.hi AND hour(r.charge_start_time)>=s.lo AND hour(r.charge_start_time)<s.hi) OR
    (s.lo>s.hi AND (hour(r.charge_start_time)>=s.lo OR hour(r.charge_start_time)<s.hi))) )
 SELECT *,coalesce(eligible AND t>=segstart AND e<=segstart+hours*interval 1 hour,false) single_period,
    tariff_day>=m_first+interval 15 day AND tariff_day<m_next AS eval_window FROM flagged""")

# Check every naturally dated R4.34 count before computing any study-specific summary.
daily=df("""SELECT month,strftime(d_start,'%Y-%m-%d') AS date,count(*) raw,
 count(*) FILTER(WHERE eligible) valid,count(*) FILTER(WHERE single_period) single
 FROM calendar GROUP BY ALL ORDER BY 1,2""")
original=pd.read_csv(DATA/'r434_daily_counts.csv')
joined=daily.merge(original,on=['month','date'],how='outer',validate='one_to_one')
assert len(joined)==63 and (joined.raw==joined.raw_starts).all() and (joined.valid==joined.valid_starts).all()
assert (joined.single==joined.contained_starts).all()
save(joined[['month','date','raw','raw_starts','valid','valid_starts','single','contained_starts']],'r434_daily_reconciliation.csv')

full=records("""SELECT month,count(*) rows_in_file,count(*) FILTER(WHERE t IS NULL OR e IS NULL OR d_tx IS NULL) missing_dates,
 min(t) first_start,max(t) last_start,min(e) first_end,max(e) last_end,min(d_tx) first_transaction_date,max(d_tx) last_transaction_date,
 count(*) FILTER(WHERE d_start<m_first) starts_before_month,count(*) FILTER(WHERE d_start>=m_next) starts_after_month,
 count(*) FILTER(WHERE d_end<m_first) ends_before_month,count(*) FILTER(WHERE d_end>=m_next) ends_next_month,
 count(*) FILTER(WHERE d_tx<m_first OR d_tx>=m_next) transaction_date_outside_month,
 count(*) FILTER(WHERE d_tx=d_start) transaction_date_equals_start,
 count(*) FILTER(WHERE d_tx=d_end) transaction_date_equals_end
 FROM calendar GROUP BY month ORDER BY month""")
save(full,'file_date_boundaries.csv')
classes=records("""SELECT month,d_start=d_tx transaction_date_is_start,d_end=d_tx transaction_date_is_end,
 count(*) sessions,count(*) FILTER(WHERE eligible) eligible_sessions
 FROM calendar GROUP BY ALL ORDER BY 1,2,3""")
save(classes,'transaction_date_crosscheck.csv')

# The reference dates are generated from weekdays, not chosen after viewing counts.
dates=[]
for month in MONTHS:
    first=date.fromisoformat(month+'-01');last=first+timedelta(days=30)
    refs=[first+timedelta(days=i) for i in range(30) if (first+timedelta(days=i)).weekday()==last.weekday()]
    assert [d.day for d in refs]==[3,10,17,24]
    dates += [(month,day,'month_end' if day==last else 'weekday_reference') for day in [*refs,last]]
selected=pd.DataFrame(dates,columns=['month','day','role']);c.register('selected',selected)
hd=df("""SELECT s.month,s.day,s.role,h.hr AS hour,count(z.t) raw_starts,
 count(z.t) FILTER(WHERE z.eligible) eligible_starts,count(z.t) FILTER(WHERE z.single_period) single_period_starts
 FROM selected s CROSS JOIN range(24) h(hr)
 LEFT JOIN calendar z ON z.month=s.month AND z.d_start=s.day AND z.start_hour=h.hr
 GROUP BY ALL ORDER BY 1,2,4""")
assert len(hd)==240
save(hd,'each_reference_date_hourly.csv')
cols=['raw_starts','eligible_starts','single_period_starts']
comparisons=[]
for month in MONTHS:
    sub=hd.loc[hd.month==month];ref=sub[sub.role=='weekday_reference'];last=sub[sub.role=='month_end']
    a=last.set_index('hour')[cols]; refmeans=ref.groupby('hour')[cols].mean()
    comp=pd.DataFrame({'hour':range(24)})
    for col in cols:
        comp['day31_'+col]=a[col].to_numpy()
        comp['four_weekdays_mean_'+col]=refmeans[col].to_numpy()
        comp['day31_minus_mean_'+col]=a[col].to_numpy()-refmeans[col].to_numpy()
    comp.insert(0,'reference_weekday','Thursday' if month.endswith('07') else 'Friday')
    comp.insert(0,'month',month);comparisons.append(comp)
save(pd.concat(comparisons,ignore_index=True),'month_end_hourly_vs_weekdays.csv')
days=hd.groupby(['month','day','role'],as_index=False)[cols].sum()
save(days,'reference_day_totals.csv')
lastday=records("""SELECT month,count(*) raw_starts,count(*) FILTER(WHERE eligible) eligible_starts,
 count(*) FILTER(WHERE single_period) single_period_starts,min(t) first_start,max(t) last_start,
 min(e) earliest_end,max(e) latest_end_for_day31_starts,max(e) FILTER(WHERE eligible) latest_end_eligible,
 count(*) FILTER(WHERE d_end>=m_next) raw_day31_starts_ending_next_month,
 count(*) FILTER(WHERE eligible AND d_end>=m_next) eligible_day31_starts_ending_next_month,
 count(*) FILTER(WHERE single_period AND d_end>=m_next) single_period_day31_starts_ending_next_month
 FROM calendar WHERE d_start=m_first+interval 30 day GROUP BY month ORDER BY month""")
save(lastday,'month_end_starts_and_ends.csv')

# Count all observed starts crossing the first midnight. Also tabulate next-day-only
# and multi-night sessions so the interpretation is verifiable.
overnights=records("""SELECT d_start AS start_date, count(*) raw_starts,
 count(*) FILTER(WHERE eligible) eligible_starts,
 count(*) FILTER(WHERE d_end>d_start) overnight_raw,
 count(*) FILTER(WHERE eligible AND d_end>d_start) overnight_eligible,
 count(*) FILTER(WHERE d_end=d_start+1) exactly_next_day_raw,
 count(*) FILTER(WHERE eligible AND d_end=d_start+1) exactly_next_day_eligible,
 count(*) FILTER(WHERE d_end>d_start+1) later_than_next_day_raw,
 count(*) FILTER(WHERE eligible AND d_end>d_start+1) later_than_next_day_eligible
 FROM calendar WHERE month='2025-07' AND d_start BETWEEN date '2025-07-01' AND date '2025-07-30'
 GROUP BY ALL ORDER BY 1""")
assert len(overnights)==30
save(overnights,'july_01_30_observed_overnights.csv')

window=records("""SELECT tariff_day, count(*) AS single_period_sessions,sum(kwh) AS delivered_kwh,
 count(*) FILTER(WHERE d_start=date '2025-07-31') AS july31_start_sessions,
 coalesce(sum(kwh) FILTER(WHERE d_start=date '2025-07-31'),0) AS july31_start_kwh
 FROM calendar WHERE month='2025-07' AND eval_window AND single_period
 GROUP BY tariff_day ORDER BY 1""")
assert [r['tariff_day'].day for r in window]==list(range(16,32))
assert [r['tariff_day'].day for r in window if r['july31_start_sessions']>0]==[30,31]
save(window,'july_evaluation_by_tariff_date.csv')
effect=records("""SELECT CASE WHEN d_start<>date '2025-07-31' THEN 'other_calendar_start_dates'
 WHEN start_hour<23 THEN 'July_31_00_to_23' ELSE 'July_31_23_to_midnight' END calendar_start_group,
 count(*) AS single_period_sessions,sum(kwh) AS delivered_kwh
 FROM calendar WHERE month='2025-07' AND eval_window AND single_period GROUP BY ALL ORDER BY 1""")
save(effect,'july_evaluation_start_partition.csv')
energy=sum(r['delivered_kwh'] for r in window);energy31=sum(r['july31_start_kwh'] for r in window)
n=sum(r['single_period_sessions'] for r in window);n31=sum(r['july31_start_sessions'] for r in window)
assert sum(r['delivered_kwh'] for r in effect)==energy
assert sum(r['delivered_kwh'] for r in effect if r['calendar_start_group'].startswith('July_31'))==energy31
assert sum(r['single_period_sessions'] for r in effect if r['calendar_start_group'].startswith('July_31'))==n31
assert n31==lastday[1]['single_period_starts']
july=days[days.month=='2025-07'];ref=july[july.role=='weekday_reference'];end=july[july.role=='month_end'].iloc[0]
count=lambda field: sum(r[field] for r in overnights)
x_raw=Decimal(count('overnight_raw'))/30
x=Decimal(count('overnight_eligible'))/30
ordinary=Decimal(int(ref.eligible_starts.sum()))/4
y=ordinary-Decimal(int(end.eligible_starts))
assert y>0
ratio=100*x/y
null_hours=[int(j['hour']) for j in comparisons[1].to_dict('records') if j['day31_raw_starts']==0]
assert len(null_hours)==0 and full[0]['missing_dates']==full[1]['missing_dates']==0
summary=dict(raw_sha256=hashes,finite_input_checks=bounds,r434_days_reconciled=len(joined),
 reference_dates_july=[d.isoformat() for m,d,k in dates if m=='2025-07' and k=='weekday_reference'],
 reference_dates_january=[d.isoformat() for m,d,k in dates if m=='2025-01' and k=='weekday_reference'],
 july31_hours_without_raw_starts=null_hours,all_july_ends_and_transaction_dates_in_month=(
     full[1]['ends_before_month']==full[1]['ends_next_month']==full[1]['transaction_date_outside_month']==0),
 raw_overnight_total=count('overnight_raw'),eligible_overnight_total=count('overnight_eligible'),
 raw_overnight_daily_mean_X_all=str(x_raw),eligible_overnight_daily_mean_X=str(x),
 exactly_next_day_eligible_total=count('exactly_next_day_eligible'),
 july31_eligible=int(end.eligible_starts),july31_single_period=n31,
 four_thursday_eligible_mean=str(ordinary),eligible_shortfall_Y=str(y),
 relative_shortfall_pct=str(100*y/ordinary),X_as_pct_of_Y=str(ratio),
 most_branch=bool(x>=Decimal('.8')*y),raw_X_as_pct_of_Y=str(100*x_raw/y),
 evaluation_single_sessions=n,evaluation_single_kwh=str(energy),
 july31_evaluation_single_sessions=n31,july31_evaluation_single_kwh=str(energy31),
 july31_session_share_pct=str(Decimal(100)*n31/n),july31_energy_share_pct=str(100*energy31/energy),
 energy_gate_at_least_five_pct=bool(100*energy31>=5*energy),
 versions={'python':sys.version.split()[0],'duckdb':duckdb.__version__,'pandas':pd.__version__})
(out/'boundary_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ('raw_sha256','versions','reference_dates_january','reference_dates_july','finite_input_checks')},indent=2))
