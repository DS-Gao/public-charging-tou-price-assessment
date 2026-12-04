"""Reconcile the article's new displays and derived percentages with the frozen observations."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DISPLAY = ROOT / "inputs/display"
LEVELS = ROOT / "inputs/levels"
QA = ROOT / "qa"
CONSTRUCTIONS = ("VWAP (primary)", "Median", "Transaction mean", "Common-date VWAP",
                 "Date-balanced VWAP", "Same-month chargers", "Same-date chargers")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pct(n, d):
    return f"{100*n/d:.2f}"


def verify(table_file=None):
    units = rows(LEVELS / "A1_fullmonth_units_v2.csv")
    retained = [r for r in units if r["H_vwap"] == "True"]
    large = [r for r in retained if abs(float(r["D30_vwap"])) > .9]
    by_layer = defaultdict(list)
    for r in retained:
        by_layer[r["month"] + f"-{int(r['boundary_hour']):02d}"].append(r)
    shares = {k:pct(sum(abs(float(r["D30_vwap"]))>.9 for r in members),len(members))
              for k,members in sorted(by_layer.items())}
    signs = [sum(float(r["S_vwap"]) > .03 for r in large), sum(float(r["S_vwap"]) < -.03 for r in large)]
    assert len(shares)==10 and min(shares.values())=="32.10" and max(shares.values())=="53.12"
    assert signs == [1536,1188] and sum(signs)==len(large)==2724
    summary = {r["method"]:r for r in rows(DISPLAY/"A1_service_and_amount_v2.csv")
               if r["scope"]==r["power_group"]==r["boundary_hour"]=="ALL"}
    aligned = {r["construction"]:r for r in rows(DISPLAY/"A1_date_charger_summary.csv") if r["scope"]=="ALL"}
    table = {}
    for label,key in zip(CONSTRUCTIONS,["vwap","median","mean","CD_VWAP","DW_daily_VWAP","same_month_charger","same_date_charger"]):
        if key in summary:
            row=summary[key]
            values=[row[k] for k in ("n_A","n_R","n_H","retention_pct","large_H_pct")]
        else:
            row=aligned[key]
            values=[row[k] for k in ("A","R","H","retention_pct","large_H_pct")]
        table[label]=[*values[:3],*(f"{float(v):.2f}" for v in values[3:])]
    if table_file:
        source=table_file.read_text(encoding="utf-8-sig")
        for label,values in table.items():
            found = re.findall(r"^"+re.escape(label)+r"\s*&\s*(.*?)(?:\\\\)\s*$", source, re.M)
            assert len(found)==1 and [s.strip() for s in found[0].split("&")]==values,(label,found,values)
    ranges = [[min(float(v[i]) for v in table.values()),max(float(v[i]) for v in table.values())] for i in (3,4)]
    assert ranges==[[99.31,99.66],[35.12,38.83]]
    screening = [r for r in rows(DISPLAY/"A1_monitoring_by_layer_v2.csv")
                 if (r["method"],r["population"],float(r["fraction"]))==("vwap","A",.2)]
    overlaps={r["month"]+f"-{int(r['boundary_hour']):02d}":pct(int(r["both"]),int(r["E_n"])) for r in screening}
    july = [v for k,v in overlaps.items() if k.startswith("2025-07")]
    assert len(overlaps)==10 and min(overlaps,key=overlaps.get)=="2025-01-22" and max(overlaps,key=overlaps.get)=="2025-01-10"
    assert [min(overlaps.values()),max(overlaps.values()),min(july),max(july)]==["45.24","77.14","48.37","58.15"]
    qualified = {r["source"]:[int(r["both"]),int(r["E"])] for r in rows(DISPLAY/"restored_monitoring_sources.csv") if r["population"]=="R"}
    assert qualified=={"Beijing":[790,1525],"Shenzhen":[331,1018]}
    total=sum(int(r["E_n"]) for r in screening)
    excluded=total-sum(int(r["both"]) for r in screening)
    assert [excluded,total,pct(excluded,total)] == [752,1631,"46.11"]
    sz=next(r for r in rows(DISPLAY/"A2_populations_v2.csv") if (r["method"],r["support_rule"])==("mean","primary"))
    A,C,H,lost=(int(sz[k]) for k in ("n_A","n_C","n_H","lost_H"))
    sup=[[lost,A-C,pct(lost,A-C)],[H,A,pct(H,A)]]
    assert sup==[[685,1189,"57.61"],[1394,49369,"2.82"]]
    levels=rows(QA/"levels/july_station_levels.csv")
    station_check={}
    for group,n,m in [("30-<120",629,"0.5983"),(">=120",1509,"0.3179")]:
        sample=[r for r in levels if r["group_30_120"]==group]
        value=median(float(r["service_vwap"]) for r in sample)
        frozen=next(r for r in rows(DISPLAY/"group_summary.csv") if (r["scheme"],r["month"],r["power_group"])==("30_120","2025-07",group))
        assert n==len(sample)==int(frozen["station_n"])
        assert f"{value:.4f}"==f"{float(frozen['median_rmb_per_kwh']):.4f}"==m
        station_check[group]={"n":n,"median":value}
    return {"R1_layers":shares,"R1_amplifications_offsets":signs,"R2_cells":table,"R2_ranges":ranges,
            "R4_overlaps_A":overlaps,"R4_overlap_R":qualified,"R6_shenzhen":sup,
            "D4_electricity_only_A":[excluded,total,pct(excluded,total)],"Figure_power_d":station_check}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--table-tex",type=Path)
    args=parser.parse_args()
    result=verify(args.table_tex)
    QA.mkdir(exist_ok=True)
    (QA/"display_checks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("Verified 35 table cells, ten layers, both screening populations, support fractions and both ECDF samples.")
