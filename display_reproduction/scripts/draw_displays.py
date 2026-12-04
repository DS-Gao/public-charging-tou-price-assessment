"""Draw the July power comparison and the ten Beijing monitoring-list overlaps."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "inputs"
DEST = ROOT / "delivery/source/Manuscript"
GROUPS = ["<30","30-<120",">=120"]
LABELS = ["<30","30–<120","≥120"]
COLORS = ["#1F5E7A","#D87532","#4B8A79"]
STYLE = {"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
         "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"}


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def save(fig,name):
    DEST.mkdir(parents=True,exist_ok=True)
    fig.savefig(DEST/(name+".pdf"),bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def power():
    counts=read(INPUT/"display/A1_power_heterogeneity_v2.csv")
    counts=counts.loc[counts.method.eq("vwap") & counts.scope.eq("2025-07") & counts.thresholds.eq("30_120")].set_index("power_group").loc[GROUPS]
    weights=read(INPUT/"levels/energy_weighted_summary.csv")
    weights=weights.loc[weights.month.eq("2025-07") & weights.weighting.eq("weight") & weights.grouping.eq("power_group")].set_index("group").loc[GROUPS]
    assert list(weights.n)==[22,1048,4248]
    fig,axes=plt.subplots(2,2,figsize=(7.1,6.3),layout="constrained")
    for ax,values,title in zip(axes.flat,[counts.large_H_pct,counts.stations_any_exceed_pct,weights.weighted_pct],
            ["(a) Direction-retaining\ncomparisons","(b) Stations with at\nleast one gap","(c) Delivered-energy\nweights"]):
        bars=ax.bar(range(3),values,color=COLORS,width=.64)
        ax.bar_label(bars,fmt="%.2f%%",padding=3,fontsize=9)
        ax.set_xticks(range(3),[f"{label}\nn={n:,}" for label,n in zip(LABELS,weights.n)])
        ax.set_ylim(0,70)
        ax.set_xlabel("Observed maximum\ncharger power (kW)",fontsize=9)
        ax.set_ylabel("Share (%)")
        ax.set_title(title,loc="left",fontsize=9)
        ax.grid(axis="y",alpha=.15)
        ax.set_axisbelow(True)
    levels=read(ROOT/"qa/levels/july_station_levels.csv")
    ax=axes[1,1]
    xmax=1.7
    assert levels.service_vwap.between(0,xmax).all() and levels.station_id.is_unique
    for group,label,color,n,median in zip(GROUPS[1:],LABELS[1:],COLORS[1:],[629,1509],[.5983,.3179]):
        sample=np.sort(levels.loc[levels.group_30_120.eq(group),"service_vwap"].to_numpy())
        assert len(sample)==n and round(float(np.median(sample)),4)==median
        x=np.r_[0.,sample,xmax]
        y=np.r_[0.,np.arange(1,n+1)/n,1.]
        ax.step(x,y,where="post",lw=1.55,color=color,label=f"{label} kW (n={n:,})")
        ax.axvline(np.median(sample),ls="--",lw=.9,color=color,alpha=.85)
    ax.set(xlim=(0,xmax),ylim=(0,1.025),xlabel="Station-month service fee (RMB/kWh)",ylabel="Cumulative share of stations")
    ax.set_xticks([0,.4,.8,1.2,1.6]);ax.set_yticks(np.linspace(0,1,6))
    ax.set_title("(d) Station-month service-fee\ndistributions",loc="left",fontsize=9)
    ax.legend(loc="lower right",fontsize=8,frameon=False);ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    save(fig,"Power")


def screening():
    x=read(INPUT/"display/A1_monitoring_by_layer_v2.csv")
    x=x.loc[x.method.eq("vwap") & x.population.eq("A") & x.fraction.eq(.2)].sort_values(["month","boundary_hour"])
    assert len(x)==10 and (x.both<=x.E_n).all() and x.E_n.sum()==1631 and x.both.sum()==879
    fig,ax=plt.subplots(figsize=(7.1,3.95),layout="constrained")
    y=np.arange(len(x))
    ax.barh(y,x.both,height=.63,color=COLORS[0],label="Selected by both")
    ax.barh(y,x.E_n-x.both,left=x.both,height=.63,color="#C9D0D3",label="Electricity list only")
    for pos,both,selected in zip(y,x.both,x.E_n):
        ax.text(selected+6,pos,f"{both}/{selected} ({100*both/selected:.2f}%)",va="center",fontsize=9)
    month={"2025-01":"Jan","2025-07":"Jul"}
    ax.set_yticks(y,[f"{month[m]} {h:02d}:00" for m,h in zip(x.month,x.boundary_hour)])
    ax.set(xlim=(0,565),ylim=(len(x)-.45,-.65),xlabel="Electricity-selected comparisons")
    ax.set_xticks([0,100,200,300,400,500]);ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    ax.legend(loc="upper right",frameon=False,fontsize=9)
    save(fig,"Screening")


if __name__=="__main__":
    plt.rcParams.update(STYLE)
    power()
    screening()
