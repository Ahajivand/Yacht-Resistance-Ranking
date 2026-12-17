"""Generate the three manuscript figures from the reproduced result CSVs."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DASH = ["-","--","-.",":",(0,(5,1,1,1,1,1))]
MARK = ["o","s","^","D","v"]
GREY = ["#171717","#4b4b4b","#353535","#616161","#2b2b2b"]
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
                     "font.size":10.2,"axes.labelsize":10.4,"axes.titlesize":10.5,
                     "legend.fontsize":8.0,"axes.linewidth":.6,"pdf.fonttype":42})
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("results",type=Path)
parser.add_argument("figures",type=Path)
args=parser.parse_args()
args.figures.mkdir(parents=True,exist_ok=True)
rd=lambda name: pd.read_csv(args.results/(name+".csv"))

def fig():
    return plt.subplots(1,2,figsize=(7.1,3.12),layout="constrained")
def line(ax,x,y,i,label):
    ax.plot(x,y,color=GREY[i],ls=DASH[i],marker=MARK[i],lw=1,ms=3,mfc="white",mew=.7,label=label)
def save(f,name):
    for ax in f.axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dddddd",lw=.5)
    for ext in ["pdf","png"]:
        f.savefig(args.figures/f"{name}.{ext}",dpi=620)
    plt.close(f)

f,a=fig()
q=rd("speed_scores")
for i,(k,l) in enumerate([("Fn only","Speed only"),("3 dimensions","3 dimensions"),
      ("3 dimensions + LCB","+ LCB"),("3 dimensions + Cp","+ $C_{\\mathrm{p}}$"),
      ("3 dimensions + Cp + LCB","+ both")]):
    z=q[q.Method==k].sort_values("Fn")
    line(a[0],z.Fn,z.RMSE,i,l)
a[0].set(xlabel=r"$Fn$ [–]",ylabel=r"RMSE in $q_{\mathrm{R}}$ [–]",title="(a) Absolute error")
a[0].legend(frameon=False,loc="upper left")
q=rd("pair_predictions")
q=q[q.Twins & (q.Method=="3 dimensions + LCB")]
for i,((ha,hb),z) in enumerate(q.groupby(["Model_A","Model_B"])):
    # Solid is observed; dashed is predicted. Markers distinguish the pairs.
    a[1].plot(z.Fn,z.Observed_delta,color=GREY[i],ls="-",marker=MARK[i],lw=1,ms=3,mfc="white",mew=.7,label=f"{ha}–{hb}")
    a[1].plot(z.Fn,z.Predicted_delta,color=GREY[i],ls="--",marker=MARK[i],lw=.8,ms=2,mfc=GREY[i],mew=.5)
a[1].axhline(0,color="black",lw=.6)
a[1].set(xlabel=r"$Fn$ [–]",ylabel=r"$d$ in $q_{\mathrm{R}}$ [–]",title="(b) Matched dimensions")
a[1].legend(frameon=False,loc="lower left",ncols=2,handlelength=1.6)
save(f,"Figure_1")

f,a=fig()
q=rd("series_fold_scores");r=rd("series_pair_predictions")
for i,(k,l) in enumerate([("3 dimensions","3 dimensions"),
      ("3 dimensions + Cp",r"+ $C_{\mathrm{p}}$"),("3 dimensions + LCB","+ LCB"),("3 dimensions + Cp + LCB","+ both")]):
    z=q[q.Method==k].sort_values("Series");line(a[0],z.Series,z.RMSE,i,l)
    z=r[r.Method==k].copy();pred=z.Predicted_delta.to_numpy();obs=z.Observed_delta.to_numpy()
    z["Regret"]=np.where(abs(pred)<1e-10,.5,np.where(np.sign(pred)==np.sign(obs),0,1))*abs(obs)
    b=z.groupby("Fn").Regret.mean();line(a[1],b.index,b.values,i,l)
a[0].set(xlabel="Withheld Delft series",ylabel="RMSE [N]",title="(a) Total-resistance error")
a[0].set_xticks([1,2,3,4,6,7])
a[0].set_ylim(0,1.55)
a[0].legend(frameon=False,loc="upper center",ncols=2,handlelength=1.5)
a[1].set(xlabel=r"$Fn$ [–]",ylabel="Mean regret [N]",title="(b) Within-series decisions")
save(f,"Figure_2")

f,a=fig();q=rd("selective_screening")
for ax,source in zip(a,["UCI","4TU"]):
    z=q[(q.Dataset==source)&(q.Speed_band=="All")]
    for i,(k,name,label) in enumerate([
        ("Dimensions","Ridge only","3 inputs, linear"),
        ("Dimensions","Ridge + kernel agreement","3 inputs, agreement"),
        ("Dimensions + Cp + LCB","Ridge only","5 inputs, linear"),
        ("Dimensions + Cp + LCB","Ridge + kernel agreement","5 inputs, agreement")]):
        s=z[(z.Arm==k)&(z.Rule==name)].sort_values("Coverage")
        line(ax,s.Coverage*100,s.Wrong_fraction*100,i,label)
    ax.set(title=("(a) " if source=="UCI" else "(b) ")+source,xlabel="Coverage [%]",ylabel="Conditional error [%]")
a[0].legend(frameon=False,loc="upper left",handlelength=1.6)
a[0].set_ylim(top=41)
save(f,"Figure_3")
