"""Separate total-resistance replication with whole DSYHS series held out."""
import argparse
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from analysis import CASES, DESC, require, scores, speedwise, pair_rows, pair_scores, plt

SHA = "43339691098a9773b13f312539dd5df1dece3c0369ca467c7eb44394b60a8a54"
COLS = ["v","LWL","Bwl","Tc","volume","LCB_length","Aw","LCF","Ax","Sc","CB","CM","Cp","CWP"]


def load(path):
    import h5py
    require(hashlib.sha256(path.read_bytes()).hexdigest()==SHA, "Wrong 4TU archive version")
    with zipfile.ZipFile(path) as z, h5py.File(io.BytesIO(z.read("dyshs/data.mat")),"r") as m:
        names = ["".join(chr(c) for c in m[ref][()].flatten()) for ref in m["label"][()].flatten()]
        require(names == ["Sysser","Series"], "Unexpected identifier labels")
        d = pd.DataFrame(m["X"][()].T,columns=COLS)
        d[["Model","Series"]] = m["class"][()].T.astype(int)
        d["Observed"] = m["y"][()].ravel()
    require(len(d)==702 and d.Model.nunique()==47 and d.Series.nunique()==6,"Unexpected data structure")
    require(d.groupby("Model").Series.nunique().max()==1 and not d.duplicated(["Model","v"]).any(),
            "Ambiguous hull or measured speed labels")
    d["Fn"] = d.v / np.sqrt(9.81*d.LWL)
    d["LCB"] = d.LCB_length / d.LWL  # within-source archival sign; no alignment to UCI
    d["L_volume"] = d.LWL / np.cbrt(d.volume)
    d["B_T"] = d.Bwl / d.Tc
    d["L_B"] = d.LWL / d.Bwl
    return d


def interpolate(d):
    # Common Froude grid; no extrapolation of observed curves.
    grid=np.arange(6,19)/40
    out=[]
    for h,u in d.groupby("Model"):
        q=u.sort_values("Fn")
        require(q.Fn.min()<=grid.min() and q.Fn.max()>=grid.max(), "Observed speed grid does not bracket common grid")
        require(len(q.drop(columns=["v","Fn","Observed"]).drop_duplicates())==1,"Inconsistent geometry")
        hull=pd.DataFrame([q.drop(columns=["v","Fn","Observed"]).iloc[0].to_dict()]*len(grid))
        out.append(hull.assign(Fn=grid,Observed=np.interp(grid,q.Fn,q.Observed)))
    return pd.concat(out,ignore_index=True)


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    args=cli.parse_args()
    o=args.output
    o.mkdir(parents=True,exist_ok=True)
    raw=load(args.archive)
    d=interpolate(raw)
    p=[]
    pairs=[]
    for family,te in d.groupby("Series"):
        tr=d[d.Series!=family]
        pred = {label:speedwise(tr,te,x) for label,x in {**CASES,"5 descriptors + LWL":DESC+["LWL"]}.items()}
        for lab,z in pred.items():
            p.append(te[["Model","Series","Fn","Observed"]].assign(Method=lab,Predicted=z))
        for a,b in combinations(sorted(te.Model.unique()),2):
            pair=pair_rows(te,a,b,pred,False).assign(Series=family)
            pairs.append(pair)
    p=pd.concat(p,ignore_index=True)
    pairs=pd.concat(pairs,ignore_index=True)
    require(p.groupby(["Method","Model","Fn"]).size().eq(1).all(),"Repeated series-held-out prediction")
    s=pd.DataFrame([{"Method":label,**scores(df)} for label,df in p.groupby("Method",sort=False)])
    f=pd.DataFrame([{"Method":label,"Series":int(fam),**scores(df)}
                    for (label,fam),df in p.groupby(["Method","Series"],sort=False)])
    inner=pairs[pairs.Fn.between(.175,.4)]
    pairs_s=pair_scores(pairs)
    allp=pairs_s[pairs_s.Fn_band=="All Fn"].copy()
    f["N_hulls"]=f.Series.map(d.groupby("Series").Model.nunique())
    s["Mean_series_RMSE"]=s.Method.map(f.groupby("Method").RMSE.mean())
    data={"series_absolute_scores":s,"series_fold_scores":f,"series_predictions":p,
          "series_pair_predictions":pairs,"series_pair_scores":pairs_s,
          "series_inner_range_scores":pair_scores(inner),
          "series_pair_scores_by_family":pd.concat([pair_scores(z).assign(Series=int(fam)) for fam,z in pairs.groupby("Series")],ignore_index=True)}
    for fn,t in data.items():
        t.to_csv(o / f"{fn}.csv",index=False)
    (o/"series_metadata.json").write_text(json.dumps({"input_sha256":SHA,"source_rows":len(raw),
        "version":"10.4121/b4bfbbaf-63e9-4d37-8b88-5cb56be1ba2e.v1",
        "h5py":h5py.__version__,"hulls_by_series":d.groupby("Series").Model.nunique().to_dict(),
        "interpolated_grid_rows":len(d)},indent=2)+"\n")
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    show=["Fn only","3 dimensions","3 dimensions + Cp","3 dimensions + LCB","3 dimensions + Cp + LCB"]
    colors=["#555555","#ae5100","#17777a","#30549b","#8a3d8d"]
    for lab,col in zip(show,colors):
        a=f[f.Method==lab]
        ax[0].plot(a.Series,a.RMSE,marker="o",label=lab,color=col)
    ax[0].set(xlabel="Withheld Delft series",ylabel="RMSE (4TU target scale)",title="(a) Total-resistance error")
    ax[0].set_xticks([1,2,3,4,6,7])
    ax[0].legend(fontsize=7,frameon=False)
    for lab,col in zip(show,colors):
        z=pairs[pairs.Method==lab]
        by=z.assign(regret=np.where(abs(z.Predicted_delta)<1e-10,.5,
             np.where(np.sign(z.Predicted_delta)==np.sign(z.Observed_delta),0,1))*abs(z.Observed_delta)
            ).groupby("Fn").regret.mean()
        ax[1].plot(by.index,by,marker="o",ms=3,color=col)
    ax[1].set(xlabel="Froude number",ylabel="Mean decision regret (4TU target scale)",title="(b) Within-series pair choices")
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
        a.grid(alpha=.15)
    for ext in ["pdf","png"]:
        fig.savefig(o/f"series_replication.{ext}",dpi=300)
    plt.close(fig)
    print(s.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print(f.pivot(index="Series",columns="Method",values="RMSE").to_string(float_format=lambda x:f"{x:.3f}"))
    print(allp.to_string(index=False,float_format=lambda x:f"{x:.4f}"))

if __name__=="__main__":
    run()
