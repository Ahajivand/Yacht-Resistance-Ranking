"""Reproduce the yacht resistance feature-budget and paired screening audit."""
import argparse
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, LeaveOneGroupOut, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SHA = {
    "uci.zip": "aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac",
    "308 geometry.xlsx": "99b763ba92a07e7e6799d736a18054fdca9f5fa182f7bbf3757edeed6aab4553",
    "yacht_hydro.csv": "1e1aa6a55dd18e9c5fceb1c4231c1d2945d880273fb1f23e24c67b4dd7a0d81b",
}
DESC = ["LCB", "Cp", "L_volume", "B_T", "L_B"]
DIMS = ["LWL", "Bwl", "Tc"]
CASES = {
    "Fn only": [],
    "3 dimensions": DIMS,
    "3 dimensions + Cp": DIMS + ["Cp"],
    "3 dimensions + LCB": DIMS + ["LCB"],
    "3 dimensions + Cp + LCB": DIMS + ["Cp", "LCB"],
    "5 recorded descriptors": DESC,
}
GB = "Gradient boosting (5 descriptors)"
ET = "Extra Trees (5 descriptors)"
CASC = "Cross-fitted cascade (3 dimensions)"
BINS = [(0.125, 0.225), (0.25, 0.325), (0.35, 0.45)]
TOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(repo, uci_zip):
    files = {"uci.zip": uci_zip, **{k: repo/"data"/k for k in SHA if k!="uci.zip"}}
    for name in SHA:
        require(hashlib.sha256(files[name].read_bytes()).hexdigest() == SHA[name], f"Input hash mismatch: {name}")
    with zipfile.ZipFile(uci_zip) as z:
        a = np.loadtxt(io.BytesIO(z.read("yacht_hydrodynamics.data")))
    d = pd.DataFrame(a, columns=DESC + ["Fn", "Observed"])
    r = pd.read_csv(files["yacht_hydro.csv"])
    require(np.array_equal(a, r[["LC","PC","L/D","B/Dr","L/B","Fr","Rr"]].to_numpy()),
            "Repository resistance rows differ from official UCI rows")
    w = pd.read_excel(files["308 geometry.xlsx"], engine="openpyxl")
    require(d.shape == (308, 7) and len(w) == 308, "Unexpected source size")
    # Match on geometry only, without using Rr or workbook/UCI row order.
    # Allow for differences in reported/computed descriptors, not just rounding.
    g = w[["Model", *DIMS, "Displacement", "LCB", "Cp"]].drop_duplicates().sort_values("Model")
    u = d[DESC].drop_duplicates().sort_values(DESC).reset_index(drop=True)
    require(len(g) == len(u) == g.Model.nunique() == 22, "Expected 22 distinct hull records")
    geom = np.column_stack([g.LCB, g.Cp, g.LWL / np.cbrt(g.Displacement), g.Bwl/g.Tc, g.LWL/g.Bwl])
    delta = abs(geom[:, None, :] - u.to_numpy()[None, :, :])
    windows = np.array([0.01, 0.020, 0.080, 0.05, 0.025])
    accept = (delta <= windows).all(axis=2)
    require(accept.sum(0).tolist() == [1]*22 and accept.sum(1).tolist() == [1]*22,
            "Ambiguous source mapping")
    # Check that Cp is not needed to force this mapping.
    reduced = (delta[:, :, [0,2,3,4]] <= windows[[0,2,3,4]]).all(axis=2)
    require(np.array_equal(accept, reduced), "Crosswalk changes when Cp is omitted")
    j = np.argmax(accept, axis=1)
    map_df = g[["Model", *DIMS]].reset_index(drop=True).join(u.iloc[j].reset_index(drop=True))
    for k, col in enumerate(DESC):
        map_df[f"abs_difference_{col}"] = delta[np.arange(len(g)), j, k]
    require(map_df.Model.tolist() == list(range(1,23)), "Unexpected workbook labels")
    d.insert(0,"UCI_row", np.arange(1, len(d)+1))
    d = d.merge(map_df[["Model", *DIMS, *DESC]], on=DESC, validate="many_to_one")
    d = d.sort_values("UCI_row").reset_index(drop=True)
    require(d.Model.tolist() == w.Model.tolist() and np.array_equal(d.Fn, w.Froude),
            "Independent order check failed")
    d["Design_group"] = d.groupby(DIMS, sort=True).ngroup() + 1
    require(d.Design_group.nunique() == 18, "Expected 18 distinct dimension triples")
    for _, hull in d.groupby("Model"):
        require(np.array_equal(hull.Fn.values, np.arange(5,19)/40), "Incorrect Froude grid")
    # A direct arithmetic check; the upstream script treats RT as an input to Rr prediction.
    require(np.max(np.abs(r.RT - r.Rf - r.Rr)) < TOL, "RT is not Rf + Rr")
    return d, map_df.assign(Design_group=d.groupby("Model").Design_group.first().to_numpy()), r


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def speedwise(tr, te, features):
    if not features:
        p = te.Fn.map(tr.groupby("Fn").Observed.mean())
        require(p.notna().all(), "Missing training Froude number")
        return p.to_numpy()
    # Full grids use Ridge's multi-output formulation. It is algebraically
    # identical to fitting one model per Fn because the geometry is fixed.
    y = tr.pivot(index="Model", columns="Fn", values="Observed")
    require(y.notna().all().all(), "Incomplete training speed grid")
    x = tr.drop_duplicates("Model").set_index("Model").loc[y.index,features]
    t = te.drop_duplicates("Model").set_index("Model").sort_index()
    pred = ridge().fit(x,y).predict(t[features])
    return pred[t.index.get_indexer(te.Model),y.columns.get_indexer(te.Fn)]


def cross_fitted(tr, te):
    # Intermediate prediction uses one record per training hull and never sees the held-out input group.
    hull = tr.drop_duplicates("Model").copy()
    require(not set(tr.Design_group).intersection(te.Design_group), "Outer cascade group overlap")
    inner = pd.DataFrame(index=hull.index, columns=DESC, dtype=float)
    for a,b in LeaveOneGroupOut().split(hull, groups=hull.Design_group):
        fit, out = hull.iloc[a], hull.iloc[b]
        inner.loc[out.index, DESC] = ridge().fit(fit[DIMS], fit[DESC]).predict(out[DIMS])
    require(inner.notna().all().all(), "Incomplete intermediate predictions")
    mapping = inner.set_index(hull.Model)
    training = tr.copy()
    training[DESC] = mapping.loc[training.Model, DESC].to_numpy()
    testing = te.copy()
    testing[DESC] = ridge().fit(hull[DIMS],hull[DESC]).predict(testing[DIMS])
    return speedwise(training, testing, DESC)


def tree(name):
    if name == GB:
        return GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=.05, random_state=42)
    return ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=1., random_state=42, n_jobs=2)


def main_protocol(d):
    splits = LeaveOneGroupOut().split(d, groups=d.Design_group)
    rows=[]
    for fold,(a,b) in enumerate(splits,1):
        tr,te = d.iloc[a],d.iloc[b]
        require(not set(tr.Design_group).intersection(te.Design_group), "Group leakage")
        common=te[["UCI_row","Model","Design_group","Fn","Observed"]].assign(Fold=fold)
        for label, feats in CASES.items():
            rows.append(common.assign(Method=label, Predicted=speedwise(tr,te,feats)))
        rows.append(common.assign(Method=CASC, Predicted=cross_fitted(tr,te)))
        for label in [GB, ET]:
            p=tree(label).fit(tr[DESC+["Fn"]],tr.Observed).predict(te[DESC+["Fn"]])
            rows.append(common.assign(Method=label,Predicted=p))
    ans=pd.concat(rows, ignore_index=True)
    require(ans.groupby(["Method","UCI_row"]).size().eq(1).all(), "Duplicated test predictions")
    return ans


def compare_pairs(d):
    # Both candidates of every comparison are scored by one model which saw neither
    # candidate's dimension group, including any dimension twins.
    rows=[]
    hulls=d[["Model","Design_group"]].drop_duplicates().set_index("Model").Design_group
    for g0,g1 in combinations(sorted(hulls.unique()), 2):
        te=d[d.Design_group.isin([g0,g1])].copy()
        tr=d[~d.Design_group.isin([g0,g1])]
        pred = {label: speedwise(tr,te,feats) for label,feats in CASES.items() if feats}
        for h0 in hulls[hulls==g0].index:
            for h1 in hulls[hulls==g1].index:
                rows.append(pair_rows(te,h0,h1,pred,False))
    for g, hull in hulls.groupby(hulls):
        if len(hull)==1:
            continue
        te=d[d.Design_group==g].copy()
        tr=d[d.Design_group!=g]
        pred = {label: speedwise(tr,te,feats) for label,feats in CASES.items() if feats}
        for h0,h1 in combinations(hull.index,2):
            rows.append(pair_rows(te,h0,h1,pred,True))
    ans=pd.concat(rows,ignore_index=True)
    require(len(ans)==231*14*(len(CASES)-1), "Incorrect pair count")
    require((abs(ans.loc[ans.Twins & (ans.Method=="3 dimensions"),"Predicted_delta"])<TOL).all(),
            "Identical dimensions did not produce identical predictions")
    return ans


def pair_rows(te,h0,h1,pred,twins):
    mask0,mask1 = te.Model==h0, te.Model==h1
    base=pd.DataFrame({"Model_A":h0,"Model_B":h1,"Twins":twins,"Fn":te.Fn[mask0].to_numpy(),
                       "Observed_delta":te.Observed[mask1].to_numpy()-te.Observed[mask0].to_numpy()})
    return pd.concat([base.assign(Method=label,Predicted_delta=p[mask1.to_numpy()]-p[mask0.to_numpy()])
                      for label,p in pred.items()],ignore_index=True)


def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e)**2)))


def scores(df):
    e=df.Predicted-df.Observed
    y=df.Observed.to_numpy()
    return dict(RMSE=rmse(e), MAE=float(np.mean(abs(e))),
                R2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)))


def diagnostic_replication(d):
    rows=[]
    for name, splits in [("LOHO",LeaveOneGroupOut().split(d,groups=d.Model)),
                         ("Row-wise 5-fold",KFold(5,shuffle=True,random_state=42).split(d))]:
        splits=list(splits)
        for label in ["Fn only",GB,ET]:
            pred=np.zeros(len(d))
            for a,b in splits:
                tr,te=d.iloc[a],d.iloc[b]
                pred[b]=(speedwise(tr,te,[]) if label=="Fn only" else
                         tree(label).fit(tr[DESC+["Fn"]],tr.Observed).predict(te[DESC+["Fn"]]))
            rows.append({"Evaluation":name,"Method":label,**scores(d.assign(Predicted=pred))})
    return pd.DataFrame(rows)


def pair_scores(pairs):
    rows=[]
    for p_scope,p in [("All",pairs),("Twins only",pairs[pairs.Twins])]:
        for band, group in [("All Fn",p)]+[(f"{a:.3f}–{b:.3f}",p[p.Fn.between(a,b)]) for a,b in BINS]:
            for label, sub in group.groupby("Method",sort=False):
                obs=sub.Observed_delta.to_numpy()
                pred=sub.Predicted_delta.to_numpy()
                non_ties=np.abs(obs)>TOL
                psign=np.sign(np.where(abs(pred)<=TOL,0,pred))
                osign=np.sign(obs)
                hit=psign==osign
                tie=psign==0
                utility=(hit + .5*tie)*non_ties
                regret=np.where(tie,.5,np.where(hit,0,1))*abs(obs)
                rows.append(dict(Scope=p_scope,Fn_band=band,Method=label,
                                 N_pair_speed=len(sub),N_observed_non_ties=int(sum(non_ties)),
                                 Correct_pct=100*float(utility.sum()/non_ties.sum()),
                                 Predicted_tie_pct=100*float(np.mean(tie)),
                                 Delta_RMSE=rmse(pred-obs),Mean_regret=float(np.mean(regret))))
    return pd.DataFrame(rows)


def figures(p, pair, out):
    chosen=["Fn only","3 dimensions","3 dimensions + LCB","5 recorded descriptors",GB]
    colors=["#555555","#ae5100","#17777a","#30549b","#8a3d8d"]
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for label,c in zip(chosen,colors):
        sub=p[p.Method==label]
        by_speed=sub.assign(Sq=(sub.Predicted-sub.Observed)**2).groupby("Fn").Sq.mean().pow(.5)
        ax[0].plot(by_speed.index,by_speed.values,marker="o",ms=3,label=label,color=c)
    ax[0].set(xlabel="Froude number",ylabel="RMSE (stored response scale)",title="(a) Leave-one-dimension-group-out")
    ax[0].legend(fontsize=7,frameon=False)
    tw=pair[(pair.Twins)&(pair.Method=="3 dimensions + LCB")]
    twin_colors=["#30549b","#17777a","#ae5100","#8a3d8d"]
    for ((a,b),s),c in zip(tw.groupby(["Model_A","Model_B"]),twin_colors):
        ax[1].plot(s.Fn,s.Observed_delta,marker="o",ms=3,label=f"{a}–{b}: observed",color=c)
        ax[1].plot(s.Fn,s.Predicted_delta,ls="--",color=c,alpha=.85)
    ax[1].axhline(0,color="black",lw=.8)
    ax[1].set(xlabel="Froude number",ylabel="Resistance difference, B − A",title="(b) Dimension twins, held out together")
    ax[1].legend(fontsize=7,frameon=False)
    for axes in ax:
        axes.spines[["top","right"]].set_visible(False)
        axes.grid(alpha=.15)
    for ext in ["pdf","png"]:
        fig.savefig(out/f"screening.{ext}",dpi=300)
    plt.close(fig)


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo",type=Path,required=True,help="Local clone of the pinned project repository")
    cli.add_argument("--uci",type=Path,required=True,help="Official UCI dataset zip")
    cli.add_argument("--output",type=Path,required=True)
    opt=cli.parse_args()
    require(opt.output.resolve() != opt.repo.resolve() and opt.repo.resolve() not in opt.output.resolve().parents,
            "Write outputs outside the original repository")
    opt.output.mkdir(parents=True,exist_ok=True)
    d, match, r=load(opt.repo,opt.uci)
    p=main_protocol(d)
    pairs=compare_pairs(d)
    summary=pd.DataFrame([{"Method":label,**scores(df)} for label,df in p.groupby("Method",sort=False)])
    speeds=pd.DataFrame([{"Method":label,"Fn":fn,**scores(df)}
                         for (label,fn),df in p.groupby(["Method","Fn"],sort=False)])
    # Within each test fold/Fn, the best common prediction for a twin pair
    # is its observed mean. This oracle supplies a lower bound, not a model.
    twin=pairs[(pairs.Twins)&(pairs.Method=="3 dimensions")]
    floor=float(np.sqrt(np.sum(twin.Observed_delta**2)/2/len(d)))
    tr,te=train_test_split(np.arange(len(r)),test_size=.15,random_state=42)
    meta={"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,
          "scikit_learn":sklearn.__version__,"openpyxl":openpyxl.__version__,"matplotlib":matplotlib.__version__,
          "input_sha256":SHA,"geometric_twins_floor_rmse":floor,
          "n_hulls":int(d.Model.nunique()),"n_dimension_groups":int(d.Design_group.nunique()),
          "n_pair_comparisons_per_Fn":231,"max_error_RT_minus_Rf_minus_Rr":float(abs(r.RT-r.Rf-r.Rr).max()),
          "upstream_split_hulls_shared":int(len(set(d.Model.iloc[tr])&set(d.Model.iloc[te]))),
          "upstream_split_hulls_in_test":int(d.Model.iloc[te].nunique())}
    tables={"predictions":p,"pair_predictions":pairs,"absolute_scores":summary,"speed_scores":speeds,
            "pair_scores":pair_scores(pairs),"crosswalk":match,"original_table4":diagnostic_replication(d)}
    for fn,data in tables.items():
        data.to_csv(opt.output/f"{fn}.csv",index=False)
    figures(p,pairs,opt.output)
    (opt.output/"run_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(summary.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print(tables["pair_scores"].query('Fn_band=="All Fn"').to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print(json.dumps(meta,indent=2))


if __name__=="__main__":
    run()
