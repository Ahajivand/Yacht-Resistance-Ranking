"""Sensitivity and selective screening using exactly the paper's outer holdouts."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis import load, DIMS, require, speedwise, plt
from series_replication import load as load_4tu, interpolate

MEASURED = DIMS + ["Cp", "LCB"]
ARMS = {"Dimensions": DIMS, "Dimensions + Cp + LCB": MEASURED}
# These are exploratory sensitivity settings, not measurement error or calibrated cutoffs.
RELATIVE_GAPS = (0, .01, .025, .05, .10)
PREDICTED_MARGINS = (0, .01, .02, .05, .10)
BANDS = (("All", 0, 1), ("Low", 0.125, 0.225), ("Mid", 0.25, 0.325), ("High", 0.35, 0.45))
TOL = 1e-10


def kernel_predict(tr, te, features):
    # Standardization and the response intercept are learned exclusively on training hulls.
    y = tr.pivot(index="Model", columns="Fn", values="Observed")
    require(y.notna().all().all(), "Incomplete training grid")
    x = tr.drop_duplicates("Model").set_index("Model").loc[y.index, features]
    t = te.drop_duplicates("Model").set_index("Model").sort_index()
    mu = y.mean()
    model = make_pipeline(StandardScaler(), KernelRidge(alpha=0.25, kernel="rbf", gamma=1/len(features)))
    p = model.fit(x, y - mu).predict(t[features]) + mu.to_numpy()
    return p[t.index.get_indexer(te.Model), y.columns.get_indexer(te.Fn)]


def uci_folds(d):
    groups = sorted(d.Design_group.unique())
    for i, j in list(combinations(groups, 2)) + [(g, g) for g in groups]:
        te = d[d.Design_group.isin([i, j])]
        tr = d[~d.Design_group.isin([i, j])]
        aa = te.loc[te.Design_group == i, "Model"].unique()
        bb = te.loc[te.Design_group == j, "Model"].unique()
        pairs = list(combinations(aa, 2)) if i == j else [(a, b) for a in aa for b in bb]
        if pairs:
            yield tr, te, pairs, f"{i}:{j}", "Design_group"


def series_folds(d):
    for group, te in d.groupby("Series"):
        tr = d[d.Series != group]
        yield tr, te, list(combinations(sorted(te.Model.unique()), 2)), str(group), "Series"


def paired_rows(d, dataset):
    out = []
    folds = uci_folds(d) if dataset == "UCI" else series_folds(d)
    for tr, te, pairs, fold, g in folds:
        require(not(set(tr.Model) & set(te.Model)) and not(set(tr[g]) & set(te[g])), "Holdout leakage")
        med = tr.groupby("Fn").Observed.median()
        require(med.gt(0).all(), "Non-positive training median")
        for arm, features in ARMS.items():
            curves = te.assign(Ridge=speedwise(tr,te,features), Kernel=kernel_predict(tr,te,features))
            curves = curves.set_index(["Model", "Fn"]).sort_index()
            for a, b in pairs:
                x, y = curves.loc[a], curves.loc[b]
                require(x.index.equals(y.index), "Inconsistent pair speeds")
                q = pd.DataFrame({
                    "Fn": x.index, "A_observed": x.Observed.to_numpy(), "B_observed": y.Observed.to_numpy(),
                    "Ridge_delta": (y.Ridge-x.Ridge).to_numpy(), "Kernel_delta": (y.Kernel-x.Kernel).to_numpy(),
                    "Training_median": med.loc[x.index].to_numpy(),
                }).assign(Dataset=dataset, Arm=arm, Model_A=a, Model_B=b, Group_A=int(x[g].iloc[0]),
                          Group_B=int(y[g].iloc[0]), Fold=fold)
                out.append(q)
    r = pd.concat(out, ignore_index=True)
    require(not r.duplicated(["Arm","Model_A","Model_B","Fn"]).any(), "Repeated pair")
    require(len(r) == 2*(3234 if dataset=="UCI" else 3094), "Unexpected comparison count")
    r["Observed_delta"] = r.B_observed - r.A_observed
    r["Observed_relative_gap"] = abs(r.Observed_delta) / ((abs(r.A_observed) + abs(r.B_observed))/2)
    return r


def sign(x):
    return np.sign(np.where(abs(x) <= TOL, 0, x))


def sensitivity(r):
    rows = []
    for (ds, arm), s in r.groupby(["Dataset","Arm"],sort=False):
        for band, lo, hi in BANDS:
            q = s[s.Fn.between(lo,hi)]
            for lim in RELATIVE_GAPS:
                t = q[(q.Observed_relative_gap >= lim) & (abs(q.Observed_delta)>TOL)]
                y = sign(t.Observed_delta)
                for label in ["Ridge", "Kernel"]:
                    p = sign(t[f"{label}_delta"])
                    utility = (p==y).astype(float) + .5*(p==0)
                    rows.append(dict(Dataset=ds,Arm=arm,Speed_band=band,Observed_min_relative_gap=lim,
                                     Learner=label,Eligible=len(t),Score=float(np.mean(utility)) if len(t) else np.nan))
    return pd.DataFrame(rows)


def selective(r):
    rows = []
    for (ds, arm), s in r.groupby(["Dataset","Arm"],sort=False):
        for band, lo, hi in BANDS:
            q = s[s.Fn.between(lo,hi)]
            z = sign(q.Observed_delta)
            rr, kk = sign(q.Ridge_delta), sign(q.Kernel_delta)
            mag_r, mag_k = abs(q.Ridge_delta), abs(q.Kernel_delta)
            for margin in PREDICTED_MARGINS:
                m = margin * q.Training_median
                for rule, chosen in [
                    ("Ridge only", (rr!=0)&(mag_r>=m)),
                    ("Ridge + kernel agreement", (rr!=0)&(rr==kk)&(mag_r>=m)&(mag_k>=m)),
                ]:
                    actionable = chosen&(z!=0)
                    wrong = actionable&(rr!=z)
                    rows.append(dict(Dataset=ds,Arm=arm,Speed_band=band,Rule=rule,Margin=margin,
                                     Total=len(q),Accepted=int(chosen.sum()),Accepted_with_observed_tie=int((chosen&(z==0)).sum()),
                                     Scored=int(actionable.sum()),Wrong=int(wrong.sum()),
                                     Coverage=float(np.mean(chosen)),
                                     Wrong_fraction=float(wrong.sum()/actionable.sum()) if actionable.any() else np.nan,
                                     Mean_regret_given_decision=float(np.mean(np.where(rr[actionable]!=z[actionable],
                                                abs(q.Observed_delta.to_numpy()[actionable]),0))) if actionable.any() else np.nan))
    return pd.DataFrame(rows)


def influence(r):
    # Reweight the existing held-out comparisons by deleting all touching one group;
    # this is a dependence-aware descriptive check, not refitting or a confidence interval.
    out=[]
    for ds,q in r.groupby("Dataset",sort=False):
        for group in sorted(set(q.Group_A)|set(q.Group_B)):
            w=q[(q.Group_A!=group)&(q.Group_B!=group)&(abs(q.Observed_delta)>TOL)]
            for learner in ["Ridge","Kernel"]:
                arm_scores={}
                for arm,s in w.groupby("Arm"):
                    pred=sign(s[f"{learner}_delta"])
                    arm_scores[arm]=float(np.mean((pred==sign(s.Observed_delta)).astype(float)+.5*(pred==0)))
                out.append(dict(Dataset=ds,Excluded_group=group,Learner=learner,
                                Dimension_score=arm_scores["Dimensions"],Measured_score=arm_scores["Dimensions + Cp + LCB"],
                                Score_change=arm_scores["Dimensions + Cp + LCB"]-arm_scores["Dimensions"]))
    return pd.DataFrame(out)


def draw(sel, out):
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    colors = {"Dimensions":"#ae5100", "Dimensions + Cp + LCB":"#30549b"}
    unit = {"Ridge only":"-", "Ridge + kernel agreement":"--"}
    for ax, dataset in zip(axes, ["UCI","4TU"]):
        q=sel[(sel.Dataset==dataset)&(sel.Speed_band=="All")]
        for (arm,rule), s in q.groupby(["Arm","Rule"],sort=False):
            ax.plot(s.Coverage*100, s.Wrong_fraction*100, marker="o",ms=3,linestyle=unit[rule],color=colors[arm],
                    label=f"{arm}; {'single' if rule=='Ridge only' else 'agreement'}")
        ax.set(title=dataset, xlabel="Pairs receiving a decision (%)",ylabel="Wrong decisions among scored cases (%)")
        ax.grid(alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(fontsize=6,frameon=False)
    for ext in ["pdf","png"]:
        fig.savefig(out/f"risk_coverage.{ext}",dpi=300)
    plt.close(fig)


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo",type=Path,required=True)
    cli.add_argument("--uci",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require(args.output.resolve()!=args.repo.resolve() and args.repo.resolve() not in args.output.resolve().parents,
            "Write outputs outside the original repository")
    args.output.mkdir(parents=True,exist_ok=True)
    u=load(args.repo,args.uci)[0]
    v=interpolate(load_4tu(args.archive))
    rows=pd.concat([paired_rows(u,"UCI"),paired_rows(v,"4TU")],ignore_index=True)
    # A deterministic model must also tie identical-feature UCI pairs in this refit.
    twin=rows[(rows.Dataset=="UCI")&(rows.Group_A==rows.Group_B)&(rows.Arm=="Dimensions")]
    require(len(twin)==56 and (abs(twin[["Ridge_delta","Kernel_delta"]])<TOL).all().all(), "Twin invariance failure")
    g=sensitivity(rows);s=selective(rows);h=influence(rows)
    for name,q in [("screening_heldout_pairs",rows),("observed_gap_sensitivity",g),
                   ("selective_screening",s),("comparison_influence",h)]:
        q.to_csv(args.output/f"{name}.csv",index=False)
    draw(s,args.output)
    print(g.query('Speed_band=="All" and Observed_min_relative_gap in [0,.05,.1]').to_string(index=False))
    print(s.query('Speed_band=="All" and Margin in [0,.02,.05] and Arm=="Dimensions + Cp + LCB"').to_string(index=False))
    print(h.groupby(["Dataset","Learner"]).Score_change.agg(["min","max"]).to_string())

if __name__=="__main__":
    run()
