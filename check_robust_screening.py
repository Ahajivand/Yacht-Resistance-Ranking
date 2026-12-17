"""Check the extension's paired holdouts and reporting invariants."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

p=Path(sys.argv[1])
r=pd.read_csv(p/"screening_heldout_pairs.csv")
nr=r.groupby(["Dataset","Arm"]).size()
assert nr.loc["UCI"].eq(3234).all() and nr.loc["4TU"].eq(3094).all()
assert r.Training_median.gt(0).all()
assert not r.duplicated(["Dataset","Arm","Model_A","Model_B","Fn"]).any()
u=r[(r.Dataset=="UCI")&(r.Group_A==r.Group_B)&(r.Arm=="Dimensions")]
assert len(u)==56 and np.abs(u[["Ridge_delta","Kernel_delta"]]).to_numpy().max()<1e-10
x=pd.read_csv(p/"selective_screening.csv")
assert (x.Wrong<=x.Scored).all() and (x.Scored+x.Accepted_with_observed_tie==x.Accepted).all()
for _,q in x.groupby(["Dataset","Arm","Speed_band","Rule"]):
    assert q.sort_values("Margin").Accepted.is_monotonic_decreasing
m=x.pivot(index=["Dataset","Arm","Speed_band","Margin"], columns="Rule", values="Accepted")
assert (m["Ridge + kernel agreement"]<=m["Ridge only"]).all()
i=pd.read_csv(p/"comparison_influence.csv")
assert i.groupby(["Dataset","Learner"]).size().loc["UCI"].eq(18).all()
assert i.groupby(["Dataset","Learner"]).size().loc["4TU"].eq(6).all()
print("Robust screening checks passed.")
