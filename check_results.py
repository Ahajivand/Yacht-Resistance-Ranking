"""Small reproducibility assertions for the paper's reported results."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

p=Path(sys.argv[1])
a=pd.read_csv(p/"absolute_scores.csv").set_index("Method")
legacy=pd.read_csv(p/"original_table4.csv").set_index(["Evaluation","Method"])
pairs=pd.read_csv(p/"pair_scores.csv").query('Fn_band=="All Fn"').set_index(["Scope","Method"])
pred=pd.read_csv(p/"predictions.csv")
assert pred.groupby(["Method","UCI_row"]).size().eq(1).all()
assert pred.groupby("Fold").Design_group.nunique().eq(1).all() and pred.Fold.nunique()==18
assert np.isclose(a.loc["3 dimensions","RMSE"],1.5033,atol=.00005)
assert np.isclose(a.loc["3 dimensions + Cp + LCB","RMSE"],.9048,atol=.00005)
assert np.isclose(pairs.loc[("Twins only","3 dimensions + LCB"),"Correct_pct"],100*51/54)
assert pairs.loc[("Twins only","3 dimensions"),"Predicted_tie_pct"]==100
assert np.isclose(legacy.loc[("LOHO","Gradient boosting (5 descriptors)"),"RMSE"],.9439,atol=.00005)
assert np.isclose(legacy.loc[("LOHO","Extra Trees (5 descriptors)"),"RMSE"],1.0111,atol=.00005)
s=pd.read_csv(p/"series_predictions.csv")
assert s.Series.nunique()==6 and s.Model.nunique()==47 and s.groupby("Method").size().eq(611).all()
assert s.groupby(["Method","Model","Fn"]).size().eq(1).all()
print("Reproducibility checks passed.")
