"""Cross-series screening using the Caprace/Fahrnholz Mendeley Data v4 CSV."""
import argparse
import hashlib
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SHA = "369a2dc305032526e16708dd91dd143dcbdbdae63fde9ae6c9344989a01e7a01"
TRAIN = "DELFT Series"
TEST = ("US Series", "Il Moro di Venezia' Series")
Y = "Rt*10^3/Delta"
TOL = 1e-10
RATIO = ["Lwl/Bwl", "Bwl/Tc"]
HYDRO = ["Cp", "Lcb/Lwl"]
S = ["Lwl/Vol^(1/3)"]
FEATURES = {
    "Fn only": [], "Ratios": RATIO, "Ratios + Cp/LCB": RATIO + HYDRO,
    "Ratios + slenderness": RATIO + S,
    "Ratios + slenderness + Cp/LCB": RATIO + S + HYDRO,
}
ALL = RATIO + S + HYDRO
GRIDS = {"common": np.arange(10, 17) / 40,
         "broad": np.arange(8, 19) / 40}


def fit(tr, te, y, cols, learner):
    center = y.mean(axis=0)
    if not cols:
        return np.tile(center, (len(te), 1))
    scaler = StandardScaler().fit(tr[cols])
    x, z = scaler.transform(tr[cols]), scaler.transform(te[cols])
    if learner == "Ridge":
        reg = Ridge(alpha=1, fit_intercept=False)
    else:
        reg = KernelRidge(alpha=0.25, kernel="rbf", gamma=1 / len(cols))
    return reg.fit(x, y - center).predict(z) + center


def curves(s, grid):
    geoms, vals = [], []
    for _, q in s.groupby("Sysser", sort=True):
        z = q.sort_values("Fn")
        assert len(z.drop_duplicates(ALL)) == 1
        keep = (grid >= z.Fn.min()) & (grid <= z.Fn.max())
        pred = np.full(len(grid), np.nan)
        pred[keep] = np.interp(grid[keep], z.Fn, z[Y])
        geoms.append(z.iloc[0])
        vals.append(pred)
    return pd.DataFrame(geoms).reset_index(drop=True), np.asarray(vals)


def metric_rows(series, name, grid_name, learner, geom, y, mu, inside):
    ids = list(combinations(range(len(geom)), 2))
    a, b = np.asarray(ids).T
    d, p = y[b] - y[a], mu[b] - mu[a]
    ok = np.abs(d) > TOL
    rel = abs(d) / ((abs(y[b]) + abs(y[a])) / 2)
    tie = abs(p) <= TOL
    win = np.sign(d) == np.sign(p)
    correct = np.where(tie, .5, win)
    cost = np.where(tie, .5, ~win) * abs(d)
    denom = (abs(y[b]) + abs(y[a])) / 2
    for gap in (0., .05, .10):
        for scope in ("all", "range"):
            m = ok & (rel >= gap)
            use = inside if scope == "range" else np.ones(len(geom), bool)
            m &= use[a, None] & use[b, None]
            good = np.isfinite(y) & use[:, None]
            n = int(m.sum())
            if not n:
                continue
            yield {"series": series, "grid": grid_name, "learner": learner,
                   "inputs": name, "scope": scope, "gap": gap,
                   "hulls": int(use.sum()), "rows": int(good.sum()), "cases": n,
                   "bias": np.mean((mu-y)[good]), "rmse": np.sqrt(np.mean((mu-y)[good]**2)),
                   "ordering": correct[m].mean(), "regret": cost[m].mean(),
                   "relative_regret": (cost/denom)[m].mean()}


def run(d):
    assert d.shape == (1018, 21)
    assert not d.duplicated(["Serie", "Sysser", "Fn"]).any()
    assert d.groupby("Serie").size().loc[[TRAIN, *TEST]].tolist() == [702, 208, 108]
    assert d.groupby("Serie").Sysser.nunique().loc[[TRAIN, *TEST]].tolist() == [47, 9, 14]
    geom_d = d[d.Serie == TRAIN][ALL]
    out = []
    for gr, grid in GRIDS.items():
        tr, train_y = curves(d[d.Serie == TRAIN], grid)
        assert np.isfinite(train_y).all()
        for other in TEST:
            geom, real = curves(d[d.Serie == other], grid)
            assert not set(tr.Sysser) & set(geom.Sysser)
            if gr == "common":
                assert np.isfinite(real).all()
            # Same common marginal screen for both feature budgets; not joint support.
            ins = ((geom[ALL] >= geom_d.min()) & (geom[ALL] <= geom_d.max())).all(axis=1)
            for name, cols in FEATURES.items():
                for model in ("Ridge", "RBF") if cols else ("Baseline",):
                    mu = fit(tr, geom, train_y, cols, model)
                    # No data from test series enters the fit or the scaler.
                    out.extend(metric_rows(other, name, gr, model, geom, real, mu,
                                           ins.to_numpy()))
    return pd.DataFrame(out)


def audit_delft(d, path):
    from series_replication import load
    x = load(path)
    y = d[d.Serie == TRAIN].copy()
    y["Model"] = y.Sysser.astype(int)
    # This is provenance, not a rowwise equivalence of the targets.
    assert x.groupby("Model").size().equals(y.groupby("Model").size())
    pairs = [("Cp_4tu", "Cp_v4"), ("L_B", "Lwl/Bwl"),
             ("B_T", "Bwl/Tc"), ("LCB", "Lcb/Lwl")]
    z = x.drop_duplicates("Model").merge(y.drop_duplicates("Model"), on="Model",
                                         suffixes=("_4tu", "_v4"), validate="one_to_one")
    assert len(z) == 47
    return pd.DataFrame([{"4TU_variable": u, "Mendeley_variable": v,
                          "hulls": len(z), "max_abs_difference": abs(z[u] - z[v]).max()}
                         for u, v in pairs])


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("source", type=Path)
    arg.add_argument("output", type=Path)
    arg.add_argument("--delft-reference", type=Path)
    a = arg.parse_args()
    assert hashlib.sha256(a.source.read_bytes()).hexdigest() == SHA
    a.output.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(a.source, sep=";")
    scores = run(data)
    if a.delft_reference:
        audit_delft(data, a.delft_reference).to_csv(a.output / "external_delft_crosswalk.csv",
                                                   index=False)
    scores.to_csv(a.output / "external_scores.csv", index=False)
    shown = scores.query("gap==0 and scope=='all' and grid=='common'")
    assert set(shown[shown.series == TEST[0]].cases) == {252}
    assert set(shown[shown.series == TEST[1]].cases) == {637}
    assert np.allclose(shown[shown.learner == "Baseline"].ordering, 0.5)
    print(shown[["series", "learner", "inputs", "cases", "ordering",
                 "rmse", "regret", "relative_regret"]].to_string(index=False))
