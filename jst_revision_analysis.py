"""Reproduce the grouped robustness and matched-speed sensitivity for JST revision."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from analysis import load, require
from robust_screening import ARMS, series_folds, sign, uci_folds
from series_replication import interpolate, load as load_4tu

MODELS = {
    "Ridge": [(a, 0.) for a in (0.01, 0.1, 1., 10., 100.)],
    "RBF": list(product((0.025, 0.25, 2.5), (0.25, 1., 4.))),
}
DEFAULT = {"Ridge": (1., 0.), "RBF": (.25, 1.)}
MPS = np.arange(8, 19) / 10
GAPS = (0., .05, .10)


def training_weights(groups, balanced):
    if not balanced:
        return np.ones(len(groups))
    _, pos, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return len(groups) / (len(counts) * counts[pos])


def predict(x, y, t, g, balanced, learner, params):
    weights = training_weights(g, balanced)
    standard = StandardScaler().fit(x, sample_weight=weights)
    x, t = standard.transform(x), standard.transform(t)
    alpha, gamma_mult = params
    mu = np.average(y, axis=0, weights=weights)
    if learner == "Ridge":
        reg = Ridge(alpha=alpha, fit_intercept=False)
    else:
        reg = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma_mult / x.shape[1])
    return reg.fit(x, y - mu, sample_weight=weights).predict(t) + mu


def tune(x, y, groups, balanced, learner):
    grid = MODELS[learner]
    errors = []
    for group in np.unique(groups):
        k = groups != group
        e = []
        for p in grid:
            fit = predict(x[k], y[k], x[~k], groups[k], balanced, learner, p)
            e.append(np.mean((fit - y[~k]) ** 2))
        errors.append(e)
    return grid[np.argmin(np.mean(errors, axis=0))]


def pair_metrics(a, b, pa, pb):
    delta, guess = b - a, pb - pa
    pref, actual = sign(guess), sign(delta)
    scaled = abs(delta) / ((abs(b) + abs(a)) / 2)
    order = np.where(actual != 0, (pref == actual) + .5 * (pref == 0), np.nan)
    regret = np.where(pref == 0, .5, (pref != actual).astype(float)) * abs(delta)
    rel_loss = np.where(pref == 0, .5, (pref != actual).astype(float)) * scaled
    return order, regret, rel_loss, scaled


def audit(data, dataset, raw=None):
    splits = uci_folds(data) if dataset == "UCI" else series_folds(data)
    scores, choices, speed = [], [], []
    raw_curves = {} if raw is None else {
        k: s.sort_values("v") for k, s in raw.groupby("Model")
    }
    for tr, te, pairs, fold, grouper in splits:
        yr = tr.pivot(index="Model", columns="Fn", values="Observed")
        yt = te.pivot(index="Model", columns="Fn", values="Observed")
        g = tr.groupby("Model")[grouper].first().loc[yr.index].to_numpy()
        require(not set(tr[grouper]) & set(te[grouper]), "Outer group leakage")
        require(not set(tr.Model) & set(te.Model), "Outer hull leakage")
        gx = tr.drop_duplicates("Model").set_index("Model").loc[yr.index]
        gt = te.drop_duplicates("Model").set_index("Model").loc[yt.index]
        obs = yt.to_numpy()
        aa, bb = (yt.index.get_indexer(ids) for ids in zip(*pairs))
        for arm, features in ARMS.items():
            x, t = gx[features].to_numpy(), gt[features].to_numpy()
            for model, grid in MODELS.items():
                for bal in (False, True) if dataset == "4TU" else (False,):
                    chosen = tune(x, yr.to_numpy(), g, bal, model)
                    choices.append((dataset, fold, arm, model, bal, *chosen))
                    for run in [*grid, "Nested"]:
                        params = chosen if run == "Nested" else run
                        hat = predict(x, yr.to_numpy(), t, g, bal, model, params)
                        code = "Nested" if run == "Nested" else str(run)
                        b = pair_metrics(obs[aa], obs[bb], hat[aa], hat[bb])
                        for gap in GAPS:
                            ok = (b[3] >= gap) & np.isfinite(b[0])
                            scores.append((dataset, fold, arm, model, bal, code, gap,
                                           ok.sum(), *[v[ok].sum() for v in b[:3]]))
                        if raw is None or bal or run != DEFAULT[model]:
                            continue
                        for i, j in zip(aa, bb):
                            left, right = raw_curves[yt.index[i]], raw_curves[yt.index[j]]
                            va = yt.columns.to_numpy() * np.sqrt(9.81 * gt.LWL.iloc[i])
                            vb = yt.columns.to_numpy() * np.sqrt(9.81 * gt.LWL.iloc[j])
                            lo = max(left.v.min(), right.v.min(), va.min(), vb.min())
                            hi = min(left.v.max(), right.v.max(), va.max(), vb.max())
                            v = MPS[(MPS >= lo) & (MPS <= hi)]
                            b = pair_metrics(np.interp(v, left.v, left.Observed),
                                             np.interp(v, right.v, right.Observed),
                                             np.interp(v, va, hat[i]),
                                             np.interp(v, vb, hat[j]))
                            ok = np.isfinite(b[0])
                            for v0, s, r, rr in zip(v[ok], *[a[ok] for a in b[:3]]):
                                speed.append((fold, arm, model, v0, s, r, rr))
    cols = ["Data", "Fold", "Arm", "Learner", "Balanced", "Setting", "Gap"]
    metrics = ["N", "Correct", "Regret", "Relative_loss"]
    return (pd.DataFrame(scores, columns=cols + metrics),
            pd.DataFrame(choices, columns=cols[:5] + ["Alpha", "Gamma_mult"]),
            pd.DataFrame(speed, columns=cols[1:4] + ["V", *metrics[1:]]))


def summarise(q, by):
    k = q.groupby(by, as_index=False).sum(numeric_only=True)
    for c in ("Correct", "Regret", "Relative_loss"):
        k[c] /= k.N
    return k


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "uci", "archive", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    require(a.repo.resolve() not in [a.output.resolve(), *a.output.resolve().parents],
            "Write outputs outside the original repository")
    a.output.mkdir(parents=True, exist_ok=True)
    u = load(a.repo, a.uci)[0]
    v = load_4tu(a.archive)
    u0, uc, _ = audit(u, "UCI")
    v0, vc, ev = audit(interpolate(v), "4TU", v)
    detail = pd.concat([u0, v0], ignore_index=True)
    keys = ["Data", "Arm", "Learner", "Balanced", "Setting", "Gap"]
    mean = summarise(detail.drop(columns="Fold"), keys)
    family = summarise(v0, keys + ["Fold"])
    macro = (family[family.N > 0].groupby(keys, as_index=False)
             [["Correct", "Regret", "Relative_loss"]].mean())
    equal = ev.groupby(["Learner", "Arm"], as_index=False).agg(
        N=("V", "size"), Correct=("Correct", "mean"), Regret=("Regret", "mean"),
        Relative_loss=("Relative_loss", "mean"))
    eq_family = ev.groupby(["Learner", "Arm", "Fold"], as_index=False).agg(
        N=("V", "size"), Correct=("Correct", "mean"), Regret=("Regret", "mean"))
    flat = mean.set_index(keys)
    for data, n, expected in [("UCI", 3185, (.65934065934, .78618524333)),
                              ("4TU", 3094, (.84680025857, .86263736264))]:
        for arm, target in zip(ARMS, expected):
            row = flat.loc[(data, arm, "Ridge", False, "(1.0, 0.0)", 0.)]
            require(row.N == n and abs(row.Correct - target) < .001,
                    "Fixed-ridge baseline not reproduced")
    require(eq_family.Fold.nunique() == 6 and ev.V.between(.8, 1.8).all(),
            "Invalid matched-speed grid or missing series")
    for name, result in [
        ("revision_grid_and_tuned", mean), ("revision_series_results", family),
        ("revision_series_macro", macro),
        ("revision_inner_choices", pd.concat([uc, vc], ignore_index=True)),
        ("revision_equal_speed", equal), ("revision_equal_speed_by_series", eq_family),
    ]:
        result.to_csv(a.output / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
