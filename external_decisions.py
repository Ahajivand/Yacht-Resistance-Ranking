"""Hull-level perturbations and decision-cost diagnostics for yacht transfer."""
import argparse
import hashlib
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from external_validation import SHA, TRAIN, TEST, TOL, RATIO, HYDRO, GRIDS, curves, fit

LEARNERS = ("Ridge", "RBF")
DELFT_GRIDS = ("common",)
FEATURES = (RATIO, RATIO + HYDRO)
METRICS = ("ordering", "regret", "relative_regret")
BANDS = (("all", (0.25, 0.4)), ("low", (0.25, 0.30)), ("high", (0.325, 0.4)))

def decisions(y, p, grid, mask=None, speed=None):
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    if speed is None:
        speed = np.ones(len(grid), dtype=bool)
    a, b = np.asarray(list(combinations(np.flatnonzero(mask), 2))).T
    ya, yb = y[a][:, speed], y[b][:, speed]
    true = yb - ya
    pred = (p[b] - p[a])[:, speed]
    valid = np.isfinite(true) & np.isfinite(pred) & (np.abs(true) > TOL)
    sign = np.where(np.abs(pred) <= TOL, 0, np.sign(pred))
    score = np.where(sign == 0, .5, np.sign(true) == sign)
    regret = (1 - score) * np.abs(true)
    return (true[valid], sign[valid], score[valid], regret[valid],
            (regret / ((np.abs(ya) + np.abs(yb)) / 2))[valid])

def summary(x):
    return np.array([x[2].mean(), x[3].mean(), x[4].mean()])

def diagnostics(series, learner, grid, y, predictions, ts, grid_name):
    base, new = (decisions(y, pred, grid) for pred in predictions)
    assert np.array_equal(base[0], new[0])
    assert len(base[0]) in (252, 637)
    diff = summary(new) - summary(base)
    changes = np.sign(new[2] - base[2])
    gain, loss = changes > 0, changes < 0
    return {"series": series, "learner": learner, "grid": grid_name,
            "hulls": len(ts), "cases": len(base[0]),
            "base_ordering": summary(base)[0], "aug_ordering": summary(new)[0],
            "base_regret": summary(base)[1], "aug_regret": summary(new)[1],
            "base_relative_regret": summary(base)[2],
            "aug_relative_regret": summary(new)[2],
            "better_cases": int(gain.sum()), "worse_cases": int(loss.sum()),
            "unchanged_cases": int((changes == 0).sum()),
            "base_ties": int((base[1] == 0).sum()), "aug_ties": int((new[1] == 0).sum()),
            "mean_observed_gap_better": np.abs(base[0][gain]).mean(),
            "mean_observed_gap_worse": np.abs(base[0][loss]).mean(),
            "cost_avoided_total": (base[3] - new[3])[gain].sum(),
            "cost_added_total": (new[3] - base[3])[loss].sum(),
            **dict(zip(("delta_" + col for col in METRICS), diff))}

def perturb(kind, hid, series, grid_name, learner, y, predictions, grid, mask=None):
    base, new = (decisions(y, pred, grid, mask) for pred in predictions)
    return {"series": series, "learner": learner, "grid": grid_name, "type": kind,
            "removed_id": hid, "cases": len(base[0]),
            **dict(zip(("delta_" + col for col in METRICS), summary(new) - summary(base)))}

def run(d):
    assert d.shape == (1018, 21)
    assert not d.duplicated(["Serie", "Sysser", "Fn"]).any()
    outputs = {"changes": [], "deletions": [], "speed_bands": [], "descriptor_arms": []}
    for gr in DELFT_GRIDS:
        grid = GRIDS[gr]
        tr, train_y = curves(d[d.Serie == TRAIN], grid)
        assert np.isfinite(train_y).all() and len(tr) == 47
        for series, n_hulls in zip(TEST, (9, 14)):
            ts, y = curves(d[d.Serie == series], grid)
            assert np.isfinite(y).all() and len(ts) == n_hulls
            assert not set(ts.Sysser) & set(tr.Sysser)
            for learner in LEARNERS:
                predictions = [fit(tr, ts, train_y, features, learner) for features in FEATURES]
                outputs["changes"].append(diagnostics(series, learner, grid, y, predictions, ts, gr))
                arms = (("Ratios", predictions[0]),
                        ("Ratios + Cp", fit(tr, ts, train_y, RATIO + [HYDRO[0]], learner)),
                        ("Ratios + LCB", fit(tr, ts, train_y, RATIO + [HYDRO[1]], learner)),
                        ("Ratios + Cp/LCB", predictions[1]))
                for arm, pred in arms:
                    z = decisions(y, pred, grid)
                    outputs["descriptor_arms"].append({"series": series, "learner": learner,
                        "inputs": arm, "cases": len(z[0]), **dict(zip(METRICS, summary(z)))})
                for label, (lo, hi) in BANDS:
                    speed = (grid >= lo) & (grid <= hi)
                    a, b = (decisions(y, pred, grid, speed=speed) for pred in predictions)
                    outputs["speed_bands"].append({"series": series, "learner": learner,
                        "band": label, "min_fn": lo, "max_fn": hi, "cases": len(a[0]),
                        **dict(zip(("delta_" + col for col in METRICS), summary(b) - summary(a)))})
                for j, hull in enumerate(ts.Sysser):
                    keep = np.arange(len(ts)) != j
                    outputs["deletions"].append(perturb("held-out hull omitted", hull,
                        series, gr, learner, y, predictions, grid, keep))
                for j, hull in enumerate(tr.Sysser):
                    keep = np.arange(len(tr)) != j
                    new = [fit(tr[keep], ts, train_y[keep], features, learner) for features in FEATURES]
                    outputs["deletions"].append(perturb("Delft hull omitted and refit", hull,
                        series, gr, learner, y, new, grid))
    data = {k: pd.DataFrame(v) for k, v in outputs.items()}
    keys = ["series", "learner", "type"]
    cols = ["delta_" + m for m in METRICS]
    data["deletion_ranges"] = (data["deletions"].groupby(keys)[cols].agg(["min", "max"])
                                .reset_index())
    data["deletion_ranges"].columns = ["_".join(v).rstrip("_") for v in data["deletion_ranges"].columns]
    expected = ((.78174603, .81349206), (.83730159, .85714286),
                (.79905808, .73783359), (.78806907, .68916797))
    assert np.allclose(data["changes"][["base_ordering", "aug_ordering"]], expected, rtol=0, atol=1e-7)
    assert len(data["deletions"]) == 234
    assert len(data["descriptor_arms"]) == 16
    assert np.allclose(data["changes"].delta_regret * data["changes"].cases,
        data["changes"].cost_added_total - data["changes"].cost_avoided_total)
    assert all((data["changes"].better_cases + data["changes"].worse_cases +
                data["changes"].unchanged_cases) == data["changes"].cases)
    return data

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original CC BY 4.0 Mendeley Data v4 primary CSV")
    parser.add_argument("--output", type=Path, help="Folder for the derived CSVs")
    args = parser.parse_args()
    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if digest != SHA:
        parser.error(f"unexpected source hash: {digest}")
    data = run(pd.read_csv(args.source, sep=";"))
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
        for k, frame in data.items():
            frame.to_csv(args.output / ("external_" + k + ".csv"), index=False)
    for k in ("changes", "deletion_ranges", "speed_bands"):
        print(k, data[k].to_string(index=False), sep="\n")

if __name__ == "__main__":
    main()

