"""Reproduce the two-term historical Delft contrast; not external validation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import load, require

# CIMNE (2007), report CIMNE 305, Table 3.
# Only the LCB terms are needed: the other terms cancel for these four pairs.
A3 = [-.0190, -.0214, -.0153, -.0021, .0478, .1211, .1711, .3168,
      .5725, 1.009, 1.540, 1.934, 2.265, 2.871]
A4 = [-.0046, -.0062, -.0062, -.0043, .0041, .0176, .0273, .0570,
      .0930, .1476, .2142, .2690, .3266, .4519]
PAIRS = ((10, 11), (12, 13), (17, 18), (19, 20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "uci", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    arg = parser.parse_args()
    require(arg.repo.resolve() not in [arg.output.resolve(), *arg.output.resolve().parents],
            "Write outputs outside the original repository")
    arg.output.mkdir(parents=True, exist_ok=True)
    data = load(arg.repo, arg.uci)[0].set_index("Model")
    blocks = []
    for a, b in PAIRS:
        aa, bb = data.loc[a], data.loc[b]
        common = ["Cp", "L_volume", "B_T", "L_B", "Design_group", "Fn"]
        require(np.array_equal(aa[common], bb[common]), "Unmatched geometry")
        require(aa.LCB.eq(0).all() and bb.LCB.eq(-5).all(), "Unexpected LCB order")
        observed = bb.Observed.to_numpy() - aa.Observed.to_numpy()
        delft = -5 * np.asarray(A3) + 25 * np.asarray(A4)
        blocks.append(pd.DataFrame({"A": a, "B": b, "Fn": aa.Fn.to_numpy(),
                                    "Observed_delta": observed, "Delft_delta": delft}))
    out = pd.concat(blocks, ignore_index=True)
    require(len(out) == 56 and np.isclose(out.Delft_delta.min(), -3.16),
            "Delft contrast changed")
    out.to_csv(arg.output / "revision_delft_contrast.csv", index=False)


if __name__ == "__main__":
    main()
