"""Reproduce the JST manuscript outputs from independently acquired input files."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "uci", "archive", "sailboat", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    arg = parser.parse_args()
    base = Path(__file__).resolve().parent
    repo, uci, archive, sailboat, output = (getattr(arg, k).resolve() for k in
        ("repo", "uci", "archive", "sailboat", "output"))
    if output == repo or repo in output.parents:
        parser.error("--output must be outside the legacy clone")
    if not all(p.is_file() for p in (uci, archive, sailboat)) or not repo.is_dir():
        parser.error("obtain all four source inputs before running")
    shared = ["--repo", repo, "--uci", uci, "--output", output]
    full = [*shared, "--archive", archive]
    env = dict(os.environ, MPLCONFIGDIR=str(output / ".matplotlib_cache"))
    for name, args in (
        ("analysis", shared),
        ("series_replication", ["--archive", archive, "--output", output]),
        ("robust_screening", full),
        ("jst_revision_analysis", full),
        ("jst_delft_context", shared),
        ("external_validation", [sailboat, output, "--delft-reference", archive]),
        ("external_decisions", [sailboat, "--output", output]),
        ("decision_checks", [output]),
        ("check_summaries", [output]),
        ("check_results", [output]),
        ("check_robust_screening", [output]),
        ("jst_figures", [output, output / "figures"]),
        ("jst_figure4_print", [output, output / "figures" / "Figure_4.png"]),
        ("jst_figure4_print", [output, output / "figures" / "Figure_4.pdf"]),
    ):
        print("Reproducing", name, flush=True)
        subprocess.run([sys.executable, "-B", str(base / (name + ".py")), *args],
                       check=True, env=env)
    print("All checks passed; outputs in", output)

if __name__ == "__main__":
    main()

