# Ranking Sailing-Yacht Hulls by Resistance with Limited Geometry

Poorya Khorsandi and Ahmad Hajivand • Journal of Sailing Technology

The package contains analysis source code, a derived geometry lookup and selected aggregate tables. Obtain source data separately. No resistance observations, original workbook or source ZIP files are bundled. Read Supplementary Material S1 for definitions, version information and the workflow. The source data retain their respective licences. UCI content is credited to Gerritsma, Onnink and Versluis (1981), Yacht Hydrodynamics, DOI 10.24432/C5XG7R (CC BY 4.0). The scaled geometry table is derived from the Khorsandi project identified below. Differences compare computed workbook descriptors with those in UCI. The 4TU dataset is credited to Walker, Coraddu and Oneto (2025). The external source is Caprace and Faller Fahrnholz (2022), version 4.

## Quick check of Tables 4 and 5

Use Python 3.12 in a fresh virtual environment. Work in the directory containing these scripts. Leave Python assertion checking enabled. After installing the requirements, the only input needed for this route is the original UCI archive. The project CSV is an alternative with a separate hash check.

    python -m pip install -r requirements.txt
    python uci_screen.py uci.zip quick_results

This route uses geometry_diagnostics.csv, the published crosswalk in the original 22-block order with all three dimensions divided by the same reference length. It tests the reported scores without rebuilding the legacy workbook mapping. It writes four files for Tables 4 and 5 including one prediction file per task. To use the project copy instead, replace uci.zip with the path to yacht_hydro.csv. That route does not check equality against a separately obtained UCI archive.

## Reading the results

The summary folder contains selected aggregate outputs from the study. See S1 for the output map. To recheck their numerical relationships without source data, run

    python check_summaries.py

For the complete workflow below, use a new output directory outside the project clone. The script checks its inputs before fitting. A hash mismatch can reflect archive repackaging. Check the provider and version before comparing any output. The script never downloads input data. Use a separate writable output directory for each run.

## Inputs

Obtain these exact inputs from their providers. No network access is used by the analysis.

1. Clone the [legacy project](https://github.com/pooryakhorsand/ml_yacht_resistance_3parameters) into a directory called `upstream` and run `git -C upstream checkout --detach 0571d306bf732c64e59c7aa970a59cb76a63ac39`.
2. Download [UCI Yacht Hydrodynamics](https://doi.org/10.24432/C5XG7R) as `uci.zip`. SHA-256: `aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac`.
3. Download [4TU Delft v1](https://doi.org/10.4121/b4bfbbaf-63e9-4d37-8b88-5cb56be1ba2e.v1) ZIP as `dyshs.zip`. SHA-256: `43339691098a9773b13f312539dd5df1dece3c0369ca467c7eb44394b60a8a54`. 4TU source licence is CC BY-NC 4.0.
4. Extract `Sailboat Hull Resistance Dataset V01.csv` from [Caprace and Faller Fahrnholz, Sailboat Hull Resistance Dataset v4](https://doi.org/10.17632/gw23dgzn6h.4) and name a local copy `sailboat.csv`. The data are read with their original semicolon delimiter. SHA-256: `369a2dc305032526e16708dd91dd143dcbdbdae63fde9ae6c9344989a01e7a01`.

## Run

In an activated Python 3.12 virtual environment:

```sh
python -m pip install -r requirements.txt
python reproduce.py --repo upstream --uci uci.zip --archive dyshs.zip --sailboat sailboat.csv --output reproduced
```

The check at the end of each analysis verifies known dimensions, counts, baseline results, or key numerical invariants. Individual scripts also support their own CLI. To run just the external decision diagnostics:

```sh
python external_decisions.py sailboat.csv --output reproduced
```

## External outputs

- **external_changes.csv**: nontied pair–Froude cases and ordering accuracy for the two feature budgets, improved/worsened decision counts, mean observed gap for each change, and unscaled and pair-mean-scaled regret.
- **external_speed_bands.csv**: descriptive change in accuracy and regret for two descriptive speed bands, the lower three and upper four grid points.
- **external_descriptor_arms.csv**: ratio-only, ratio plus Cp, ratio plus LCB, and joint augmentation for both fixed learners. This is diagnostic feature-budget ablation, not causal attribution or external model selection.
- **external_deletions.csv**: omit each external hull in turn at evaluation only; then omit each Delft training hull in turn and refit both models with preprocessing on the remaining Delft hulls. These are one-at-a-time, not joint omissions.
- **external_deletion_ranges.csv**: min/max differences across omissions, not independent samples or inferential intervals.

Positive `delta_ordering` denotes improved ordering. Negative `delta_regret` denotes reduced normalized resistance cost. Each observation is a pair at a shared Froude number; many comparisons share a hull. Interpolation does not create independent tests. Compare qT outcomes only within the harmonized transfer archive. Input hashes and the historical Delft contrast preserve provenance. Do not infer instrument repeatability from rounded observations.


## Diagnostic outputs

- geometry_diagnostics.csv lists the scaled workbook triples, group labels and absolute matching discrepancies.
- choice_partition.csv attributes the ordering change to cases with a tied or a strict base prediction.
- force_sensitivity.csv applies a strict gap greater than twice a per-hull perturbation bound to the 4TU grid.
- matched_contrasts.csv gives the four signed pair differences and the historical polynomial contrast.
- The figures directory contains the four numbered figures in PNG and PDF. The scripts may write earlier diagnostic plots elsewhere. Only the numbered files are manuscript figures.

The historical contrast uses Table 3 of CIMNE publication 305 (2007), section 3.1. The comparison is within the original series. The external test families are US Sailing and Il Moro di Venezia, both in one harmonised archive. See the manuscript for limitations.
