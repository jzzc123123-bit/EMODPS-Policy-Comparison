# EMODPS Policy Comparison

[English experiment guide](experiments/README.md) · [中文运行说明](experiments/README.zh-CN.md)

How does the choice of policy function affect the trade-offs found by evolutionary multi-objective direct policy search (EMODPS)? This repository runs six policy functions on the shallow lake and Susquehanna reservoir problems. It includes the input data, Fortran simulators, ε-NSGAII optimizer, and independent tests.

| Case | State inputs | Actions | Objectives | Training | Independent test |
|---|---|---|---|---|---|
| [Shallow lake](experiments/lake_problem/) | 1 or 5 | 1 | 4 | 100 simulated 100-year sequences | 1,000 new 100-year sequences |
| [Susquehanna reservoir](experiments/susquehanna/) | 2, 6 or 12 | 4 | 6 | 1932 hydrology | The following 66 years |

The six methods are improved Gaussian RBF, Wendland C², Trend-Wendland C², additive cubic B-splines, and soft- and hard-gated Sparse SG-PWA. A separate matched control changes the Gaussian radius settings.

## Run a short test

Use Python 3.11 and a Fortran compiler with OpenMP. The [setup guide](experiments/README.md#setup-and-first-run) covers Windows and Linux. Run these commands from the repository root.

~~~sh
python -m pip install -r experiments/requirements.txt
python experiments/build.py
python experiments/susquehanna/prepare_data.py
python experiments/lake_problem/main_lake.py --smoke
python experiments/susquehanna/main_susquehanna.py --smoke
~~~

Each test runs 500 search evaluations and reevaluates the final ε-archive on the full independent test set. Results are written to experiments/results/smoke/. The three CSV files for each run share a policy ID that links the parameters, training objectives and test objectives.

## Reproduce the experiments

List the 300 main searches and 50 matched radius controls without starting any optimization.

~~~sh
python experiments/run.py --suite all --list
~~~

To run a single full-budget search, choose the case, input count, method and seed.

~~~sh
python experiments/run.py --case lake --inputs 1 --family Gaussian_RBF --seed 10 --resume
~~~

Each full lake search uses one million evaluations and each reservoir search uses two million. See the [run guide](experiments/README.md#run-the-paper-configurations) for the complete suites, checkpoint handling and [numerical reproducibility checks](experiments/README.md#outputs-and-checks). Search results may differ across platforms.

## Code and data sources

The [policy functions](src/dps_policylib/) are included from [DPS-PolicyLib](https://github.com/jzzc123123-bit/DPS-PolicyLib/tree/9fa94a34c0c139635af898ecdfdf0b9c94aecc64). All inputs needed to run both cases are included. See the [source and license notes](experiments/README.md#provenance) for MUSEH2O and the policy library.
