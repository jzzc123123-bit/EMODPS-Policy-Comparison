# Reproduce the two multi-objective policy searches

[中文运行说明](README.zh-CN.md)

Run from the root of this source checkout or the extracted reproduction package.
The two cases share the six policy families and the ε-NSGAII search engine.
Each run starts with a new population, simulates closed-loop decisions,
and reevaluates the entire final ε-archive on independent inputs.
No previously optimized parameters or analysis notebooks are needed.

## Setup and first run

Use 64-bit Python 3.11. The native models require a Fortran compiler with OpenMP.
On Linux use gfortran. On Windows use Intel oneAPI ifx with the Visual Studio
2022 C++ build tools. Start from an Intel command prompt or use the standard
oneAPI installation directory. ONEAPI_ROOT and DPS_RUNTIME_DIR can point to
a custom installation and its compiler runtime directory.

~~~sh
python -m pip install -r experiments/requirements.txt
python experiments/build.py
python experiments/susquehanna/prepare_data.py
python experiments/lake_problem/main_lake.py --smoke
python experiments/susquehanna/main_susquehanna.py --smoke
~~~

Both case launchers also default to a single smoke test when called without
arguments. The lake uses B = 1 and seed 10. The reservoir uses B = 2 and
seed 110. Both use Gaussian_RBF. To build a single simulator, add
--case lake or --case reservoir to the build command.

The smoke profile uses 500 search evaluations, moves the hard-tree
transitions to 100, 200 and 300 evaluations, and keeps the full independent
test set. Its outputs are in experiments/results/smoke/. Reserve
experiments/results/paper/ for scientific comparisons.

## Run the paper configurations

| Case | Inputs B | Actions | Search seeds | Evaluations per run | Main runs | Radius control |
|---|---|---|---|---|---|---|
| Shallow lake | 1, 5 | 1 | 10 through 100 in steps of 10 | 1,000,000 | 120 | 20 |
| Susquehanna | 2, 6, 12 | 4 | 110 through 200 in steps of 10 | 2,000,000 | 180 | 30 |

Available method IDs are Gaussian_RBF, Wendland_C2, Trend_Wendland_C2,
Cubic_BSpline, Sparse_SGPWA_soft and Sparse_SGPWA_hard. The separate
Gaussian_RBF_r01 control uses a physical radius initialized uniformly
and searched on a linear scale in [0.02, 1]. The main kernel methods use a
logarithmic encoding over [0.02, 3√B]. The control stores physical radii.
Only a private copy of the vector is transformed for the simulator.

List all 350 tasks without starting a search, or run a single full-budget task.

~~~sh
python experiments/run.py --suite all --list
python experiments/lake_problem/main_lake.py --inputs 5 --family Sparse_SGPWA_hard --seed 10
python experiments/susquehanna/main_susquehanna.py --inputs 12 --family Trend_Wendland_C2 --seed 110
~~~

Choose one suite. The main suite runs the six methods, radius runs the 50
matched controls, and all runs both. The combined budget is 560 million
evaluations plus gate-transition reevaluations and independent tests.
Each command processes its tasks sequentially, with two OpenMP threads per
simulation by default. Use --threads to select a thread count.

~~~sh
python experiments/run.py --suite main --resume
python experiments/run.py --suite radius --resume
python experiments/run.py --suite all --resume
~~~

Use filters to distribute disjoint tasks. For example, the following
command runs six methods for one reservoir input set and one search seed.

~~~sh
python experiments/run.py --suite main --case reservoir --inputs 6 --seed 120 --resume
~~~

Press Ctrl+C once to stop at a generation boundary. Repeat the command with
--resume to load the latest complete checkpoint and skip verified finished runs.
Only resume trusted local pickle files. Keep the original binary, code, inputs,
software versions and thread count when resuming. Use --output PATH for a fresh
results root. Never run the same job twice concurrently in one output directory.

## Model and optimizer details

- [Lake](lake_problem/model.py). The training sample consists of 100 independent
  sequences of 100 years, generated with NumPy RandomState using 1000 plus the
  search seed. The test set uses 1,000 sequences of 100 years and seed 99999.
  The bundled lake_problem/data/inflows.npz contains the original training
  inputs, keyed by run ID in inflows.json, and one common test set. Training
  arrays were matched against all 140 original lake run hashes. The two
  original host variants of each seed differ by at most 1.05e-17 per entry.
  B = 1 uses the latest phosphorus concentration. B = 5 uses four successive
  observations and the mean of the most recent three available values.
  The initial concentration and release are 0 and 0.10. Subsequent releases
  are mapped to [0.01, 0.10]. The native simulator preserves the original
  treatment of concentrations outside the nominal scaled range.
  Minimize the maximum across years of the scenario-mean phosphorus
  concentration. Maximize utility, inertia and reliability.
- [Susquehanna](susquehanna/model.py). Optimize on 1932 hydrology and test on
  the next 66 years in one continuous simulation. Initial levels are 108.5 ft
  at Conowingo and 505 ft at Muddy Run. Select three withdrawals and one target
  release every four hours. The 12-input setting augments the six-input stream
  with six hydrologic variables. The recreation comparison uses feet for both
  reservoir level and target. Maximize annual hydropower revenue in millions
  of USD, three supply reliabilities and recreation reliability. Minimize the
  environmental shortage index.
- [Search engine](eps_engine.py). Platypus 1.1.0 ε-NSGAII starts with 100
  policies. Lake ε values are 0.05 for all objectives. Reservoir ε values are
  (0.5, 0.05, 0.05, 0.05, 0.001, 0.05) in output order. Search stops at the
  first generation boundary at or beyond the target. The log records the actual
  count, archive progress, hypervolume and any restart. Separate
  [operators](policy_operators.py) handle tree selectors.
- Soft routing uses τ = 0.04. Hard-tree training begins at 0.08, falls to
  0.04 and 0.015, then switches to strict thresholds. The transitions occur at
  170k, 330k and 400k evaluations for the lake and 250k, 500k and 600k for the
  reservoir. Existing population and archive members are reevaluated at each
  transition. These evaluations are counted separately.

## Outputs and checks

Under the selected profile and case, csv/B01/Gaussian_RBF/10_variables.csv
contains policy vectors for one example configuration. The adjacent
10_solution.csv and 10_test.csv contain training and test objectives. Within
one run, policy_id is the one-based row index in the final ε-archive.
Test rows retain the training order without filtering or reoptimization.

- archives/*_final.npz contains epsilon_x, epsilon_f, unbounded_x, unbounded_f
  and independent test objectives (oos_objs or oos_hist66_objs).
- runs/*.json contains the configuration, input hashes, solver progress,
  evaluation counts, transitions and checksums.
- checkpoints/ contains the solver, archives and random number generator states.

~~~sh
python experiments/test_experiments.py -v
python experiments/run.py --suite all --smoke --resume
~~~

The tests check task counts, data partitions, all method interfaces, hard
transitions, restart equivalence and CSV alignment. The second command exercises
one seed for each of 35 configurations. The original study used multiple Linux
and Windows hosts. Even with fixed inputs, floating-point differences in
simulation can change later search decisions.

With identical inputs on Windows, both the original and packaged workers
produced identical training archives for all 35 smoke runs. The 105 CSV
tables matched the NPZ archives for 3,170 independently tested policies.
The full 350-run experiment was not repeated. The first ten progress records
of the B = 1 Gaussian lake run with seed 20 matched the earlier Windows run.
For the B = 2 Gaussian reservoir case with seed 110, the two Windows workers
both retained 174 ε-archive policies at 1,000 evaluations. The original Linux
record had 170. The check does not isolate the source of this difference.
Bitwise identical archives across platforms are not guaranteed.

## Provenance

The case organization and output conventions follow Jazmin Zatarain Salazar's
[MUSEH2O](https://github.com/JazminZatarain/MUSEH2O)
([software record](https://doi.org/10.5281/zenodo.10073326)).
See the upstream [lake program](https://github.com/JazminZatarain/MUSEH2O/blob/main/lake_problem/main_dps_lakeprobem.py)
and [reservoir program](https://github.com/JazminZatarain/MUSEH2O/blob/main/susquehanna/main_susquehanna.py).
The Fortran models here implement this study's policy representations, input
sets and objective calculations. The original policy library retains its
[MIT license](../LICENSE). The [upstream GPL v2 text](LICENSE-MUSEH2O) is
included for MUSEH2O material. Third-party dependencies retain their own licenses.

The bundled reservoir.npz contains the 12 fixed arrays and five daily series
used in this study. To rebuild it from a local MUSEH2O checkout, point to the
directory containing susquehanna/. Running without --source verifies the
included arrays and the regenerated Sobol stencil against stored SHA-256 hashes.

~~~sh
python experiments/susquehanna/prepare_data.py --source /path/to/MUSEH2O
~~~
