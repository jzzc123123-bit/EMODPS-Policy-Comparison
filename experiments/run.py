"""Run one optimization or a complete set of paper experiments."""
import argparse
import json
import os
from pathlib import Path
import sys

from build import ROOT

# Reuse the same ten search seeds across input sets and methods in each case.
DIMENSIONS = {"lake": (1, 5), "reservoir": (2, 6, 12)}
SEEDS = {"lake": tuple(range(10, 101, 10)), "reservoir": tuple(range(110, 201, 10))}
BUDGETS = {"lake": 1_000_000, "reservoir": 2_000_000}
SMOKE_NFE = 500


def plan(args, families, control):
    """Yield one job per case, input count, policy family and search seed.

    The radius control uses the same seeds as the main Gaussian searches.
    Smoke tests default to the first seed for each configuration.
    """
    methods = {"main": families, "radius": (control,), "all": families + (control,)}
    for name in ([args.case] if args.case else DIMENSIONS):
        for dimension in ([args.inputs] if args.inputs is not None else DIMENSIONS[name]):
            for family in (methods[args.suite] if args.suite else [args.family]):
                seeds = SEEDS[name]
                if args.seed is not None:
                    seeds = (args.seed,)
                elif args.smoke:
                    seeds = seeds[:1]
                for seed in seeds:
                    yield name, dimension, family, seed, SMOKE_NFE if args.smoke else BUDGETS[name]


def resume_path(output, case, budget, profile):
    """Skip a verified completed task, or return the newest complete local checkpoint."""
    from eps_engine import file_sha
    log = output / "runs" / f"{case.key}.json"
    if log.exists():
        result = json.loads(log.read_text(encoding="utf-8"))
        if result["status"] == "complete":
            archive = output / "archives" / f"{case.key}_final.npz"
            if (result["main_budget"] != budget or result["profile"] != profile
                    or any(result.get(k) != v for k, v in case.metadata().items())
                    or file_sha(archive) != result["archive_sha256"]
                    or any(file_sha(output / p) != h for p, h in result["csv_sha256"].items())):
                raise ValueError(f"Completed run differs from current settings or archive: {case.key}")
            return True, None
    directory = output / "checkpoints" / case.key
    candidates = [p for p in directory.glob("nfe_*.pkl") if p.with_suffix(".sha256").is_file()]
    latest = max(candidates, key=lambda p: int(p.stem[4:]), default=None)
    return False, latest


def execute(job, args):
    from eps_engine import run
    name, dimension, family, seed, budget = job
    if name == "lake":
        from lake_problem.model import Lake, HARD
        case = Lake(dimension, family, seed)
    else:
        from susquehanna.model import Reservoir, HARD
        case = Reservoir(dimension, family, seed)
    phases = HARD
    if family != "Sparse_SGPWA_hard":
        phases = ()
    elif args.smoke:
        # Exercise all three gate transitions within the short test budget.
        phases = tuple((t, hard, tau) for t, (_, hard, tau) in zip((100, 200, 300), phases))

    profile = "smoke" if args.smoke else "paper"
    output = args.output.resolve() / profile / name
    checkpoint = None
    if args.resume:
        done, checkpoint = resume_path(output, case, budget, profile)
        if done:
            print(f"Verified completed run {case.key}", flush=True)
            return True
    settings = argparse.Namespace(profile=profile, output=output, target_nfe=budget, resume=checkpoint)
    result = run(case, settings, phases)
    return result["status"] == "complete"


def main(fixed_case=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if fixed_case is None:
        parser.add_argument("--case", choices=DIMENSIONS)
    else:
        parser.set_defaults(case=fixed_case)
    parser.add_argument("--inputs", type=int, help="Lake: 1, 5. Reservoir: 2, 6, 12.")
    parser.add_argument("--family", help="Gaussian_RBF, Wendland_C2, Trend_Wendland_C2, Cubic_BSpline, "
                        "Sparse_SGPWA_soft, Sparse_SGPWA_hard or Gaussian_RBF_r01")
    parser.add_argument("--seed", type=int, help="One search seed. Omit for the full suite.")
    parser.add_argument("--suite", choices=("main", "radius", "all"),
                        help="Run the six methods, the radius control, or both.")
    parser.add_argument("--list", action="store_true", help="Show tasks without running them.")
    parser.add_argument("--smoke", action="store_true",
                        help="500 evaluations with early hard transitions and one seed per configuration.")
    parser.add_argument("--threads", type=int, default=2, help="OpenMP threads per simulation")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="Root for paper/ and smoke/")
    parser.add_argument("--resume", action="store_true",
                        help="Continue trusted local checkpoints and verify completed tasks.")
    if fixed_case and len(sys.argv) == 1:
        print("No arguments supplied. Running the 500-evaluation smoke test.")
        args = parser.parse_args(["--smoke"])
    else:
        args = parser.parse_args()
    if fixed_case and args.smoke and not args.suite:
        if args.inputs is None:
            args.inputs = DIMENSIONS[fixed_case][0]
        if args.seed is None:
            args.seed = SEEDS[fixed_case][0]
        if args.family is None:
            args.family = "Gaussian_RBF"
    if args.threads < 1:
        parser.error("--threads must be positive")
    # Configure threads before importing NumPy or loading the simulators.
    # OpenMP parallelizes the simulation. Keep each BLAS call single-threaded.
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    from runtime_helpers import CONTROL, FAMILIES
    if args.suite:
        if args.family:
            parser.error("Select either --suite or one --family")
        if (args.inputs is not None or args.seed is not None) and not args.case:
            parser.error("Specify --case when filtering a suite by inputs or seed")
    elif not (args.case and args.inputs is not None and args.family and args.seed is not None):
        parser.error("Use --suite or give --case, --inputs, --family and --seed")
    if args.inputs is not None and args.inputs not in DIMENSIONS[args.case]:
        parser.error(f"Invalid input count for {args.case}")
    if args.family and args.family not in FAMILIES + (CONTROL,):
        parser.error(f"Choose from {', '.join(FAMILIES + (CONTROL,))}")
    if args.seed is not None and args.seed not in SEEDS[args.case]:
        parser.error(f"Paper seeds for {args.case}: {SEEDS[args.case]}")
    jobs = list(plan(args, FAMILIES, CONTROL))
    if args.list:
        print("case\tinputs\tfamily\tseed\ttarget_nfe")
        for job in jobs:
            print(*job, sep="\t")
        return 0
    for index, job in enumerate(jobs, 1):
        print(f"[{index}/{len(jobs)}]", *job, flush=True)
        if not execute(job, args):
            print("Paused at a generation boundary. Rerun with --resume.", flush=True)
            return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
