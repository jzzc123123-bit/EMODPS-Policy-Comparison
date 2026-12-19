"""Train and test closed-loop policies with ε-NSGAII for both case studies."""

from contextlib import contextmanager
import csv
import io
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import signal
import time

import numpy as np
from platypus import EpsNSGAII, EpsilonBoxArchive, Problem, Real, Solution, nondominated_sort

from batch_evaluator import PopulationEvaluator
from policy_operators import Gate, GateVariation, InitialPopulation


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ParetoFront:
    """Track nondominated policies without the optimizer's ε-box resolution.

    Two policies can tie on the training objectives and respond differently
    after a gate change. Keep both parameter vectors under the same key.
    """

    def __init__(self, signs, nvars):
        self.signs = np.asarray(signs)
        self.nvars = nvars
        self.policies = {}
        self.minimized = np.empty((0, len(signs)))

    def add(self, x, objectives):
        for policy, objective in zip(x, objectives):
            variables, values = tuple(policy), tuple(objective)
            if values in self.policies:
                self.policies[values].setdefault(variables, None)
                continue
            # Compare all objectives as losses. Dictionary keys retain the
            # original units and directions for archive export.
            candidate = objective * self.signs
            better = self.minimized < candidate
            worse = self.minimized > candidate
            if np.any(better.any(axis=1) & ~worse.any(axis=1)):
                continue
            removed = worse.any(axis=1) & ~better.any(axis=1)
            if removed.any():
                for old, drop in zip(tuple(self.policies), removed):
                    if drop:
                        del self.policies[old]
            self.minimized = np.vstack((self.minimized[~removed], candidate))
            self.policies[values] = {variables: None}

    def objectives(self):
        return np.asarray(list(self.policies)).reshape(-1, len(self.signs))

    def arrays(self):
        x, f = [], []
        for objectives, policies in self.policies.items():
            x.extend(policies)
            f.extend([objectives] * len(policies))
        return (np.asarray(x).reshape(-1, self.nvars), np.asarray(f).reshape(-1, len(self.signs)))

    def __len__(self):
        return sum(map(len, self.policies.values()))


@dataclass
class RunState:
    optimizer: object
    frontier: ParetoFront
    rng_python: object = None
    rng_numpy: object = None
    next_record: int = 1000
    restart_count: int = 0
    next_switch: int = 0
    nfe_switch_reeval: int = 0
    tau: float = 0.04
    hard: bool = False
    trace: list = field(default_factory=list)
    switches: list = field(default_factory=list)
    native_evaluations: int = 0
    native_seconds: float = 0.0
    gen0_dead_unit_rate: object = None
    timing_seconds: dict = field(default_factory=dict)


@contextmanager
def timed(state, component):
    start = time.perf_counter()
    try:
        yield
    finally:
        state.timing_seconds[component] = state.timing_seconds.get(component, 0.0) + time.perf_counter() - start


def timing_delta(state, initial, native):
    delta = {name: seconds - initial.get(name, 0.0) for name, seconds in state.timing_seconds.items()}
    delta["native_evaluation"] = state.native_seconds - native
    delta["optimizer_other"] = max(0.0, delta.pop("solver_step", 0.0) - delta["native_evaluation"]
                                    - delta.get("pareto_maintenance", 0.0))
    return delta


class NativeEvaluator(PopulationEvaluator):
    def __init__(self, case, state):
        super().__init__(self.population)
        self.case = case
        self.state = state

    def population(self, decisions):
        x = np.asarray(decisions, dtype=np.float64)
        initial = self.state.optimizer.algorithm.nfe == 0
        start = time.perf_counter()
        f = self.case.train(x, self.state.hard, self.state.tau, diagnostic=initial)
        self.state.native_seconds += time.perf_counter() - start
        self.state.native_evaluations += len(x)
        if initial:
            f, diagnostics = f
            self.state.gen0_dead_unit_rate = float(np.mean(diagnostics[:, self.case.dead_column]))
        if not np.isfinite(f).all():
            raise FloatingPointError("Non-finite training objectives")
        with timed(self.state, "pareto_maintenance"):
            self.state.frontier.add(x, f)
        return f


def new_state(case, switches):
    # Platypus draws from Python's RNG. Initialization and gate variation
    # draw from NumPy's RNG. A checkpoint must preserve both streams.
    random.seed(case.seed)
    np.random.seed(case.seed)
    low, high = case.bounds
    problem = Problem(len(low), len(case.signs))
    problem.types[:] = [Real(a, b) for a, b in zip(low, high)]
    problem.directions[:] = [Problem.MINIMIZE if direction == 1 else Problem.MAXIMIZE for direction in case.signs]
    options = {"generator": InitialPopulation(case.initial(100))}
    if case.tree:
        problem.types[:7] = [Gate(case.dimension) for _ in range(7)]
        options["variator"] = GateVariation(case.dimension)
    # Platypus 1.1.0 checks every 100 iterations. AdaptiveTimeContinuation
    # restarts after 1,000 iterations or when the population differs by
    # over 25% from a target of 4 * archive size within [10, 10000].
    algorithm = EpsNSGAII(problem, case.epsilons, **options)
    if case.tree:
        algorithm.mutator = GateVariation(case.dimension, restart=True)
    return RunState(algorithm, ParetoFront(case.signs, len(low)), tau=0.08 if switches else 0.04)


def arrays(solutions, problem):
    return (np.asarray([list(item.variables) for item in solutions]).reshape(-1, problem.nvars),
            np.asarray([list(item.objectives) for item in solutions]).reshape(-1, problem.nobjs))


def remeasure(state, case, threshold, hard, tau):
    """Rebuild both archives under the new gate settings.

    The same parameters can prescribe different actions after a change in
    temperature or routing. Reevaluate the population and both archives
    together so that all dominance comparisons use the same rule.
    """
    algorithm = state.optimizer.algorithm
    x_population, _ = arrays(algorithm.population, algorithm.problem)
    x_epsilon, _ = arrays(algorithm.archive, algorithm.problem)
    x_frontier, _ = state.frontier.arrays()
    candidates = np.vstack((x_population, x_epsilon, x_frontier))
    # Use one deterministic evaluation for each policy even when it is in all three sets.
    lookup = dict.fromkeys(map(tuple, candidates))
    for index, policy in enumerate(lookup):
        lookup[policy] = index
    x = np.asarray(list(lookup))
    f = case.train(x, hard, tau)
    if not np.isfinite(f).all():
        raise FloatingPointError("Non-finite objectives at a hard transition")
    # These evaluations rescore existing candidates and have a separate
    # counter from the search budget (solver.nfe).
    state.nfe_switch_reeval += len(x)
    state.tau, state.hard = tau, hard
    state.switches.append({"target_nfe": threshold, "actual_nfe": state.optimizer.nfe,
                           "nfe_switch_reeval": len(x), "tau": tau, "hard": hard,
                           "population_before": len(x_population), "epsilon_before": len(x_epsilon),
                           "unbounded_before": len(x_frontier)})
    for solution, policy in zip(algorithm.population, x_population):
        solution.objectives[:] = f[lookup[tuple(policy)]].tolist()
    nondominated_sort(algorithm.population)
    epsilon = EpsilonBoxArchive(case.epsilons)
    for policy, objective in zip(x, f):
        item = Solution(algorithm.problem)
        item.variables[:] = policy.tolist()
        item.objectives[:] = objective.tolist()
        item.feasible, item.evaluated = True, True
        item.constraint_violation = 0.0
        epsilon.add(item)
    # Rebuilding the archive should leave the cumulative update count intact.
    epsilon.improvements = algorithm.archive.improvements
    algorithm.archive = algorithm.result = epsilon
    frontier = ParetoFront(case.signs, algorithm.problem.nvars)
    frontier.add(x, f)
    state.frontier = frontier


def record(state, case, thresholds, unbounded_hv_every):
    solver = state.optimizer
    _, epsilon_f = arrays(solver.archive, solver.problem)
    with timed(state, "epsilon_hv"):
        epsilon_hv = case.hv(epsilon_f)
    unbounded_hv = None
    if any(threshold % unbounded_hv_every == 0 for threshold in thresholds):
        with timed(state, "unbounded_hv"):
            unbounded_hv = case.hv(state.frontier.objectives())
    # Platypus 1.1.0 also counts accepted replacements within an occupied
    # box. The epsilon_progress field alone cannot identify visits to new boxes.
    metrics = {"nfe": solver.nfe, "epsilon_hv": epsilon_hv,
               "epsilon_size": len(solver.archive), "unbounded_size": len(state.frontier),
               "population_size": len(solver.population), "epsilon_progress": solver.archive.improvements,
               "restarts": state.restart_count}
    state.trace.extend({"target_nfe": threshold, **metrics,
                        "unbounded_hv": unbounded_hv if threshold % unbounded_hv_every == 0 else None}
                       for threshold in thresholds)


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_archive(path, state, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    solver = state.optimizer
    epsilon_x, epsilon_f = arrays(solver.archive, solver.problem)
    unbounded_x, unbounded_f = state.frontier.arrays()
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, epsilon_x=epsilon_x, epsilon_f=epsilon_f,
                            unbounded_x=unbounded_x, unbounded_f=unbounded_f, **(extra or {}))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def export_tables(output, case, x, f, extra):
    """Keep the three final epsilon-archive tables aligned by policy ID."""
    folder = output / "csv" / f"B{case.dimension:02d}" / case.family
    test = extra["oos_objs" if case.name == "lake" else "oos_hist66_objs"]
    if test.shape != f.shape or len(x) != len(f):
        raise ValueError("The archive and held-out objective rows must align")
    names = [f"theta_{i}" for i in range(1, x.shape[1] + 1)]
    checksums = {}
    for suffix, columns, rows in (("variables", names, x), ("solution", case.objectives, f),
                                  ("test", case.objectives, test)):
        path = folder / f"{case.seed}_{suffix}.csv"
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["policy_id", *columns])
        for idx, row in enumerate(rows, 1):
            writer.writerow([idx, *row.tolist()])
        atomic_bytes(path, stream.getvalue().encode("utf-8"))
        checksums[path.relative_to(output).as_posix()] = file_sha(path)
    return checksums


def save_checkpoint(directory, state, metadata, pinned):
    solver = state.optimizer
    name = directory / f"nfe_{solver.nfe}.pkl"
    evaluator = solver.evaluator
    # The evaluator holds the native library handle. Reattach it in run()
    # so each process loads its own simulator when it resumes.
    solver.evaluator = solver.algorithm.evaluator = None
    state.rng_python, state.rng_numpy = random.getstate(), np.random.get_state()
    try:
        payload = pickle.dumps({"metadata": metadata, "state": state}, protocol=pickle.HIGHEST_PROTOCOL)
    finally:
        solver.evaluator = solver.algorithm.evaluator = evaluator
    atomic_bytes(name, payload)
    atomic_bytes(name.with_suffix(".sha256"), (hashlib.sha256(payload).hexdigest() + "\n").encode())
    if pinned:
        atomic_bytes(name.with_suffix(".keep"), b"permanent\n")
    rolling = sorted((p for p in directory.glob("nfe_*.pkl") if not p.with_suffix(".keep").exists()),
                     key=lambda path: int(path.stem.split("_")[-1]))
    for old in rolling[:-3]:
        old.unlink()
        old.with_suffix(".sha256").unlink(missing_ok=True)
    return name


def load_checkpoint(path, metadata):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Checkpoint checksum differs")
    checkpoint = pickle.loads(payload)
    if checkpoint["metadata"] != metadata:
        differing = sorted(key for key in checkpoint["metadata"].keys() | metadata.keys()
                           if checkpoint["metadata"].get(key) != metadata.get(key))
        raise ValueError(f"Checkpoint metadata differs: {', '.join(differing)}")
    state = checkpoint["state"]
    random.setstate(state.rng_python)
    np.random.set_state(state.rng_numpy)
    return state


@contextmanager
def interrupt_at_boundary():
    stop = [False]

    def interrupt(signum, frame):
        stop[0] = True

    original = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield stop
    finally:
        for sig, handler in original.items():
            signal.signal(sig, handler)


def run(case, args, thresholds):
    targets = case.milestones
    cadence = case.unbounded_hv_every
    meta = {**case.metadata(), "profile": args.profile, "optimizer": "eps-NSGAII",
            "epsilon": list(case.epsilons), "schedule": thresholds,
            "unbounded_hv_every": cadence}
    archive_dir = args.output / "archives"
    check_dir = args.output / "checkpoints" / case.key
    result_path = args.output / "runs" / f"{case.key}.json"
    if not args.resume and (result_path.exists() or (archive_dir / f"{case.key}_final.npz").exists()
                            or any(check_dir.glob("nfe_*.pkl"))):
        raise FileExistsError(f"Use --resume for existing run {case.key} in {args.output}")
    state = load_checkpoint(args.resume, meta) if args.resume else new_state(case, thresholds)
    solver = state.optimizer
    evaluator = NativeEvaluator(case, state)
    solver.evaluator = solver.algorithm.evaluator = evaluator
    initial_timing = dict(state.timing_seconds)
    initial_native = state.native_seconds
    start = time.perf_counter()
    with interrupt_at_boundary() as stop:
        # Each step finishes a generation. A single step can cross several
        # reporting thresholds, all of which share the same actual NFE.
        while solver.nfe < args.target_nfe and not stop[0]:
            last_nfe, previous_restart = solver.nfe, solver.last_restart
            with timed(state, "solver_step"):
                solver.step()
            if state.native_evaluations != solver.nfe:
                raise RuntimeError("Measured simulator evaluations and Platypus NFE differ")
            state.restart_count += int(previous_restart != solver.last_restart)
            while state.next_switch < len(thresholds) and solver.nfe >= thresholds[state.next_switch][0]:
                with timed(state, "hard_switch"):
                    remeasure(state, case, *thresholds[state.next_switch])
                state.next_switch += 1
            if solver.nfe >= state.next_record:
                record(state, case, range(state.next_record, solver.nfe + 1, 1000), cadence)
                state.next_record = (solver.nfe // 1000 + 1) * 1000
                if solver.nfe // 10_000 > last_nfe // 10_000:
                    print(f"{case.key} {solver.nfe}/{args.target_nfe} NFE", flush=True)
                crossed = [n for n in targets if last_nfe < n <= solver.nfe]
                for target in crossed:
                    with timed(state, "milestone_archive"):
                        atomic_archive(archive_dir / f"{case.key}_nfe_{target}.npz", state)
                with timed(state, "checkpoint"):
                    save_checkpoint(check_dir, state, meta, bool(crossed) or solver.nfe >= args.target_nfe or stop[0])
        completed = solver.nfe >= args.target_nfe
        with timed(state, "checkpoint"):
            checkpoint = save_checkpoint(check_dir, state, meta, True)
        elapsed = time.perf_counter() - start
        eps_x, eps_f = arrays(solver.archive, solver.problem)
        record_out = {**meta, "main_budget": args.target_nfe, "actual_nfe": solver.nfe,
                      "overshoot": max(0, solver.nfe - args.target_nfe), "status": "complete" if completed else "paused",
                      "nfe_switch_reeval": state.nfe_switch_reeval, "switches": state.switches, "hv_trace": state.trace,
                      "native_evaluations": state.native_evaluations, "native_seconds": state.native_seconds,
                      "segment_seconds": elapsed, "hard": state.hard,
                      "segment_timing_seconds": timing_delta(state, initial_timing, initial_native),
                      "tau": state.tau, "restarts": state.restart_count, "epsilon_progress": solver.archive.improvements,
                      "epsilon_size": len(solver.archive), "unbounded_size": len(state.frontier),
                      "gen0_dead_unit_rate": state.gen0_dead_unit_rate, "checkpoint": checkpoint.name}
        if completed:
            # Freeze the final training archive. Preserve every policy and
            # its row order, even if it becomes dominated on the test set.
            heldout_start = time.perf_counter()
            extra, oos = case.heldout(eps_x, state.hard, state.tau)
            heldout_seconds = time.perf_counter() - heldout_start
            final = archive_dir / f"{case.key}_final.npz"
            atomic_archive(final, state, extra)
            record_out["csv_sha256"] = export_tables(args.output, case, eps_x, eps_f, extra)
            record_out.update(oos, archive_sha256=file_sha(final), train_hv=case.hv(eps_f),
                              unbounded_train_hv=case.hv(state.frontier.objectives()),
                              heldout_seconds=heldout_seconds, wall_seconds=time.perf_counter() - start)
        atomic_bytes(result_path,
                     (json.dumps(record_out, indent=2, allow_nan=False) + "\n").encode())
    print(f"{case.key}: {record_out['status']} at {solver.nfe} NFE, {state.nfe_switch_reeval} switch re-evaluations")
    return record_out
