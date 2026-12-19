"""Pass Platypus evaluation jobs to the native population simulator."""

import numpy as np


class PopulationEvaluator:
    def __init__(self, simulate):
        self.simulate = simulate

    def evaluate_all(self, jobs, **kwargs):
        jobs = list(jobs)
        if not jobs:
            return jobs
        # The simulator returns one objective row per policy in input order.
        # Keep that order when attaching results to the Platypus jobs.
        solutions = [job.solution for job in jobs]
        objectives = np.asarray(self.simulate([list(item.variables) for item in solutions]))
        if objectives.shape != (len(solutions), solutions[0].problem.nobjs):
            raise ValueError(f"Unexpected population objective shape {objectives.shape}")
        if not np.isfinite(objectives).all():
            raise ValueError("The population simulator returned a nonfinite objective")
        for solution, objective in zip(solutions, objectives):
            solution.objectives[:] = objective.tolist()
            solution.constraint_violation = 0.0
            solution.feasible = True
            solution.evaluated = True
        return jobs
