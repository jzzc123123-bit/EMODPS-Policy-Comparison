"""Closed-loop shallow lake simulation, training and independent testing."""
import ctypes
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from runtime_helpers import Experiment, FAM_IDS, digest, raw_hv4

KERNELS = {1: 4, 5: 8}
# With zero external loading, recycling balances removal at this lower
# positive equilibrium. Reliability counts concentrations strictly below it.
PCRIT = float(brentq(lambda x: x**2.0 / (1.0 + x**2.0) - 0.42 * x, 0.01, 1.5))
HV_REF = np.full(4, 1.05)
DUMMY = np.zeros(1)
HARD = ((170_000, False, 0.04), (330_000, False, 0.015), (400_000, True, 0.015))


def generate_inflows(nsamples: int, myears: int = 100, mean: float = 0.02, stdev: float = 0.001, seed: int = 12345) -> np.ndarray:
    rng = np.random.RandomState(seed)
    # Convert moments of annual inflow to parameters of its logarithm.
    mu = math.log(mean**2 / math.sqrt(stdev**2 + mean**2))
    sigma = math.sqrt(math.log(1.0 + stdev**2 / mean**2))
    return np.ascontiguousarray(rng.lognormal(mu, sigma, size=(nsamples, myears)), dtype=np.float64)


def frozen_inflows(run_id):
    """Match the training array hash of each original run, including host rounding."""
    data = Path(__file__).resolve().parent / "data"
    manifest = json.loads((data / "inflows.json").read_text(encoding="utf-8"))
    # Training draws use 1000 + search seed. The run ID also preserves
    # platform-specific rounding. All runs share the test set (seed 99999).
    name = manifest["training"][run_id]
    with np.load(data / "inflows.npz", allow_pickle=False) as arrays:
        train, test = arrays[name], arrays["test"]
    for key, x, n in ((name, train, 100), ("test", test, 1000)):
        if (x.shape != (n, 100) or x.dtype != np.float64 or not x.flags.c_contiguous
                or digest(x) != manifest["sha256"][key]):
            raise ValueError(f"Lake input mismatch for {key}")
    return train, test


def eval_batch(lib, d, family, x, flows, use_hard, tau, diag_flag=False):
    """Evaluate a population on the same set of annual inflow sequences.

    Rows of x are policies. Rows of flows are scenarios, with years in
    consecutive columns. The native routine aggregates scenarios per policy.
    """
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    P, n_var = x_c.shape
    nsamples, myears = flows.shape
    nk, ms = KERNELS[d], 8 if d == 1 else 6
    objs = np.empty((P, 4), dtype=np.float64)
    diag = np.empty((P, 6), dtype=np.float64)
    lib.eval_lake_v2_population(
        P, n_var, FAM_IDS[family], d, nk, ms, 3, int(use_hard), float(tau), 1.5,
        nsamples, myears, 0.42, 2.0, 0.98, 0.4, PCRIT,
        x_c.ravel(), flows.ravel(), DUMMY, 0,
        DUMMY, 0, int(diag_flag), objs.ravel(), diag.ravel(),
    )
    return (objs, diag) if diag_flag else objs


def to_min_norm(objs: np.ndarray) -> np.ndarray:
    # The inertia score counts 99 transitions over a 100-year denominator.
    # Its largest possible value in these runs is therefore 0.99.
    return np.column_stack([
        np.clip(objs[:, 0] / 2.5, 0.0, 1.05),
        np.clip(1.0 - objs[:, 1] / 2.0, 0.0, 1.05),
        np.clip(1.0 - objs[:, 2] / 0.99, 0.0, 1.05),
        np.clip(1.0 - objs[:, 3] / 1.0, 0.0, 1.05),
    ])


class Lake(Experiment):
    name = "lake"
    objectives = ("max_mean_phosphorus", "utility", "inertia", "reliability")
    milestones = (100_000, 250_000, 500_000)
    unbounded_hv_every = 1_000

    signs = (1, -1, -1, -1)
    epsilons = (0.05, 0.05, 0.05, 0.05)
    dead_column = 5

    def __init__(self, dimension, family, seed):
        super().__init__(dimension, family, seed)
        self.flows, self.test_flows = frozen_inflows(self.key)
        integer, real = ctypes.c_int, ctypes.c_double
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.library.eval_lake_v2_population.argtypes = (
            [integer] * 8 + [real] * 2 + [integer] * 2 + [real] * 5 + [pointer] * 3
            + [integer, pointer, integer, integer, pointer, pointer])
        self.library.eval_lake_v2_population.restype = None

    def metadata(self):
        return {**super().metadata(), "pcrit": PCRIT, "x_scale": 1.5,
                "train_inflows_sha256": digest(self.flows), "test_inflows_sha256": digest(self.test_flows)}

    def train(self, x, hard, tau, diagnostic=False):
        return eval_batch(self.library, self.dimension, self.family, self.native_vector(x), self.flows,
                          hard, tau, diag_flag=diagnostic)

    def hv(self, objectives):
        return raw_hv4(to_min_norm(objectives), HV_REF)

    def heldout(self, x, hard, tau):
        objs, diag = eval_batch(self.library, self.dimension, self.family, self.native_vector(x),
                                self.test_flows, hard, tau, diag_flag=True)
        if not np.isfinite(objs).all():
            raise FloatingPointError("Non-finite lake test objectives")
        return {"oos_objs": objs, "oos_diag": diag}, {"oos_hv": self.hv(objs)}
