"""Train Susquehanna operating policies on 1932 flows and test them on the next 66 years."""
import ctypes
from functools import lru_cache
import math

import numpy as np

from .prepare_data import load_assets as read_assets
from runtime_helpers import Experiment, FAM_IDS, digest, normalized_front

load_assets = lru_cache(maxsize=1)(read_assets)
KERNELS = {2: 6, 6: 8, 12: 10}
FIXED_KEYS = ("lsv_co", "lsv_mr", "turb_co", "tailw", "spillw", "turb_mr",
              "prices", "min_flow", "h_ref_rec", "w_atom", "w_balt", "w_ches")
WATER_KEYS = ("inflow_co", "inflow_lat", "inflow_mr", "evap_co", "evap_mr")
HYDRO_CAP = 105.0
DUMMY = np.zeros(1)
HARD = ((250_000, False, 0.04), (500_000, False, 0.015), (600_000, True, 0.015))


def water_slice(group: str, idx) -> list[np.ndarray]:
    bundle, _ = load_assets()
    return [np.ascontiguousarray(bundle[f"{k}_{group}"][idx].ravel(), dtype=np.float64) for k in WATER_KEYS]


def build_corr12_stream(water: list[np.ndarray]) -> np.ndarray:
    """Build inputs 7-12 for each four-hour decision.

    Use the previous day's evaporation at both reservoirs, lateral and
    Muddy Run inflows, and 3- and 14-day means of total Conowingo inflow.
    On the first day, the first available observations initialize the lags.
    """
    q_co, q_lat, q_mr, ev_co, ev_mr = water
    n_days = len(q_co)
    idx_prev = np.maximum(0, np.arange(n_days) - 1)
    q_tot = q_co + q_lat

    c1 = np.clip((ev_co[idx_prev] + 2.0) / 12.0, 0.0, 1.0)
    c2 = np.clip((ev_mr[idx_prev] + 2.0) / 12.0, 0.0, 1.0)
    c3 = np.clip((np.log(np.maximum(100.0, q_lat[idx_prev])) - math.log(100.0)) / (math.log(60000.0) - math.log(100.0)), 0.0, 1.0)
    c4 = np.clip((np.log(np.maximum(10.0, q_mr[idx_prev])) - math.log(10.0)) / (math.log(5000.0) - math.log(10.0)), 0.0, 1.0)

    c5 = np.empty(n_days, dtype=np.float64)
    c6 = np.empty(n_days, dtype=np.float64)
    log_qmin = 7.313220387090301
    log_qspan = 5.115995809754082
    # The upper index is exclusive. Shorten each window near the start
    # of the record and use the actual number of days in the mean.
    csum = np.concatenate([[0.0], np.cumsum(q_tot)])
    for t in range(n_days):
        hi = max(1, t)
        lo3 = max(0, hi - 3)
        lo14 = max(0, hi - 14)
        qm3 = max(1500.0, (csum[hi] - csum[lo3]) / max(1, hi - lo3))
        qm14 = max(1500.0, (csum[hi] - csum[lo14]) / max(1, hi - lo14))
        c5[t] = min(1.0, max(0.0, (math.log(qm3) - log_qmin) / log_qspan))
        c6[t] = min(1.0, max(0.0, (math.log(qm14) - log_qmin) / log_qspan))

    # These six observations stay fixed across the six decisions in a day.
    daily = np.column_stack([c1, c2, c3, c4, c5, c6])
    return np.ascontiguousarray(np.repeat(daily, 6, axis=0), dtype=np.float64)


def eval_batch(lib, d: int, family: str, x: np.ndarray, water: list[np.ndarray], extra: np.ndarray | None,
               use_hard: bool = False, tau: float = 0.04, day0: int = 5, diag_flag: bool = False):
    bundle, _ = load_assets()
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    P, n_var = x_c.shape
    n_years = len(water[0]) // 365
    nk = KERNELS[d]
    has_extra = 1 if (extra is not None and d > 6) else 0
    ex_c = np.ascontiguousarray(extra, dtype=np.float64).ravel() if has_extra else DUMMY
    objs = np.empty((P, 6), dtype=np.float64)
    diag = np.empty((P, 8), dtype=np.float64)
    lib.eval_susquehanna_v2_population(
        P, n_var, FAM_IDS[family], d, nk, 6, 3, int(use_hard), float(tau),
        n_years, day0, 108.5, 505.0,
        *(bundle[k].ravel() for k in FIXED_KEYS),
        *water,
        ex_c, has_extra, DUMMY, 0,
        x_c.ravel(), int(diag_flag), objs.ravel(), diag.ravel(),
    )
    if not np.isfinite(objs).all():
        raise RuntimeError("Nonfinite Susquehanna V2 objectives")
    return (objs, diag) if diag_flag else objs


def to_min_norm(phys: np.ndarray) -> np.ndarray:
    # Revenue is in millions of USD per year. The shortage index is the
    # only objective for which smaller values already indicate better performance.
    f = np.empty_like(phys, dtype=np.float64)
    f[:, 0] = np.clip((HYDRO_CAP - phys[:, 0]) / HYDRO_CAP, 0.0, 2.0)
    f[:, 1] = np.clip(1.0 - phys[:, 1], 0.0, 2.0)
    f[:, 2] = np.clip(1.0 - phys[:, 2], 0.0, 2.0)
    f[:, 3] = np.clip(1.0 - phys[:, 3], 0.0, 2.0)
    f[:, 4] = np.clip(phys[:, 4] / 0.25, 0.0, 2.0)
    f[:, 5] = np.clip(1.0 - phys[:, 5], 0.0, 2.0)
    return f


class Reservoir(Experiment):
    name = "reservoir"
    objectives = ("hydropower_MUSD_per_year", "atomic", "baltimore", "chester",
                  "environmental_shortage", "recreation")
    milestones = (100_000, 250_000, 750_000, 1_000_000)
    unbounded_hv_every = 10_000

    signs = (-1, -1, -1, -1, 1, -1)
    epsilons = (0.5, 0.05, 0.05, 0.05, 0.001, 0.05)
    dead_column = 2

    def __init__(self, dimension, family, seed):
        super().__init__(dimension, family, seed)
        # Only the first 365 days (1932) enter the search.
        self.water = water_slice("hist", slice(0, 365))
        self.extra = build_corr12_stream(self.water) if dimension == 12 else None
        integer, real = ctypes.c_int, ctypes.c_double
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.library.eval_susquehanna_v2_population.argtypes = (
            [integer] * 8 + [real, integer, integer, real, real] + [pointer] * 17
            + [pointer, integer, pointer, integer, pointer, integer, pointer, pointer])
        self.library.eval_susquehanna_v2_population.restype = None
        self.library.eval_qmc_hv_6d.argtypes = [integer, integer, real, pointer, pointer, ctypes.POINTER(real)]
        self.library.eval_qmc_hv_6d.restype = None

    def metadata(self):
        bundle, stencil = load_assets()
        return {**super().metadata(), "hydro_cap_musd": HYDRO_CAP, "objective_mode": "corrected",
                "inputs_sha256": {k: digest(v) for k, v in bundle.items()}, "stencil_sha256": digest(stencil)}

    def train(self, x, hard, tau, diagnostic=False):
        return eval_batch(self.library, self.dimension, self.family, self.native_vector(x),
                          self.water, self.extra, hard, tau, diag_flag=diagnostic)

    def hv(self, objectives):
        _, stencil = load_assets()
        f = to_min_norm(objectives)
        front = normalized_front(f, 1.05)
        if not len(front):
            return 0.0
        # With box_vol = 1, HV is the fraction of the common Sobol points
        # dominated by the front in the six-dimensional reference box.
        val = ctypes.c_double()
        self.library.eval_qmc_hv_6d(len(front), len(stencil), 1.0, front.ravel(), stencil.ravel(), ctypes.byref(val))
        return float(val.value)

    def heldout(self, x, hard, tau):
        # Start the test from the prescribed initial levels, then carry
        # storage forward continuously through the remaining 66 years.
        hist = water_slice("hist", slice(365, 67 * 365))
        extra = build_corr12_stream(hist) if self.dimension == 12 else None
        h = eval_batch(self.library, self.dimension, self.family, self.native_vector(x), hist,
                       extra, hard, tau, day0=6)
        return {"oos_hist66_objs": h}, {"OOS_Hist66_HV": self.hv(h)}
