"""Common policy encoding, runtime metadata and HV used by the optimizer."""
import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np
import platypus
import pymoo
import scipy
from pymoo.cython.hv import hv as compiled_hv
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from build import CASE_DIR, ROOT, ONEAPI, library_path
from eps_engine import file_sha

SRC = ROOT.parent / "src"
sys.path.insert(0, str(SRC))
from dps_policylib import FAMILIES, Policy

CONTROL = "Gaussian_RBF_r01"
# These codes select the Fortran branches. Both trees use 4, with routing
# set at evaluation time. Both Gaussian variants use 0 after radius conversion.
FAM_IDS = dict(zip(FAMILIES, (0, 1, 2, 3, 4, 4)))
FAM_IDS[CONTROL] = 0
SORT = NonDominatedSorting(method="efficient_non_dominated_sort")


def normalized_front(f, ref):
    """Keep unique nondominated points strictly inside the HV reference box.

    Each case supplies normalized objectives in minimization form. A point
    on a reference face contributes zero volume.
    """
    valid = np.ascontiguousarray(np.unique(f[np.all(f < ref, axis=1)], axis=0))
    if len(valid):
        valid = np.ascontiguousarray(valid[SORT.do(valid, only_non_dominated_front=True)])
    return valid


def raw_hv4(f, ref):
    valid = normalized_front(f, ref)
    return float(compiled_hv(ref, valid)) if len(valid) else 0.0


def native_library(case):
    path = library_path(case)
    if not path.is_file():
        raise FileNotFoundError(f"Run python experiments/build.py --case {case} first")
    if os.name == "nt":
        intel = Path(os.getenv("DPS_RUNTIME_DIR", ONEAPI / "compiler/latest/bin"))
        if intel.is_dir():
            with os.add_dll_directory(str(intel.resolve())):
                return ctypes.CDLL(str(path)), path
    return ctypes.CDLL(str(path)), path


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


class Experiment:
    def __init__(self, dimension, family, seed):
        self.dimension, self.family, self.seed = dimension, family, seed
        preset = getattr(Policy, self.name)
        if family == CONTROL:
            self.policy = preset("Gaussian_RBF", dimension, radius="linear")
        else:
            self.policy = preset(family, dimension)
        self.bounds = self.policy.bounds
        self.tree = "selectors" in self.policy.layout
        prefix = "corr12_" if dimension == 12 else ""
        self.key = f"{prefix}d{dimension:02d}_{family}_s{seed:03d}"
        self.library, self.library_path = native_library(self.name)

    def initial(self, size):
        # The original initial population and subsequent gate variations share this RNG.
        return self.policy.sample_with_rng(size, np.random)

    def native_vector(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.policy.n_parameters or not np.isfinite(x).all():
            raise ValueError(f"Expected a finite population with {self.policy.n_parameters} columns")
        if self.family != CONTROL:
            return x
        # Archive and optimize physical radii. Translate only the simulator's private copy.
        n = self.policy.kernels * self.dimension
        offset = self.policy.outputs + n
        span = slice(offset, offset + n)
        r = x[:, span]
        if not np.all((r >= 0.02) & (r <= 1.0)):
            raise ValueError("Physical radius outside [0.02, 1]")
        native = x.copy(order="C")
        native[:, span] = np.log(r / 0.02) / math.log(3 * math.sqrt(self.dimension) / 0.02)
        return native

    def metadata(self):
        # Resume checks compare the exact source and simulator hashes.
        # Even a comment edit in a tracked source file changes this record.
        files = [ROOT / n for n in ("eps_engine.py", "policy_operators.py", "batch_evaluator.py",
                                     "runtime_helpers.py", "run.py")]
        directory = ROOT / CASE_DIR[self.name]
        files.append(directory / "model.py")
        files += list((SRC / "dps_policylib").glob("*.py"))
        if self.name == "reservoir":
            files.append(directory / "prepare_data.py")
        return {"case": self.name, "family": self.family, "dimension": self.dimension, "seed": self.seed,
                "radius_encoding": self.policy.radius if "radii" in self.policy.layout else None,
                "numpy": np.__version__, "platypus": platypus.__version__,
                "objectives": list(self.objectives), "minimization_signs": list(self.signs),
                "n_parameters": self.policy.n_parameters, "simulator_sha256": file_sha(self.library_path),
                "support_sha256": {file.name: file_sha(file) for file in files},
                "python": platform.python_version(), "platform": sys.platform, "machine": platform.machine(),
                "threads": os.environ.get("OMP_NUM_THREADS"), "pymoo": pymoo.__version__, "scipy": scipy.__version__}
