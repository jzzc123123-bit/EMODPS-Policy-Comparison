"""Parameter layouts and NumPy evaluators for direct policy search."""
from dataclasses import dataclass
import math

import numpy as np

from .routing import repair_gates, tree

FAMILIES = (
    "Gaussian_RBF", "Wendland_C2", "Trend_Wendland_C2", "Cubic_BSpline",
    "Sparse_SGPWA_soft", "Sparse_SGPWA_hard",
)
# The case presets use these kernel counts to keep parameter counts comparable
# across policy families as the number of state inputs grows.
_KERNELS = {1: 4, 2: 6, 5: 8, 6: 8, 12: 10}


def _check_count(name, n, minimum=1):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _cubic_basis(x, m):
    """Clamped uniform cubic B-splines, including the right endpoint."""
    knots = np.r_[np.zeros(3), np.linspace(0, 1, m - 2), np.ones(3)]
    t = x[..., None]
    b = ((knots[:-1] <= t) & (t < knots[1:])).astype(float)
    # The half-open spans above omit x = 1. Assign it to the last span
    # before applying the Cox-de Boor recursion.
    b[..., m - 1] += x == 1
    for order in range(1, 4):
        widths = knots[order:] - knots[:-order]
        alpha = np.divide(t - knots[:-order], widths, out=np.zeros_like(b), where=widths > 0)
        b = alpha[..., :-1] * b[..., :-1] + (1 - alpha[..., 1:]) * b[..., 1:]
    return b


@dataclass(frozen=True)
class Policy:
    """Map normalized states to raw actions using one flat parameter vector.

    A single state has shape (inputs,) and a batch has shape (n, inputs).
    The last axis of the result always has length outputs. Specify clip=True
    to constrain each output to [0, 1] before a case-specific transformation.
    """

    family: str
    inputs: int
    outputs: int = 1
    kernels: int | None = None
    splines: int | None = None
    radius: str = "log"

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown family {self.family!r}. Choose from {FAMILIES}")
        _check_count("inputs", self.inputs)
        _check_count("outputs", self.outputs)
        if self.kernels is None:
            object.__setattr__(self, "kernels", _KERNELS.get(self.inputs, 8))
        if self.splines is None:
            object.__setattr__(self, "splines", 8 if self.inputs == 1 else 6)
        _check_count("kernels", self.kernels)
        _check_count("splines", self.splines, 4)
        if self.radius != "log" and not (self.family == "Gaussian_RBF" and self.radius == "linear"):
            raise ValueError("Only Gaussian_RBF supports radius='linear' as an alternative to 'log'")

    @classmethod
    def lake(cls, family, inputs, *, radius="log"):
        """Single-action lake preset."""
        if inputs not in (1, 5):
            raise ValueError("Lake presets use 1 or 5 inputs")
        return cls(family, inputs, 1, radius=radius)

    @classmethod
    def reservoir(cls, family, inputs, *, radius="log"):
        """Four-action reservoir preset."""
        if inputs not in (2, 6, 12):
            raise ValueError("Reservoir presets use 2, 6 or 12 inputs")
        return cls(family, inputs, 4, radius=radius)

    @property
    def method_id(self):
        """Library identifier. The experiment simulators use runtime_helpers.FAM_IDS."""
        return 6 if self.radius == "linear" else FAMILIES.index(self.family)

    def _blocks(self):
        """Yield field, C-order shape, lower bound and upper bound."""
        # The simulator offsets and exported theta columns follow this order.
        # Within each block the rightmost index varies fastest.
        d, o, k = self.inputs, self.outputs, self.kernels
        if self.family.startswith("Sparse_"):
            # A depth-three tree has seven splits and eight affine leaves.
            # With one input every split already refers to the same variable.
            if d > 1:
                yield "selectors", (7,), 0.0, 0.999999
            yield "thresholds", (7,), 0.02, 0.98
            yield "intercepts", (8, o), 0.0, 1.0
            yield "slopes", (8, o, min(3, d)), -1.0, 1.0
            return
        yield "bias", (o,), 0.0, 1.0
        if self.family == "Cubic_BSpline":
            yield "coefficients", (d, self.splines, o), -1.2, 1.2
            return
        if self.family == "Trend_Wendland_C2":
            yield "trend", (d, o), -1.0, 1.0
        yield "centers", (k, d), 0.0, 1.0
        yield "radii", (k, d), 0.02 if self.radius == "linear" else 0.0, 1.0
        yield "weights", (k, o), -1.0, 1.0

    @property
    def layout(self):
        """Field shapes in parameter order."""
        return {name: shape for name, shape, _, _ in self._blocks()}

    @property
    def n_parameters(self):
        return sum(math.prod(s) for s in self.layout.values())

    @property
    def bounds(self):
        """Two flat arrays for the optimizer, in the same order as layout."""
        pairs = [(np.full(math.prod(s), lo), np.full(math.prod(s), hi))
                 for _, s, lo, hi in self._blocks()]
        return tuple(np.concatenate(parts) for parts in zip(*pairs))

    def _views(self, array):
        fields = {}
        start = 0
        for name, shape in self.layout.items():
            end = start + math.prod(shape)
            fields[name] = array[..., start:end].reshape((*array.shape[:-1], *shape))
            start = end
        return fields

    def unpack(self, theta):
        """Return named blocks. A contiguous float64 vector gives writable views."""
        v = np.asarray(theta, dtype=float)
        if v.shape != (self.n_parameters,) or not np.isfinite(v).all():
            raise ValueError(f"Expected {self.n_parameters} finite parameters in a flat vector")
        return self._views(v)

    def sample(self, n, seed=None):
        """Initialize n candidate vectors using a private NumPy RandomState."""
        return self.sample_with_rng(n, np.random.RandomState(seed))

    def sample_with_rng(self, n, rng):
        """Draw from the optimizer's stream so subsequent variations continue it."""
        _check_count("n", n)
        low, high = self.bounds
        vectors = low + (high - low) * rng.random((n, len(low)))
        params = self._views(vectors)
        # Scale only the initial draws to limit the spread of sums over inputs.
        # Subsequent variation uses the full bounds from _blocks().
        for field in ("trend", "coefficients"):
            if field in params:
                params[field] *= 1 / math.sqrt(self.inputs)
        if "radii" in params and self.radius == "log":
            # Start within a factor of five of the largest physical radius.
            # The search can subsequently reach radii as small as 0.02.
            lower = 1 - math.log(5) / math.log(150 * math.sqrt(self.inputs))
            params["radii"][:] = lower + (1 - lower) * params["radii"]
        if "selectors" in params:
            params["selectors"][:] = repair_gates(params["selectors"], self.inputs, rng)
        return vectors

    def constant(self, value):
        """Encode a constant action in [0, 1], scalar or one entry per output."""
        y = np.asarray(value, dtype=float)
        if y.shape not in ((), (self.outputs,)) or not np.all((y >= 0) & (y <= 1)):
            raise ValueError("Use a scalar or a vector of length outputs with entries in [0, 1]")
        low, high = self.bounds
        vector = (low + high) / 2
        p = self.unpack(vector)
        if "selectors" in p:
            p["selectors"][:] = (np.repeat([0, 1, 2], [1, 2, 4]) % self.inputs + 0.5) / self.inputs
        p["bias" if "bias" in p else "intercepts"][:] = y
        return vector

    def decode_radii(self, theta):
        """Return physical radii in normalized state space, shape (kernels, inputs)."""
        if self.family not in FAMILIES[:3]:
            raise ValueError("Only radial policies have radii")
        return self._radii(self.unpack(theta)["radii"])

    def _radii(self, genes):
        if np.any(genes > 1) or np.any(genes < (0.02 if self.radius == "linear" else 0)):
            raise ValueError("Radius parameters outside the configured bounds")
        if self.radius == "linear":
            return genes.copy()
        return 0.02 * (150 * math.sqrt(self.inputs)) ** genes

    def _evaluate(self, states, theta, tau):
        x = np.asarray(states, dtype=float)
        if x.ndim not in (1, 2) or x.shape[-1] != self.inputs or not x.size:
            raise ValueError(f"Expected a state or non-empty batch with {self.inputs} inputs")
        if not np.all((x >= 0) & (x <= 1)):
            raise ValueError("States must be finite and normalized to [0, 1]")
        if not np.isscalar(tau) or not np.isfinite(tau) or tau <= 0:
            raise ValueError("Temperature must be finite and positive")
        single = x.ndim == 1
        x = np.atleast_2d(x)
        p = self.unpack(theta)
        if "thresholds" in p:
            raw, activation = tree(x, p, self.family == "Sparse_SGPWA_hard", tau)
        elif "coefficients" in p:
            # Each input contributes a separate spline to each action.
            basis = _cubic_basis(x, self.splines)
            activation = basis.reshape(len(x), -1)
            raw = p["bias"] + activation @ p["coefficients"].reshape(-1, self.outputs)
        else:
            # A radius per kernel and input gives an axis-aligned ellipsoid
            # at unit distance. All actions share the same kernel activations.
            delta = (x[:, None, :] - p["centers"]) / self._radii(p["radii"])
            squared = (delta * delta).sum(axis=-1)
            if self.family == "Gaussian_RBF":
                activation = np.exp(-squared)
            else:
                # Wendland C2 vanishes at and beyond unit distance. The bias
                # and optional linear trend still apply outside all kernels.
                r = np.sqrt(squared)
                activation = np.maximum(1 - r, 0) ** 4 * (4 * r + 1)
            raw = p["bias"] + activation @ p["weights"]
            if "trend" in p:
                raw += (x - 0.5) @ p["trend"]
        return (raw[0], activation[0]) if single else (raw, activation)

    def __call__(self, states, theta, *, tau=0.04, clip=False):
        """Evaluate one policy on one or many states."""
        raw, _ = self._evaluate(states, theta, tau)
        return np.clip(raw, 0, 1) if clip else raw

    def activations(self, states, theta, *, tau=0.04):
        """Kernel values, flattened spline bases, or all eight leaf probabilities."""
        return self._evaluate(states, theta, tau)[1]

    def diagnostics(self, states, theta, *, tau=0.04, threshold=0.01):
        """Summarize activation and clipping over the supplied states only."""
        if not 0 < threshold <= 1:
            raise ValueError("Use an activation threshold in (0, 1]")
        raw, activation = self._evaluate(states, theta, tau)
        peaks = np.atleast_2d(activation).max(axis=0)
        return {
            "peak_activation": peaks,
            "inactive_fraction": float(np.mean(peaks < threshold)),
            "mean_active": float(np.mean((activation >= threshold).sum(axis=-1))),
            "clipped_fraction": float(np.mean((raw < 0) | (raw > 1))),
        }
