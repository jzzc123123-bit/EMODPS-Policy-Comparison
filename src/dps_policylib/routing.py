"""Depth-three sparse policy trees, in breadth-first order."""
import numpy as np


def hard_schedule(case, nfe):
    """Return (hard_routing, temperature) at an evaluation boundary.

    The caller owns reevaluation of any existing policies at a phase change.
    """
    stages = {"lake": (170_000, 330_000, 400_000),
              "reservoir": (250_000, 500_000, 600_000)}
    if case not in stages or not isinstance(nfe, (int, np.integer)) or nfe < 0:
        raise ValueError("Expected lake or reservoir and a non-negative integer NFE")
    first, second, switch = stages[case]
    return nfe >= switch, 0.08 if nfe < first else (0.04 if nfe < second else 0.015)


def repair_gates(genes, inputs, rng):
    """Return encoded selectors, repairing repeated ancestors for d >= 3.

    Pass the seven normalized selector genes, optionally batched, and a
    NumPy Generator or RandomState. Evaluation itself never repairs genes.
    """
    x = np.asarray(genes, dtype=float)
    if x.ndim not in (1, 2) or x.shape[-1] != 7 or not np.isfinite(x).all():
        raise ValueError("Expected seven finite selector genes per tree")
    if not isinstance(inputs, (int, np.integer)) or inputs < 2:
        raise ValueError("Selectors require at least two inputs")
    idx = (np.clip(x, 0, 0.999999) * inputs).astype(int).reshape(-1, 7)
    if inputs >= 3:
        for node in range(1, 7):
            parent = (node - 1) // 2
            ancestors = [0] if parent == 0 else [parent, 0]
            conflict = np.any(idx[:, node, None] == idx[:, ancestors], axis=1)
            rows = np.flatnonzero(conflict)
            if rows.size:
                scores = rng.random((len(rows), inputs))
                for a in ancestors:
                    scores[np.arange(len(rows)), idx[rows, a]] = -1
                idx[rows, node] = scores.argmax(axis=1)
    # Encode each selected input at the midpoint of its bin to avoid
    # rounding across a bin boundary when the simulator decodes it.
    return ((idx + 0.5) / inputs).reshape(x.shape)


def tree(x, params, hard, tau):
    """Compute leaf weights and path-dependent affine actions."""
    d = x.shape[1]
    columns = (np.zeros(7, dtype=int) if d == 1 else
               (np.clip(params["selectors"], 0, 0.999999) * d).astype(int))
    offsets = x[:, columns] - params["thresholds"]
    # At the threshold a hard split goes left. A soft split divides the
    # weight equally and tau controls how quickly it shifts to either side.
    if hard:
        right = (offsets > 0).astype(float)
    else:
        with np.errstate(over="ignore"):
            right = 1 / (1 + np.exp(-np.clip(offsets / tau, -40, 40)))

    weights = np.ones((len(x), 8))
    split = np.zeros(8, dtype=int)
    leaves = np.arange(8)
    intercept = params["intercepts"]
    response = np.broadcast_to(intercept, (len(x), *intercept.shape)).copy()
    # The three bits of a leaf index give its path from the root. Multiply
    # branch probabilities along that path and use the first min(3, d)
    # split variables, in path order, in the leaf's affine response.
    for depth in range(3):
        bit = (leaves >> (2 - depth)) & 1
        p = right[:, split]
        weights *= np.where(bit, p, 1 - p)
        if depth < d:
            signal = x[:, columns[split]] - 0.5
            response += signal[:, :, None] * params["slopes"][:, :, depth]
        split = 2 * split + 1 + bit
    # Match the reservoir simulator's cutoff while retaining the full
    # probabilities for activation diagnostics.
    effective = np.where(weights > 1e-15, weights, 0) if intercept.shape[1] > 1 else weights
    return np.einsum("nl,nlo->no", effective, response), weights
