"""Evolve discrete tree selectors alongside continuous thresholds and leaf coefficients."""

import numpy as np
from platypus import GAOperator, PM, SBX, UM, Generator, Solution, Variator
from platypus.types import Type


def gates(x, dimension):
    return np.floor(np.clip(x, 0.0, 0.999999) * dimension).astype(int)


def repair_gates(indices, dimension):
    # Three distinct inputs are needed to avoid repeats on a depth-three
    # path. Sibling nodes can always select the same input.
    if dimension < 3:
        return indices
    for node in range(1, 7):
        parent = (node - 1) // 2
        ancestors = [parent] if parent == 0 else [parent, 0]
        repeated = (indices[:, node, None] == indices[:, ancestors]).any(axis=1)
        if repeated.any():
            scores = np.random.random((int(repeated.sum()), dimension))
            rows = np.arange(len(scores))
            for ancestor in ancestors:
                scores[rows, indices[repeated, ancestor]] = -1.0
            indices[repeated, node] = np.argmax(scores, axis=1)
    return indices


class Gate(Type):
    def __init__(self, dimension):
        self.dimension = dimension

    def rand(self):
        return (int(np.random.randint(self.dimension)) + 0.5) / self.dimension


class InitialPopulation(Generator):
    def __init__(self, vectors):
        self.vectors = vectors.tolist()
        self.index = 0

    def generate(self, problem):
        solution = Solution(problem)
        solution.variables[:] = self.vectors[self.index]
        self.index += 1
        return solution


class GateVariation(Variator):
    def __init__(self, dimension, restart=False):
        super().__init__(1 if restart else 2)
        self.dimension = dimension
        self.continuous = UM(1.0) if restart else GAOperator(SBX(), PM())

    def evolve(self, parents):
        # Restarts mutate one archived parent. Regular generations combine
        # two parents. Platypus handles the continuous parameters in both.
        if self.arity == 1:
            children = [self.continuous.mutate(parents[0])]
        else:
            children = self.continuous.evolve(parents)
        # Exchange input indices as categories. Interpolating two selector
        # values could introduce an unrelated input at the split.
        indices = gates([list(parent.variables[:7]) for parent in parents], self.dimension)
        if self.arity == 2 and np.random.random() < 0.9:
            swap = np.random.random(7) < 0.5
            indices = np.where(swap, indices[::-1], indices)
        for row in indices:
            if np.random.random() < 0.9:
                change = np.random.random(7) < 1 / 7
                row[change] = np.random.randint(self.dimension, size=int(change.sum()))
        encoded = (repair_gates(indices, self.dimension) + 0.5) / self.dimension
        for child, row in zip(children, encoded):
            new_gates = row.tolist()
            if new_gates != list(child.variables[:7]):
                child.variables[:7] = new_gates
                child.evaluated = False
        return children
