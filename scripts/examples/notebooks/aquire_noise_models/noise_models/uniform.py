"""Uniform noise: AQUIRE's own error model (Eq. F1 of arXiv:2605.00682).

With probability xi(C) = 1 - (1 - p_local)^n_local (1 - p_entangling)^n_entangling a shot of
circuit C returns a uniformly random outcome. It acts on the outcome probabilities, not after
each gate: pdf -> (1 - xi) pdf + xi / D.
"""
from .simulator import ProbabilityModel


class Uniform(ProbabilityModel):
    name = "uniform"

    def measure(self, sim, pdf, circuit):
        n_local = circuit.n_one_qudit_gates()
        xi = 1 - (1 - self.p["entangling"]) ** (circuit.n_gates() - n_local) * (1 - self.p["local"]) ** n_local
        return (1 - xi) * pdf + xi / sim.D
