"""Local depolarising noise: after every gate, with probability p the gate's qudits S are
replaced by the maximally mixed state, rho -> (1 - p) rho + p Tr_S(rho) (x) 1_S / d_S.
The reference model: p = strength x the paper's fitted rates.
"""
from .simulator import ProbabilityModel


class Depolarising(ProbabilityModel):
    name = "depolarising"

    def after_gate(self, sim, rho, qudits, kind):
        p = self.p[kind]
        return (1 - p) * rho + p * sim.replace(rho, qudits) if p else rho
