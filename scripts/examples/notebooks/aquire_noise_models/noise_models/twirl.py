"""Pauli twirling (randomised compiling) of a gate noise model.

On every shot, each gate is surrounded by a random Pauli frame: a Weyl operator E = X^a Z^b on each of the gate's
qudits before the gate, and the frame that undoes it after the gate, so the ideal circuit is unchanged. A fresh frame
on every shot makes every shot's outcome distribution the average over frames, in which the noise after the gate is
replaced by its Pauli twirl, a random Weyl error:

    rho -> sum_E p_E E rho E^dagger,   p_E = <Phi_E| (N x id)(|Phi><Phi|) |Phi_E>,

with |Phi> the maximally entangled state of the gate's qudits S and a reference copy, and |Phi_E> = (E x 1)|Phi>.
Twirling keeps the process infidelity, 1 - p_identity. The frames are taken as noiseless, as when they are merged into
the neighbouring single-qudit gates, and the last frame is undone classically on the outcome. Pauli channels, such as
the depolarising and dephasing models, are unchanged; coherent rotations become random Weyl errors of the same type
(X^a for the over-rotation, Z^b for the phase error). Noise on the outcome probabilities (the uniform model) is passed
on unchanged.
"""
import itertools

import numpy as np
from sympleq.core.circuits.utils import embed_unitary

from .simulator import GateNoiseSimulator, NoiseModel


def weyl(d, a, b):
    """X^a Z^b on one qudit, with X|k> = |k+1> and Z|k> = omega^k |k>."""
    X = np.roll(np.eye(d), 1, axis=0)
    Z = np.diag(np.exp(2j * np.pi * np.arange(d) / d))
    return np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b)


def pauli_error_probabilities(model, d, kind):
    """{((a_1, b_1), ..., (a_n, b_n)): p} of the model's channel after a gate of this kind, twirled."""
    n = 1 if kind == "local" else 2
    D = d ** n
    phi = np.zeros(D * D, dtype=complex)
    phi[[k * D + k for k in range(D)]] = 1 / np.sqrt(D)
    choi = model.after_gate(GateNoiseSimulator([d] * (2 * n)), np.outer(phi, phi.conj()), list(range(n)), kind)
    probabilities = {}
    for exponents in itertools.product(itertools.product(range(d), repeat=2), repeat=n):
        E = np.eye(1)
        for a, b in exponents:
            E = np.kron(E, weyl(d, a, b))
        phi_E = np.kron(E, np.eye(D)) @ phi
        p = float(np.real(phi_E.conj() @ choi @ phi_E))
        if p > 1e-15:
            probabilities[exponents] = p
    return probabilities


class Twirled(NoiseModel):
    """The model's noise after every gate replaced by its Pauli twirl; its noise on the outcomes kept as it is."""

    def __init__(self, model):
        self.model = model
        self.name = model.name
        self._probabilities = {}                        # (d, kind) -> {exponents: p}
        self._channels = {}                             # (qudits, kind, id(sim)) -> [(p, E on the full space)]

    def after_gate(self, sim, rho, qudits, kind):
        key = (tuple(qudits), kind, id(sim))
        if key not in self._channels:
            d = sim.dims[qudits[0]]
            if (d, kind) not in self._probabilities:
                self._probabilities[(d, kind)] = pauli_error_probabilities(self.model, d, kind)
            terms = []
            for exponents, p in self._probabilities[(d, kind)].items():
                E = np.eye(1)
                for a, b in exponents:
                    E = np.kron(E, weyl(d, a, b))
                terms.append((p, embed_unitary(E, list(qudits), sim.dims)))
            self._channels[key] = [(p, E.toarray() if hasattr(E, "toarray") else np.asarray(E)) for p, E in terms]
        return sum(p * (E @ rho @ E.conj().T) for p, E in self._channels[key])

    def measure(self, sim, pdf, circuit):
        return self.model.measure(sim, pdf, circuit)

    def describe(self):
        return "twirled " + self.model.describe()
