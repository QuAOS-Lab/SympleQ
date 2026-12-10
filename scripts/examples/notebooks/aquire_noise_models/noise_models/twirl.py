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

from .simulator import GateNoiseModel, choi_state


def weyl(d, a, b):
    """X^a Z^b on one qudit, with X|k> = |k+1> and Z|k> = omega^k |k>."""
    X = np.roll(np.eye(d), 1, axis=0)
    Z = np.diag(np.exp(2j * np.pi * np.arange(d) / d))
    return np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b)


def weyl_string(d, exponents):
    """X^a_1 Z^b_1 (x) X^a_2 Z^b_2 (x) ... for exponents ((a_1, b_1), (a_2, b_2), ...)."""
    E = np.eye(1)
    for a, b in exponents:
        E = np.kron(E, weyl(d, a, b))
    return E


def pauli_error_probabilities(model, d, kind):
    """{((a_1, b_1), ..., (a_n, b_n)): p} of the model's channel after a gate of this kind, twirled."""
    phi, choi = choi_state(model, d, kind)
    n = 1 if kind == "local" else 2
    probabilities = {}
    for exponents in itertools.product(itertools.product(range(d), repeat=2), repeat=n):
        phi_E = np.kron(weyl_string(d, exponents), np.eye(d ** n)) @ phi
        p = float(np.real(phi_E.conj() @ choi @ phi_E))
        if p > 1e-15:
            probabilities[exponents] = p
    return probabilities


class Twirled(GateNoiseModel):
    """The model's noise after every gate replaced by its Pauli twirl; its noise on the outcomes kept as it is."""

    def __init__(self, model):
        self.model = model
        self.name = model.name
        self._probabilities = {}                        # (d, kind) -> {exponents: p}
        self._channels = {}                             # (qudits, kind, dims) -> [(p, E on the full space)]

    def after_gate(self, sim, rho, qudits, kind):
        key = (tuple(qudits), kind, tuple(sim.dims))
        if key not in self._channels:
            d = sim.dims[qudits[0]]
            if (d, kind) not in self._probabilities:
                self._probabilities[(d, kind)] = pauli_error_probabilities(self.model, d, kind)
            self._channels[key] = [(p, sim.embed(weyl_string(d, exponents), qudits))
                                   for exponents, p in self._probabilities[(d, kind)].items()]
        return sum(p * (E @ rho @ E.conj().T) for p, E in self._channels[key])

    def measure(self, sim, pdf, circuit):
        return self.model.measure(sim, pdf, circuit)

    def describe(self):
        return "twirled " + self.model.describe()


class RandomCompilation(GateNoiseModel):
    """One random compilation: a fixed random Pauli frame at every gate of a circuit, instead of a fresh frame on every
    shot. The frame after the gate, F, is a uniformly random Weyl operator on the gate's qudits, and the noise N after
    the gate acts as F^dagger N(F rho F^dagger) F; averaged over F this is the Pauli twirl of Twirled. The frames are
    drawn in gate order from a generator seeded with seed; call reset() before each circuit, so that every run of the
    compilation, on any input state, has the same frames."""

    def __init__(self, model, seed):
        self.model, self.seed, self.name = model, seed, model.name
        self.reset()

    def reset(self):
        self._rng = np.random.default_rng(self.seed)

    def after_gate(self, sim, rho, qudits, kind):
        d = sim.dims[qudits[0]]
        F = sim.embed(weyl_string(d, [tuple(self._rng.integers(d, size=2)) for _ in qudits]), qudits)
        return F.conj().T @ self.model.after_gate(sim, F @ rho @ F.conj().T, qudits, kind) @ F

    def measure(self, sim, pdf, circuit):
        return self.model.measure(sim, pdf, circuit)

    def describe(self):
        return "one random compilation of " + self.model.describe()
