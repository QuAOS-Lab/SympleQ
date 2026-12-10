"""Check that the rescaling with calibration shots, and its error bar, run on data an experiment would have.

AQUIRE is used in its hardware mode, without its own diagnostics: it is given the Hamiltonian only, never the state
psi or the noise, and receives outcomes through input_measurement_data. A separate Device object stands in for the
hardware: it holds psi and the (twirled) noise, and only ever receives circuits, and for the calibration shots the
description (bases, labels) of a product state to prepare. The calibration settings are chosen from AQUIRE's cliques
alone (rescaling.calibration_settings). The rescaled estimate and its error bar are then computed from the AQUIRE object
and the calibration settings and outcomes alone, and compared with the exact value, which only this script, outside
AQUIRE, knows.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the aquire_noise_models folder
import experiment  # noqa: E402  (before numba is imported: sets NUMBA_NUM_THREADS)
import numpy as np  # noqa: E402
import rescaling  # noqa: E402
from sympleq.applications.measurement.aquire import Aquire  # noqa: E402
from noise_models import MODELS, GateNoiseSimulator, Twirled  # noqa: E402
from plaquette import plaquette_hamiltonian, product_state  # noqa: E402


class Device:
    """The hardware: prepares states, applies its own noise, and returns one outcome per circuit."""

    def __init__(self, H, psi, noise, rng):
        self._sim, self._psi, self._rng = GateNoiseSimulator(H.dimensions, [noise]), psi, rng
        self._dims = [int(d) for d in H.dimensions]

    def _sample(self, pdf):
        return np.array(np.unravel_index(self._rng.choice(len(pdf), p=pdf), self._dims))

    def measure(self, circuit):
        """Prepare psi, run the circuit, read every qudit."""
        return self._sample(self._sim(circuit, self._psi))

    def calibrate(self, circuit, bases, labels):
        """Prepare the product state (bases, labels), run the circuit, read every qudit."""
        return self._sample(self._sim(circuit, rescaling.calibration_state(bases, labels, self._dims)))


H = plaquette_hamiltonian(3, 0.01)
experiment.seed_all(11)
device = Device(H, product_state(3), Twirled(MODELS["phase_error"](strength=1.0, d=3)), np.random.default_rng(12))

aquire = Aquire(H=H, commutation_mode="general", calculate_true_values=False)
assert aquire.config.psi is None and not aquire.config.enable_diagnostics
for shots in (100, 900, 9000):
    circuits = aquire.allocate_measurements(shots=shots)
    aquire.input_measurement_data([device.measure(c) for c in circuits])

settings = rescaling.calibration_settings(aquire, np.random.default_rng(13))
outcomes = [device.calibrate(aquire.circuit_dictionary[key][1], bases, labels) for key, bases, labels in settings]
lam, lam_variance = rescaling.calibrated_fidelities(aquire, settings, outcomes)
rescaled = rescaling.rescaled_estimate(aquire, lam, rescaling.calibration_variance(aquire, settings, outcomes, lam))
independent = np.sqrt(rescaling.independent_fidelity_variance(aquire, lam, lam_variance))

# outside AQUIRE: the exact value, for comparison only
M = H.to_hilbert_space()
M = M.toarray() if hasattr(M, "toarray") else np.asarray(M)
psi = product_state(3)
exact = float(np.real(psi.conj() @ M @ psi))
estimate, bar = float(np.real(aquire.estimated_mean[-1])), float(np.sqrt(aquire.statistical_variance[-1]))
print(f"AQUIRE got psi: {aquire.config.psi is not None}; shots: {len(aquire.measurement_results)} measurement, "
      f"{len(outcomes)} calibration")
print(f"exact <O>                    {exact:9.3f}")
print(f"AQUIRE estimate (stat. only) {estimate:9.3f} +- {bar:.3f}   ({100 * (estimate - exact) / abs(exact):+.2f}%)")
print(f"rescaled estimate            {rescaled['estimate']:9.3f} +- {rescaled['error_bar']:.3f}   "
      f"({100 * (rescaled['estimate'] - exact) / abs(exact):+.2f}%, "
      f"{(rescaled['estimate'] - exact) / rescaled['error_bar']:+.2f} error bars; statistical "
      f"{rescaled['statistical_error']:.3f}, fidelities {rescaled['fidelity_error']:.3f}, or {independent:.3f} "
      f"taken as independent)")
