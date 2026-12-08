import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
from sympleq.applications.measurement.aquire import Aquire
from sympleq.applications.measurement.allocation import update_data
from sympleq.core.circuits import Circuit
from sympleq.core.circuits.gates import GATES
from sympleq.core.paulis import PauliSum

# the AQUIRE noise-model example: scripts/examples/notebooks/aquire_noise_models/
EXAMPLE = Path(__file__).resolve().parents[3] / "scripts" / "examples" / "notebooks" / "aquire_noise_models"
sys.path.insert(0, str(EXAMPLE))

import experiment  # noqa: E402
import rescaling  # noqa: E402
from noise_models import MODELS, GateNoiseSimulator, Twirled, process_infidelity  # noqa: E402
from noise_models.twirl import pauli_error_probabilities  # noqa: E402

PER_GATE_MODELS = ["depolarising", "dephasing", "over_rotation", "phase_error"]
DIMS = [3, 3]
OUTCOMES = np.array(np.unravel_index(np.arange(9), DIMS)).T          # the qudit values of every outcome index


def _circuit() -> Circuit:
    """A two-qutrit Clifford measurement circuit with an entangling gate."""
    circuit = Circuit.empty(dimensions=DIMS)
    circuit.add_gate(GATES.H, 0)
    circuit.add_gate(GATES.CX, 0, 1)
    circuit.add_gate(GATES.S, 1)
    circuit.add_gate(GATES.H, 1)
    return circuit


def _readout(z: tuple[int, int]) -> np.ndarray:
    """The value omega^(z.x) of the diagonal string with exponents z, for every outcome x."""
    return np.exp(2j * np.pi * (OUTCOMES @ np.asarray(z)) / 3)


def _fidelities(noise, z: tuple[int, int]) -> np.ndarray:
    """The factor by which the noisy circuit multiplies the readout of the string C^-1 Z^z C, measured on each of its
    nine eigenstates C^-1|b>."""
    circuit, sim = _circuit(), GateNoiseSimulator(DIMS, [noise])
    eigenstates = circuit.inverse().unitary().toarray()
    w = _readout(z)
    return np.array([(sim(circuit, eigenstates[:, b]) @ w) / w[b] for b in range(9)])


def _superposition_readouts(noise, z: tuple[int, int]) -> tuple[complex, complex]:
    """The noisy and the ideal readout of the string C^-1 Z^z C on a random superposition state."""
    rng = np.random.default_rng(1)
    psi = rng.normal(size=9) + 1j * rng.normal(size=9)
    psi /= np.linalg.norm(psi)
    w = _readout(z)
    return GateNoiseSimulator(DIMS, [noise])(_circuit(), psi) @ w, GateNoiseSimulator(DIMS)(_circuit(), psi) @ w


def _two_qutrit_hamiltonian() -> PauliSum:
    # Z Z and X X^2 commute but not quditwise, so general commutation needs an entangling circuit
    return PauliSum.from_string(['x1z0 x0z0', 'x0z1 x0z1', 'x1z0 x2z0'], dimensions=DIMS, weights=[1, 1, 1],
                                phases=[0, 0, 0]).make_hermitian()


@lru_cache(maxsize=None)
def _aquire_run(diagnostic_mode: str, noisy: bool) -> Aquire:
    """AQUIRE on two qutrits, with outcomes from the example's simulator under twirled depolarising noise."""
    H = _two_qutrit_hamiltonian()
    noise = [Twirled(MODELS["depolarising"](strength=1.0))] if noisy else []
    np.random.seed(4)
    model = Aquire(H=H, psi=np.ones(9) / 3, commutation_mode="general", enable_diagnostics=True,
                   diagnostic_mode=diagnostic_mode, outcome_distribution_function=GateNoiseSimulator(DIMS, noise))
    model.simulate_observable(update_steps=[60, 300])
    return model


class TestTwirledNoise:
    """Pauli twirling of the example's gate noise models (noise_models.Twirled)."""

    @pytest.mark.parametrize("model", ["depolarising", "dephasing"])
    @pytest.mark.parametrize("kind, qudits", [("local", [1]), ("entangling", [2, 0])])
    def test_pauli_channels_are_unchanged(self, model: str, kind: str, qudits: list[int]):
        rng = np.random.default_rng(0)
        A = rng.normal(size=(27, 27)) + 1j * rng.normal(size=(27, 27))
        rho = A @ A.conj().T / np.trace(A @ A.conj().T)
        sim, noise = GateNoiseSimulator([3, 3, 3]), MODELS[model](strength=1.0)
        assert np.allclose(Twirled(noise).after_gate(sim, rho, qudits, kind), noise.after_gate(sim, rho, qudits, kind),
                           atol=1e-12)

    @pytest.mark.parametrize("model", PER_GATE_MODELS)
    @pytest.mark.parametrize("kind", ["local", "entangling"])
    def test_twirling_keeps_process_infidelity(self, model: str, kind: str):
        noise = MODELS[model](strength=1.0)
        assert np.isclose(process_infidelity(Twirled(noise), 3, kind), process_infidelity(noise, 3, kind), atol=1e-12)

    @pytest.mark.parametrize("model, part", [("over_rotation", 0), ("phase_error", 1)])
    @pytest.mark.parametrize("kind", ["local", "entangling"])
    def test_coherent_errors_become_random_errors_of_one_type(self, model: str, part: int, kind: str):
        """The over-rotation becomes random X^a errors, the phase error random Z^b errors."""
        probabilities = pauli_error_probabilities(MODELS[model](strength=1.0), 3, kind)
        assert np.isclose(sum(probabilities.values()), 1)
        assert len(probabilities) > 1
        assert all(exponent[1 - part] == 0 for qudit in probabilities for exponent in qudit)

    def test_outcome_noise_is_passed_on(self):
        uniform = MODELS["uniform"](strength=1.0)
        sim, rho, pdf = GateNoiseSimulator(DIMS), np.eye(9) / 9, np.arange(9) / 36
        assert np.allclose(Twirled(uniform).after_gate(sim, rho, [0, 1], "entangling"), rho)
        assert np.allclose(Twirled(uniform).measure(sim, pdf, _circuit()), uniform.measure(sim, pdf, _circuit()))


class TestPauliFidelities:
    """Under Pauli noise a Clifford circuit multiplies every measured string by a factor that does not depend on the
    state, which is what the rescaling of rescaling.py relies on."""

    @pytest.mark.parametrize("model", PER_GATE_MODELS)
    @pytest.mark.parametrize("z", [(0, 1), (1, 1), (1, 2)])
    def test_twirled_noise_scales_every_state_alike(self, model: str, z: tuple[int, int]):
        noise = Twirled(MODELS[model](strength=1.0))
        lam = _fidelities(noise, z)
        assert abs(lam[0] - 1) > 1e-3                                    # the noise does change the string
        assert np.allclose(lam, lam[0], atol=1e-10)
        noisy, ideal = _superposition_readouts(noise, z)
        assert np.isclose(noisy, lam[0] * ideal, atol=1e-10)

    @pytest.mark.parametrize("model", ["over_rotation", "phase_error"])
    @pytest.mark.parametrize("z", [(0, 1), (1, 1), (1, 2)])
    def test_untwirled_coherent_noise_depends_on_the_state(self, model: str, z: tuple[int, int]):
        """Without twirling, a coherent error interferes between eigenstates, so a superposition is not multiplied by
        the eigenstates' factor."""
        noise = MODELS[model](strength=1.0)
        noisy, ideal = _superposition_readouts(noise, z)
        assert abs(noisy - _fidelities(noise, z)[0] * ideal) > 1e-2

    @pytest.mark.parametrize("z", [(0, 1), (1, 1), (1, 2)])
    def test_mirror_square_root_is_exact_for_depolarising_noise(self, z: tuple[int, int]):
        noise = Twirled(MODELS["depolarising"](strength=1.0))
        circuit, sim, w = _circuit(), GateNoiseSimulator(DIMS, [noise]), _readout(z)
        mirror = circuit.inverse() + circuit
        lam_mirror = np.array([(sim(mirror, np.eye(9)[b]) @ w) / w[b] for b in range(9)])
        assert np.allclose(np.sqrt(lam_mirror), _fidelities(noise, z), atol=1e-10)


class TestRescaling:
    """The rescaled estimate of rescaling.py, from AQUIRE runs on two qutrits."""

    @pytest.mark.parametrize("diagnostic_mode", ["random", "mirror"])
    def test_unit_fidelities_reproduce_aquire(self, diagnostic_mode: str):
        model = _aquire_run(diagnostic_mode, True)
        p = model.H.n_paulis()
        rescaled = rescaling.rescaled_estimate(model, np.ones(p), np.zeros(p))
        assert np.isclose(rescaled["estimate"], np.real(model.estimated_mean[-1]))
        assert np.isclose(rescaled["statistical_error"], np.sqrt(model.statistical_variance[-1]))
        assert rescaled["fidelity_error"] == 0

    def test_mirror_fidelities_use_aquires_outcome_map(self):
        """The mirror fidelities read each string's value from the mirror outcomes with the same map that AQUIRE
        uses for its measurement data (update_data)."""
        model = _aquire_run("mirror", True)
        p = model.H.n_paulis()
        total, n = np.zeros(p, dtype=complex), np.zeros(p)
        for clique, outcome, expected in zip(model.cliques, model.diagnostic_results,
                                             model.diagnostic_expected_outputs):
            read, ideal = np.zeros((p, p, 3)), np.zeros((p, p, 3))
            update_data([clique], [outcome], read, model.circuit_dictionary)
            update_data([clique], [expected], ideal, model.circuit_dictionary)
            for i in clique:
                total[i] += np.exp(2j * np.pi * (np.argmax(read[i, i]) - np.argmax(ideal[i, i])) / 3)
                n[i] += 1
        measured = n > 0
        lam, _ = rescaling.mirror_fidelities(model)
        assert np.allclose(lam[measured] ** 2, total[measured] / n[measured], atol=1e-12)
        assert np.any(np.abs(lam[measured]) < 0.99)                      # the noise is seen

    def test_noiseless_mirror_fidelities_are_one(self):
        lam, variance = rescaling.mirror_fidelities(_aquire_run("mirror", False))
        assert np.allclose(lam, 1)
        assert np.allclose(variance, 0)

    def test_rescaling_needs_mirror_diagnostics(self):
        with pytest.raises(ValueError):
            rescaling.mirror_fidelities(_aquire_run("random", True))


class TestProtocols:
    """Saved runs are told apart by protocol, so runs of different protocols are never mixed or skipped."""

    @pytest.mark.parametrize("run, protocol", [
        ({"protocol": "twirl+mirror", "diagnostic_mode": "mirror"}, "twirl+mirror"),
        ({"diagnostic_mode": "random"}, "baseline"),                    # saved before protocols existed
        ({"diagnostic_mode": "zero"}, "zero-mode diagnostics"),
        ({}, "zero-mode diagnostics"),                                  # saved before diagnostic modes existed
    ])
    def test_saved_runs_are_assigned_their_protocol(self, run: dict, protocol: str):
        assert experiment.protocol_of(run) == protocol

    def test_old_runs_are_normalised(self):
        """Runs saved with both pass/fail and mirror rescaling keep only the mirror one, under "rescaled"."""
        run = experiment.normalise({"protocol": "twirl+mirror", "rescaled_tier0": {"estimate": 1.0},
                                    "rescaled_tier1": {"estimate": 2.0}})
        assert run == {"protocol": "twirl+mirror", "rescaled": {"estimate": 2.0}}
        assert experiment.normalise({"diagnostic_mode": "random"})["protocol"] == "baseline"

    def test_protocols_set_twirling_and_diagnostics(self):
        assert experiment.PROTOCOLS == {"baseline": (False, "random"), "twirl": (True, "random"),
                                        "twirl+mirror": (True, "mirror")}
