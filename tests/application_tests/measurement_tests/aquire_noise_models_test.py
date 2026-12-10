import itertools
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
from sympleq.applications.measurement.allocation import update_data
from sympleq.applications.measurement.aquire import Aquire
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
TWIRLED_DEPOLARISING = Twirled(MODELS["depolarising"](strength=1.0))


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
def _aquire_run(diagnostic_mode: str, noisy: bool, twirl: str | None = None) -> Aquire:
    """AQUIRE on two qutrits, with outcomes from the example's simulator under twirled depolarising noise; with
    twirl "pauli" or "clifford", every shot runs its own random instance of the circuit."""
    H = _two_qutrit_hamiltonian()
    noise = [TWIRLED_DEPOLARISING] if noisy else []
    np.random.seed(4)
    model = Aquire(H=H, psi=np.ones(9) / 3, commutation_mode="general", enable_diagnostics=True,
                   diagnostic_mode=diagnostic_mode)
    experiment.simulate(model, GateNoiseSimulator(DIMS, noise), [60, 300], twirl=twirl,
                        twirl_rng=np.random.default_rng(6))
    return model


@lru_cache(maxsize=None)
def _calibration_run(noisy: bool) -> tuple:
    """AQUIRE on two qutrits without its own diagnostics, under twirled depolarising noise or none, with one
    calibration shot per measurement shot: (AQUIRE, calibration settings, calibration outcomes)."""
    sim = GateNoiseSimulator(DIMS, [TWIRLED_DEPOLARISING] if noisy else [])
    np.random.seed(4)
    model = Aquire(H=_two_qutrit_hamiltonian(), psi=np.ones(9) / 3, commutation_mode="general")
    experiment.simulate(model, sim, [60, 300])
    rng = np.random.default_rng(5)
    settings = rescaling.calibration_settings(model, rng)
    return model, settings, experiment.calibration_outcomes(model, sim, settings, rng)


def _inverse_gate_circuit() -> Circuit:
    """_circuit() with the inverse gates, which the frames of a twirled instance do not use."""
    circuit = Circuit.empty(dimensions=DIMS)
    circuit.add_gate(GATES.H_inv, 0)
    circuit.add_gate(GATES.CX_inv, 0, 1)
    circuit.add_gate(GATES.S_inv, 1)
    circuit.add_gate(GATES.H_inv, 1)
    return circuit


def _instance_probabilities(instance: Circuit, outcome_map: np.ndarray, psi: np.ndarray, noise) -> np.ndarray:
    """The outcome probabilities of an instance of _inverse_gate_circuit() on psi, with the noise after the circuit's
    own gates only (not after the frames), mapped back to the circuit's outcomes by outcome_map."""
    sim, rho = GateNoiseSimulator(DIMS), np.outer(psi, psi.conj())
    own = {id(GATES.H_inv), id(GATES.S_inv), id(GATES.CX_inv)}
    for gate, qudits in zip(instance.gates, instance.qudit_indices):
        qudits = [int(q) for q in qudits]
        U = sim.embed(gate.local_unitary(3), qudits)
        rho = U @ rho @ U.conj().T
        if id(gate) in own:
            rho = noise.after_gate(sim, rho, qudits, "entangling" if len(qudits) == 2 else "local")
    mapped = np.ravel_multi_index((outcome_map[0, OUTCOMES[:, 0]], outcome_map[1, OUTCOMES[:, 1]]), DIMS)
    pdf = np.zeros(9)
    np.add.at(pdf, mapped, np.real(np.diag(rho)))
    return pdf


def _string_matrix(model: Aquire, i: int) -> np.ndarray:
    """The matrix of string i of AQUIRE's Hamiltonian, without its weight."""
    M = model.H.to_hilbert_space(i)
    return (M.toarray() if hasattr(M, "toarray") else np.asarray(M)) / model.H.weights[i]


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


class TestTwirlShotByShot:
    """The twirl run shot by shot, with a random instance of the circuit per shot (Circuit.pauli_twirl_instance and
    Circuit.clifford_twirl_instance), as in experiment.py's pauli and clifford protocols."""

    @pytest.mark.parametrize("model", ["over_rotation", "phase_error"])
    @pytest.mark.parametrize("kind", ["pauli", "clifford"])
    def test_instances_average_to_the_twirled_noise(self, model: str, kind: str):
        """Averaged over instances, the noise after each gate becomes its Pauli twirl (noise_models.Twirled), or for
        Clifford frames the depolarising noise of the same process infidelity; without twirling it is far from
        either."""
        noise, circuit = MODELS[model](strength=2.0), _inverse_gate_circuit()
        rng = np.random.default_rng(1)
        psi = rng.normal(size=9) + 1j * rng.normal(size=9)
        psi /= np.linalg.norm(psi)
        pdfs = np.array([_instance_probabilities(*getattr(circuit, f"{kind}_twirl_instance")(rng), psi, noise)
                         for _ in range(400)])
        mean, standard_error = pdfs.mean(axis=0), pdfs.std(axis=0) / np.sqrt(len(pdfs))
        twirled = Twirled(noise) if kind == "pauli" else MODELS["depolarising"](strength=2.0)
        expected = GateNoiseSimulator(DIMS, [twirled])(circuit, psi)
        assert np.all(np.abs(mean - expected) < 5 * standard_error + 1e-12)
        assert np.max(np.abs(GateNoiseSimulator(DIMS, [noise])(circuit, psi) - expected)) > 0.05

    def test_pauli_frames_leave_dephasing_unchanged(self):
        """Dephasing is a Pauli channel, so every instance has the outcome probabilities of the circuit."""
        noise, circuit = MODELS["dephasing"](strength=2.0), _inverse_gate_circuit()
        rng = np.random.default_rng(2)
        psi = rng.normal(size=9) + 1j * rng.normal(size=9)
        psi /= np.linalg.norm(psi)
        expected = GateNoiseSimulator(DIMS, [noise])(circuit, psi)
        for _ in range(20):
            assert np.allclose(_instance_probabilities(*circuit.pauli_twirl_instance(rng), psi, noise), expected,
                               atol=1e-12)

    @pytest.mark.parametrize("twirl", ["pauli", "clifford"])
    def test_noiseless_calibration_shot_by_shot_gives_unit_fidelities(self, twirl: str):
        """Every outcome of a noiseless instance, mapped back, reads the calibration state's ideal values."""
        model, settings, _ = _calibration_run(False)
        outcomes = experiment.calibration_outcomes(model, GateNoiseSimulator(DIMS), settings,
                                                   np.random.default_rng(5), twirl=twirl,
                                                   twirl_rng=np.random.default_rng(6))
        lam, variance = rescaling.calibrated_fidelities(model, settings, outcomes)
        assert np.allclose(lam, 1, atol=1e-12)
        assert np.allclose(variance, 0, atol=1e-12)

    @pytest.mark.parametrize("twirl", ["pauli", "clifford"])
    def test_noiseless_mirror_shot_by_shot_gives_unit_fidelities(self, twirl: str):
        lam, variance = rescaling.mirror_fidelities(_aquire_run("mirror", False, twirl))
        assert np.allclose(lam, 1)
        assert np.allclose(variance, 0)

    def test_protocols(self):
        assert {twirl for twirl, _ in experiment.PROTOCOLS.values()} == {None, "exact", "pauli", "clifford"}
        for twirl in ("pauli", "clifford"):
            assert {mode for t, mode in experiment.PROTOCOLS.values() if t == twirl} == {"random", "mirror", None}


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
        rescaled = rescaling.rescaled_estimate(model, np.ones(p), 0.0)
        assert np.isclose(rescaled["estimate"], np.real(model.estimated_mean[-1]))
        assert np.isclose(rescaled["statistical_error"], np.sqrt(model.statistical_variance[-1]))
        assert rescaled["fidelity_error"] == 0

    def test_string_values_use_aquires_outcome_map(self):
        """rescaling reads each string's value from an outcome with the same map that AQUIRE uses for its measurement
        data (update_data)."""
        model, _, _ = _calibration_run(False)
        p = model.H.n_paulis()
        for clique in {str(c): c for c in model.cliques}.values():
            P1, _, k_dict = model.circuit_dictionary[str(clique)]
            read = rescaling._read_strings(k_dict)
            for x in OUTCOMES:
                data = update_data([clique], [x], np.zeros((p, p, 3)), model.circuit_dictionary)
                values = rescaling._string_values(P1, read, x, 3)
                assert sorted(values) == sorted(clique)
                for i, value in values.items():
                    assert np.isclose(value, np.exp(2j * np.pi * np.argmax(data[i, i]) / 3))

    def test_noiseless_mirror_fidelities_are_one(self):
        lam, variance = rescaling.mirror_fidelities(_aquire_run("mirror", False))
        assert np.allclose(lam, 1)
        assert np.allclose(variance, 0)

    def test_rescaling_needs_mirror_diagnostics(self):
        with pytest.raises(ValueError):
            rescaling.mirror_fidelities(_aquire_run("random", True))


class TestCalibration:
    """The calibration of rescaling.py: each measurement circuit run on product eigenstates of its clique's strings."""

    def test_product_bases_cover_every_string(self):
        model, _, _ = _calibration_run(False)
        for key in {str(c) for c in model.cliques}:
            bases = rescaling.product_bases(model, key)
            for i, _, _ in rescaling._read_strings(model.circuit_dictionary[key][2]):
                assert any(rescaling.ideal_value(model.H, i, b, (0, 0)) is not None for b in bases)
        # Z Z and X X^2 commute but not qudit by qudit, so no product state is an eigenstate of both
        assert max(len(rescaling.product_bases(model, str(c))) for c in model.cliques) == 2

    def test_calibration_states_are_eigenstates_with_their_ideal_values(self):
        model, _, _ = _calibration_run(False)
        checked = 0
        for key in {str(c) for c in model.cliques}:
            for bases in rescaling.product_bases(model, key):
                for labels in itertools.product(range(3), repeat=2):
                    phi = rescaling.calibration_state(bases, labels, DIMS)
                    for i, _, _ in rescaling._read_strings(model.circuit_dictionary[key][2]):
                        mu = rescaling.ideal_value(model.H, i, bases, labels)
                        if mu is not None:
                            assert np.isclose(abs(mu), 1)
                            assert np.allclose(_string_matrix(model, i) @ phi, mu * phi, atol=1e-12)
                            checked += 1
        assert checked > 0

    def test_calibration_shots_follow_the_measurement_shots(self):
        """One calibration shot per measurement shot, of the same clique, using each of its bases equally often."""
        model, settings, outcomes = _calibration_run(False)
        assert [key for key, _, _ in settings] == [str(c) for c in model.cliques]
        assert len(outcomes) == len(settings)
        for key in {str(c) for c in model.cliques}:
            counts = Counter(bases for k, bases, _ in settings if k == key)
            assert len(counts) == min(len(rescaling.product_bases(model, key)), sum(counts.values()))
            assert max(counts.values()) - min(counts.values()) <= 1

    def test_noiseless_calibration_gives_unit_fidelities(self):
        model, settings, outcomes = _calibration_run(False)
        lam, variance = rescaling.calibrated_fidelities(model, settings, outcomes)
        assert np.allclose(lam, 1, atol=1e-12)
        assert np.allclose(variance, 0, atol=1e-12)
        assert np.isclose(rescaling.calibration_variance(model, settings, outcomes, lam), 0, atol=1e-12)

    def test_calibration_variance_matches_the_spread_of_repeated_calibrations(self):
        """With the measurement data fixed, the rescaled estimate varies between independent calibrations as much as
        calibration_variance says."""
        model, _, _ = _calibration_run(True)
        sim = GateNoiseSimulator(DIMS, [TWIRLED_DEPOLARISING])
        rng = np.random.default_rng(7)
        estimates, variances = [], []
        for _ in range(300):
            settings = rescaling.calibration_settings(model, rng)
            outcomes = experiment.calibration_outcomes(model, sim, settings, rng)
            lam, _ = rescaling.calibrated_fidelities(model, settings, outcomes)
            variances.append(rescaling.calibration_variance(model, settings, outcomes, lam))
            estimates.append(rescaling.rescaled_estimate(model, lam, variances[-1])["estimate"])
        assert np.mean(variances) > 0
        assert 0.8 < np.var(estimates, ddof=1) / np.mean(variances) < 1.25

    @pytest.mark.parametrize("model_name", PER_GATE_MODELS)
    def test_every_calibration_state_sees_the_factor_of_any_state(self, model_name: str):
        """Under twirled noise, the mean of v_i / <P_i> is the same on every calibration state of a clique as on a
        random state: the factor that the rescaling divides out."""
        model, _, _ = _calibration_run(False)                           # for its cliques and circuits
        sim = GateNoiseSimulator(DIMS, [Twirled(MODELS[model_name](strength=1.0))])
        rng = np.random.default_rng(2)
        psi = rng.normal(size=9) + 1j * rng.normal(size=9)
        psi /= np.linalg.norm(psi)
        factors = []
        for key in {str(c) for c in model.cliques}:
            P1, C, k_dict = model.circuit_dictionary[key]
            read = rescaling._read_strings(k_dict)
            values = [rescaling._string_values(P1, read, x, 3) for x in OUTCOMES]
            pdf = sim(C, psi)
            for i, _, _ in read:
                w = np.array([v[i] for v in values])
                factor = (pdf @ w) / (psi.conj() @ _string_matrix(model, i) @ psi)
                factors.append(factor)
                for bases in rescaling.product_bases(model, key):
                    for labels in itertools.product(range(3), repeat=2):
                        mu = rescaling.ideal_value(model.H, i, bases, labels)
                        if mu is not None:
                            u = (sim(C, rescaling.calibration_state(bases, labels, DIMS)) @ w) / mu
                            assert np.isclose(u, factor, atol=1e-10)
        assert max(abs(np.array(factors) - 1)) > 1e-3                   # the noise does change the strings

    def test_calibrated_estimate_covers_the_exact_value(self):
        model, settings, outcomes = _calibration_run(True)
        lam, _ = rescaling.calibrated_fidelities(model, settings, outcomes)
        variance = rescaling.calibration_variance(model, settings, outcomes, lam)
        rescaled = rescaling.rescaled_estimate(model, lam, variance)
        assert np.min(np.abs(lam)) < 0.99                                # the noise is seen
        assert rescaled["fidelity_error"] > 0
        assert abs(rescaled["estimate"] - np.real(model.true_mean_value)) < 3 * rescaled["error_bar"]
