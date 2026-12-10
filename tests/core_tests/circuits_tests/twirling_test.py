import itertools

import numpy as np
import pytest
from sympleq.core.circuits import Circuit, GATES
from sympleq.core.circuits import twirling

SINGLE_QUDIT = [GATES.H, GATES.S, GATES.H_inv, GATES.S_inv]
TWO_QUDIT = [GATES.CX, GATES.CX_inv]
KINDS = ["pauli", "clifford"]


def _dense(U) -> np.ndarray:
    return np.asarray(U.toarray() if hasattr(U, "toarray") else U, dtype=complex)


def _random_circuit(dimensions: list[int], n_gates: int, rng: np.random.Generator) -> Circuit:
    """Random H, S, CX and their inverses; CX only between qudits of the same dimension."""
    circuit = Circuit.empty(dimensions)
    pairs = [(a, b) for a, b in itertools.permutations(range(len(dimensions)), 2) if dimensions[a] == dimensions[b]]
    for _ in range(n_gates):
        if pairs and rng.random() < 0.4:
            circuit.add_gate(TWO_QUDIT[rng.integers(2)], *pairs[rng.integers(len(pairs))])
        else:
            circuit.add_gate(SINGLE_QUDIT[rng.integers(4)], int(rng.integers(len(dimensions))))
    return circuit


def _instance(circuit: Circuit, kind: str, rng) -> tuple[Circuit, np.ndarray]:
    return getattr(circuit, f"{kind}_twirl_instance")(rng)


def _implements(circuit: Circuit, instance: Circuit, outcome_map: np.ndarray) -> bool:
    """Whether the circuit is M times the instance, up to a phase, where M|y> is proportional to |y'> with
    y'[q] = outcome_map[q, y[q]], so that the instance's outcomes mapped by outcome_map are the circuit's."""
    dims = tuple(int(d) for d in circuit.dimensions)
    M = _dense(circuit.unitary()) @ _dense(instance.unitary()).conj().T
    y = np.array(np.unravel_index(np.arange(M.shape[0]), dims)).T
    mapped = np.ravel_multi_index(tuple(outcome_map[q, y[:, q]] for q in range(len(dims))), dims)
    expected = np.zeros(M.shape)
    expected[mapped, np.arange(M.shape[0])] = 1
    return np.allclose(np.abs(M), expected, atol=1e-9)


def _liouville(U: np.ndarray) -> np.ndarray:
    """The superoperator of rho -> U rho U^dagger on row-major vectorised density matrices."""
    return np.kron(U, U.conj())


class TestTwirlInstances:

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("dimensions", [[2, 2, 2], [3, 3, 3]])
    def test_noiseless_instance_gives_the_circuits_outcomes(self, kind: str, dimensions: list[int]):
        rng = np.random.default_rng(0)
        for _ in range(15):
            circuit = _random_circuit(dimensions, 12, rng)
            assert _implements(circuit, *_instance(circuit, kind, rng))

    def test_pauli_instance_of_mixed_dimensions(self):
        rng = np.random.default_rng(1)
        for _ in range(15):
            circuit = _random_circuit([2, 3, 3], 12, rng)
            instance, outcome_map = circuit.pauli_twirl_instance(rng)
            assert outcome_map.shape == (3, 3)
            assert _implements(circuit, instance, outcome_map)

    @pytest.mark.parametrize("kind", KINDS)
    def test_outcome_map_permutes_the_outcomes_of_each_qudit(self, kind: str):
        rng = np.random.default_rng(2)
        for _ in range(10):
            _, outcome_map = _instance(_random_circuit([3, 3], 8, rng), kind, rng)
            assert all(sorted(row) == [0, 1, 2] for row in outcome_map)

    @pytest.mark.parametrize("kind", KINDS)
    def test_instances_are_random_and_reproducible(self, kind: str):
        circuit = _random_circuit([3, 3, 3], 10, np.random.default_rng(3))

        def signature(seed):
            instance, outcome_map = _instance(circuit, kind, seed)
            return [g.name for g in instance.gates], [tuple(q) for q in instance.qudit_indices], outcome_map.tolist()

        assert signature(5) == signature(5)
        assert len({str(signature(seed)) for seed in range(10)}) == 10

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_circuits_gates_are_kept_in_order(self, kind: str):
        """The circuit's gates are a subsequence of the instance's, on the same qudits; every other gate is a
        single-qudit frame or, in a Clifford instance, a CX of a compiled two-qudit frame."""
        rng = np.random.default_rng(4)
        for _ in range(10):
            circuit = _random_circuit([3, 3, 3], 12, rng)
            instance, _ = _instance(circuit, kind, rng)
            original = list(zip(circuit.gates, map(tuple, circuit.qudit_indices)))
            i = 0
            for gate, qudits in zip(instance.gates, map(tuple, instance.qudit_indices)):
                if i < len(original) and gate is original[i][0] and qudits == original[i][1]:
                    i += 1
                else:
                    assert isinstance(gate, twirling.CliffordGate) or (kind == "clifford" and gate is GATES.CX)
            assert i == len(original)

    def test_pauli_frames_are_weyl_operators_merged_per_qudit(self):
        rng = np.random.default_rng(5)
        circuit = _random_circuit([3, 3, 3], 20, rng)
        instance, _ = circuit.pauli_twirl_instance(rng)
        last_is_frame = {}                                              # whether the last gate on a qudit is a frame
        for gate, qudits in zip(instance.gates, instance.qudit_indices):
            is_frame = isinstance(gate, twirling.CliffordGate)
            if is_frame:
                assert np.array_equal(twirling._symplectic(gate.local_unitary(3), 3, 1), np.eye(2))
                assert not last_is_frame.get(qudits[0], False)
            for q in qudits:
                last_is_frame[q] = is_frame

    def test_pauli_instance_has_the_circuits_symplectic(self):
        rng = np.random.default_rng(6)
        circuit = _random_circuit([3, 3, 3], 12, rng)
        instance, _ = circuit.pauli_twirl_instance(rng)
        assert np.array_equal(instance.composite_gate().symplectic % 3, circuit.composite_gate().symplectic % 3)

    def test_clifford_twirl_needs_one_dimension(self):
        with pytest.raises(NotImplementedError):
            _random_circuit([2, 3, 3], 5, np.random.default_rng(7)).clifford_twirl_instance(0)

    def test_clifford_twirl_of_two_qudit_gates_needs_dimension_2_or_3(self):
        circuit = Circuit.empty([5, 5])
        circuit.add_gate(GATES.CX, 0, 1)
        with pytest.raises(NotImplementedError):
            circuit.clifford_twirl_instance(0)


class TestCliffordTable:

    @pytest.mark.parametrize("d, k, size", [(2, 1, 6), (3, 1, 24), (2, 2, 720), (3, 2, 51840)])
    def test_the_whole_symplectic_group_is_found(self, d: int, k: int, size: int):
        assert len(twirling._table(d, k).keys) == size

    def test_fewest_cx_for_two_qubits(self):
        """Of the 11520 two-qubit Cliffords (up to phases), 576, 5184, 5184 and 576 need 0, 1, 2 and 3 CNOTs
        (Corcoles et al., PRA 87, 030301 (2013)); per symplectic matrix, 16 times fewer."""
        assert np.bincount(list(twirling._table(2, 2).n_cx.values())).tolist() == [36, 324, 324, 36]

    def test_fewest_cx_for_two_qutrits(self):
        table = twirling._table(3, 2)
        counts = np.bincount(list(table.n_cx.values()))
        assert counts[0] == 24 ** 2                                     # the local Cliffords
        swap = twirling._dense(GATES.SWAP.local_unitary(3))
        assert table.n_cx[table._key(twirling._symplectic(swap, 3, 2))] == 3

    @pytest.mark.parametrize("d, k", [(2, 1), (3, 1), (2, 2), (3, 2)])
    def test_words_implement_their_elements(self, d: int, k: int):
        table = twirling._table(d, k)
        rng = np.random.default_rng(8)
        for key in [table.keys[i] for i in rng.choice(len(table.keys), size=min(200, len(table.keys)), replace=False)]:
            assert table.decompose(table.unitary(key)) == (key, (0,) * (2 * k))
            assert sum(gate is not None for gate, _, _ in table.layers(key)) == table.n_cx[key]

    @pytest.mark.parametrize("d, k", [(2, 1), (3, 1), (2, 2)])
    def test_twirl_over_the_frames_is_depolarising(self, d: int, k: int):
        """Averaged over every frame, a unitary error V becomes the depolarising channel of the same fidelity."""
        table, D = twirling._table(d, k), d ** k
        rng = np.random.default_rng(9)
        V, _ = np.linalg.qr(rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D)))
        twirled = np.zeros((D * D, D * D), dtype=complex)
        frames = [twirling._weyl(d, label) @ table.unitary(key)
                  for key in table.keys for label in itertools.product(range(d), repeat=2 * k)]
        for T in frames:
            L = _liouville(T)
            twirled += L.conj().T @ _liouville(V) @ L
        twirled /= len(frames)
        f = (abs(np.trace(V)) ** 2 - 1) / (D * D - 1)
        identity = np.eye(D).reshape(-1)
        assert np.allclose(twirled, f * np.eye(D * D) + (1 - f) * np.outer(identity, identity) / D, atol=1e-10)
