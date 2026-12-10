"""Random instances of Pauli- and Clifford-twirled circuits (randomised compiling), for running a twirl shot by shot.

In an instance, every gate G of the circuit is surrounded by a random frame: an operator T on the gate's qudits before
it and the correction G T^dagger G^dagger after it, so that without noise the instance implements the same unitary as
the circuit. Averaged over the frames, a noise channel after G is replaced by its twirl: by a Pauli channel for random
Pauli operators T = X^a Z^b on each qudit (pauli_twirl_instance), and by a depolarising channel for random Cliffords T,
uniform over the Clifford group of the gate's qudits (clifford_twirl_instance).

The frames are added to the instance as gates; the circuit's own gates are kept as they are.

* Frames next to each other are multiplied together: the frames on one qudit into one single-qudit gate, those on the
  same two qudits into one two-qudit Clifford.
* A two-qudit Clifford frame is compiled into CX gates and single-qudit Cliffords, with the fewest CX gates.
* A single-qudit frame after the last gate on a qudit that only permutes the computational basis states (up to
  phases), such as a Pauli frame, is not applied but undone classically on the outcome.

Each instance comes with outcome_map, an integer array of shape (n_qudits, max dimension): the instance's outcome x
corresponds to the circuit's outcome x' with x'[q] = outcome_map[q, x[q]] on every qudit q.

Clifford frames of two qudits are drawn from the symplectic group of two qudits, which is enumerated once per dimension
(51840 elements for qutrits), so they are available for dimensions 2 and 3 only.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache
from typing import TYPE_CHECKING, Sequence

import numpy as np

from sympleq.core.circuits.gates import GATES, Gate

if TYPE_CHECKING:
    from sympleq.core.circuits.circuits import Circuit


def _dense(U) -> np.ndarray:
    return np.asarray(U.toarray() if hasattr(U, "toarray") else U, dtype=complex)


def _read_only(A: np.ndarray) -> np.ndarray:
    A.setflags(write=False)
    return A


@lru_cache(maxsize=None)
def _unitary(gate: Gate, d: int) -> np.ndarray:
    """The gate's unitary on qudits of dimension d, as a dense array."""
    return _read_only(_dense(gate.local_unitary(d)))


@lru_cache(maxsize=None)
def _weyl(d: int, label: tuple[int, ...]) -> np.ndarray:
    """X^x Z^z on k qudits, for label = (x_1, ..., x_k, z_1, ..., z_k), with X|j> = |j+1> and Z|j> = omega^j |j> on
    each qudit."""
    k = len(label) // 2
    X = np.roll(np.eye(d), 1, axis=0)
    Z = np.diag(np.exp(2j * np.pi * np.arange(d) / d))
    W = np.eye(1, dtype=complex)
    for q in range(k):
        W = np.kron(W, np.linalg.matrix_power(X, label[q] % d) @ np.linalg.matrix_power(Z, label[k + q] % d))
    return _read_only(W)


def _weyl_label(M: np.ndarray, d: int, k: int) -> tuple[int, ...]:
    """The label (x, z) of a matrix proportional to the Pauli operator X^x Z^z on k qudits."""
    x = tuple(int(v) for v in np.unravel_index(int(np.argmax(np.abs(M[:, 0]))), (d,) * k))
    D = _weyl(d, x + (0,) * k).conj().T @ M                                    # proportional to Z^z: diagonal
    z = []
    for q in range(k):
        j = d ** (k - 1 - q)                                                    # the basis state with a 1 on qudit q
        z.append(int(np.rint(np.angle(D[j, j] / D[0, 0]) * d / (2 * np.pi))) % d)
    return x + tuple(z)


def _symplectic(U: np.ndarray, d: int, k: int) -> np.ndarray:
    """The symplectic matrix of a Clifford U on k qudits: column i is the label of U W(e_i) U^dagger."""
    U_dagger = U.conj().T
    unit = np.eye(2 * k, dtype=int)
    return np.array([_weyl_label(U @ _weyl(d, tuple(unit[i])) @ U_dagger, d, k) for i in range(2 * k)]).T


def _is_identity(U: np.ndarray) -> bool:
    """Whether U is the identity up to a phase."""
    return bool(abs(np.trace(U)) > U.shape[0] - 1e-6)


class _CliffordTable:
    """The symplectic group of k = 1 or 2 qudits of dimension d. Each element has a word of generators that implements
    it with the fewest CX gates: H and S on either qudit, and CX(0, 1). The elements with n CX gates are found from
    those with n - 1 by one CX and then breadth first by H and S, so the words are short."""

    def __init__(self, d: int, k: int):
        self.d, self.k = d, k
        identity = np.eye(d)
        self.generators: list[tuple[Gate, tuple[int, ...], np.ndarray]] = []      # (gate, local qudits, unitary)
        for q in range(k):
            for gate in (GATES.H, GATES.S):
                U = _unitary(gate, d)
                self.generators.append((gate, (q,), U if k == 1 else
                                        (np.kron(U, identity) if q == 0 else np.kron(identity, U))))
        if k == 2:
            self.generators.append((GATES.CX, (0, 1), _unitary(GATES.CX, d)))
        symplectics = [_symplectic(U, d, k) for _, _, U in self.generators]
        local = [g for g, (_, qudits, _) in enumerate(self.generators) if len(qudits) == 1]
        entangling = [g for g, (_, qudits, _) in enumerate(self.generators) if len(qudits) == 2]

        start = self._key(np.eye(2 * k, dtype=int))
        self._parent: dict[bytes, tuple[bytes, int] | None] = {start: None}
        self.n_cx: dict[bytes, int] = {start: 0}
        level, n_cx = [start], 0
        while level:
            queue = deque(level)
            while queue:
                key = queue.popleft()
                for g in local:
                    new = self._key(symplectics[g] @ self._matrix(key))
                    if new not in self._parent:
                        self._parent[new], self.n_cx[new] = (key, g), n_cx
                        queue.append(new)
                        level.append(new)
            n_cx += 1
            next_level = []
            for key in level:
                for g in entangling:
                    new = self._key(symplectics[g] @ self._matrix(key))
                    if new not in self._parent:
                        self._parent[new], self.n_cx[new] = (key, g), n_cx
                        next_level.append(new)
            level = next_level
        self.keys = list(self._parent)
        self._words: dict[bytes, list[int]] = {}
        self._layers: dict[bytes, list[tuple[Gate | None, tuple[int, ...], np.ndarray]]] = {}

    def _key(self, S: np.ndarray) -> bytes:
        return (S % self.d).astype(np.int8).tobytes()

    def _matrix(self, key: bytes) -> np.ndarray:
        return np.frombuffer(key, dtype=np.int8).reshape(2 * self.k, 2 * self.k).astype(int)

    def word(self, key: bytes) -> list[int]:
        """The generators of the element, in the order they are applied."""
        if key not in self._words:
            word, parent = [], self._parent[key]
            while parent is not None:
                key_before, g = parent
                word.append(g)
                parent = self._parent[key_before]
            self._words[key] = word[::-1]
        return self._words[key]

    def layers(self, key: bytes) -> list[tuple[Gate | None, tuple[int, ...], np.ndarray]]:
        """The element's word with the single-qudit generators on a qudit between two CX gates multiplied together:
        a list of (GATES.CX, (0, 1), unitary) and (None, (q,), single-qudit unitary), in the order they are applied."""
        if key not in self._layers:
            layers: list[tuple[Gate | None, tuple[int, ...], np.ndarray]] = []
            pending = [np.eye(self.d, dtype=complex) for _ in range(self.k)]

            def flush():
                for q in range(self.k):
                    if not _is_identity(pending[q]):
                        layers.append((None, (q,), _read_only(pending[q])))
                    pending[q] = np.eye(self.d, dtype=complex)

            for g in self.word(key):
                gate, local, U = self.generators[g]
                if len(local) == 2:
                    flush()
                    layers.append((gate, local, U))
                else:
                    pending[local[0]] = _unitary(gate, self.d) @ pending[local[0]]
            flush()
            self._layers[key] = layers
        return self._layers[key]

    def unitary(self, key: bytes) -> np.ndarray:
        """The unitary of the element's word."""
        U = np.eye(self.d ** self.k, dtype=complex)
        for gate, local, V in self.layers(key):
            if gate is None and self.k == 2:
                V = np.kron(V, np.eye(self.d)) if local[0] == 0 else np.kron(np.eye(self.d), V)
            U = V @ U
        return U

    def random(self, rng: np.random.Generator) -> np.ndarray:
        """A Clifford unitary on k qudits, uniformly random over the Clifford group (up to a phase)."""
        key = self.keys[int(rng.integers(len(self.keys)))]
        return _weyl(self.d, tuple(int(v) for v in rng.integers(self.d, size=2 * self.k))) @ self.unitary(key)

    def decompose(self, U: np.ndarray) -> tuple[bytes, tuple[int, ...]]:
        """(key, label) such that U = W(label) U_key up to a phase, where key is U's symplectic matrix and U_key the
        unitary of its word."""
        key = self._key(_symplectic(U, self.d, self.k))
        return key, _weyl_label(U @ self.unitary(key).conj().T, self.d, self.k)


@lru_cache(maxsize=None)
def _table(d: int, k: int) -> _CliffordTable:
    if k > 2 or (k == 2 and d not in (2, 3)):
        raise NotImplementedError(f"Clifford frames of {k} qudits of dimension {d} are not supported.")
    return _CliffordTable(d, k)


class CliffordGate(Gate):
    """A Clifford gate defined by a circuit of built-in gates and applied as one gate: its symplectic matrix and phase
    vector are those of the circuit's composite gate, its unitary that of the circuit."""

    def __init__(self, name: str, circuit: Circuit):
        composite = circuit.composite_gate()
        super().__init__(name, composite.symplectic, composite.phase_vector())
        self._circuit = circuit
        self._dimension = int(circuit.dimensions[0])
        self._unitary = _read_only(_dense(circuit.unitary()))

    def local_unitary(self, dimension: int | None = None) -> np.ndarray:
        if dimension is not None and dimension != self._dimension:
            raise ValueError(f"{self.name} is defined for dimension {self._dimension}, not {dimension}.")
        return self._unitary

    def inverse(self) -> CliffordGate:
        return CliffordGate(self.name + "_inv", self._circuit.inverse())


def _single_qudit_gate(name: str, d: int, gates: Sequence[Gate]) -> CliffordGate:
    from sympleq.core.circuits.circuits import Circuit
    circuit = Circuit.empty([d])
    for gate in gates:
        circuit.add_gate(gate, 0)
    return CliffordGate(name, circuit)


@lru_cache(maxsize=None)
def _pauli_gate(d: int, x: int, z: int) -> CliffordGate:
    """X^x Z^z on one qudit as one gate."""
    return _single_qudit_gate(f"W{d}[{x},{z}]", d, [GATES.Z] * z + [GATES.X] * x)


@lru_cache(maxsize=None)
def _clifford_gate(d: int, key: bytes, label: tuple[int, int]) -> CliffordGate:
    """The single-qudit Clifford W(label) U_key as one gate: the word of the symplectic key, then Z^z, then X^x."""
    table = _table(d, 1)
    x, z = label
    S = ",".join(str(v) for v in table._matrix(key).flatten())
    return _single_qudit_gate(f"C{d}[{S}|{x},{z}]", d,
                              [table.generators[g][0] for g in table.word(key)] + [GATES.Z] * z + [GATES.X] * x)


@lru_cache(maxsize=None)
def _pauli_correction(gate: Gate, d: int, label: tuple[int, ...]) -> tuple[int, ...]:
    """The label of G W(label)^dagger G^dagger."""
    U = _unitary(gate, d)
    return _weyl_label(U @ _weyl(d, label).conj().T @ U.conj().T, d, len(label) // 2)


def _monomial_permutation(U: np.ndarray) -> np.ndarray | None:
    """pi with U|k> proportional to |pi(k)>, if U only permutes the computational basis states (up to phases)."""
    nonzero = np.abs(U) > 1e-9
    if not np.all(nonzero.sum(axis=0) == 1):
        return None
    return np.argmax(nonzero, axis=0)


def _outcome_map(dimensions: np.ndarray) -> np.ndarray:
    d_max = int(np.max(dimensions))
    return np.array([np.arange(d_max) % d for d in dimensions], dtype=int)


def pauli_twirl_instance(circuit: Circuit, rng: np.random.Generator | int | None = None) -> tuple[Circuit, np.ndarray]:
    """A random instance of the Pauli-twirled circuit, and its outcome_map (see the module docstring).

    Every gate gets a random Pauli operator X^a Z^b on each of its qudits before it, and the correction after it. The
    correction and the next gate's frame on a qudit are one single-qudit Pauli gate (none if their product is the
    identity); the frame after the last gate on a qudit is undone classically, as a shift of the outcome."""
    from sympleq.core.circuits.circuits import Circuit
    rng = np.random.default_rng(rng)
    dims = circuit.dimensions
    pending = [(0, 0)] * len(dims)                            # the Pauli frame waiting on each qudit, (x, z)
    gates: list[Gate] = []
    qudit_indices: list[tuple[int, ...]] = []
    for gate, qudits in zip(circuit.gates, circuit.qudit_indices):
        d, k = int(dims[qudits[0]]), len(qudits)
        frame = tuple(int(v) for v in rng.integers(d, size=2 * k))
        for j, q in enumerate(qudits):
            x, z = (pending[q][0] + frame[j]) % d, (pending[q][1] + frame[k + j]) % d
            if x or z:
                gates.append(_pauli_gate(d, x, z))
                qudit_indices.append((q,))
        gates.append(gate)
        qudit_indices.append(tuple(qudits))
        correction = _pauli_correction(gate, d, frame)
        for j, q in enumerate(qudits):
            pending[q] = (correction[j], correction[k + j])
    outcome_map = _outcome_map(dims)
    for q, d in enumerate(dims):
        outcome_map[q, :d] = (np.arange(d) + pending[q][0]) % d
    return Circuit(dims, gates, qudit_indices), outcome_map


class _Frame:
    """A frame (or a product of frames) on qudits, as a unitary in the order of the qudits."""
    __slots__ = ("qudits", "unitary")

    def __init__(self, qudits: tuple[int, ...], unitary: np.ndarray):
        self.qudits, self.unitary = qudits, unitary


class _Fixed:
    """A gate of the instance that frames are not merged into."""
    __slots__ = ("gate", "qudits")

    def __init__(self, gate: Gate, qudits: tuple[int, ...]):
        self.gate, self.qudits = gate, qudits


def _embed(unitary: np.ndarray, qudits: tuple[int, ...], target: tuple[int, ...], d: int) -> np.ndarray:
    """A unitary on qudits (a subset of target, at most two qudits) as a unitary on target."""
    if qudits == target:
        return unitary
    if len(qudits) == 2:                                      # the same two qudits in the other order
        swap = _unitary(GATES.SWAP, d)
        return swap @ unitary @ swap
    identity = np.eye(d)
    return np.kron(unitary, identity) if qudits[0] == target[0] else np.kron(identity, unitary)


def _add_frame(ops: list, frame: _Frame, d: int) -> None:
    """Append a frame, multiplying it into the last operation on its qudits if that is a frame on nested qudits."""
    qudits = set(frame.qudits)
    i = next((i for i in range(len(ops) - 1, -1, -1) if qudits & set(ops[i].qudits)), None)
    if i is None or not isinstance(ops[i], _Frame):
        ops.append(frame)
        return
    previous = ops[i]
    if not (qudits <= set(previous.qudits) or set(previous.qudits) <= qudits):
        ops.append(frame)
        return
    union = previous.qudits if len(previous.qudits) >= len(frame.qudits) else frame.qudits
    merged = _Frame(union, _embed(frame.unitary, frame.qudits, union, d)
                    @ _embed(previous.unitary, previous.qudits, union, d))
    # The operations after ops[i] do not act on the frame's qudits, so the frame can move back to ops[i]; they may act
    # on the other qudit of a larger previous frame, which then stays in place.
    if qudits < set(previous.qudits) and any(set(union) & set(op.qudits) for op in ops[i + 1:]):
        ops[i] = merged
    else:
        del ops[i]
        if not _is_identity(merged.unitary):
            _add_frame(ops, merged, d)


def clifford_twirl_instance(circuit: Circuit,
                            rng: np.random.Generator | int | None = None) -> tuple[Circuit, np.ndarray]:
    """A random instance of the Clifford-twirled circuit, and its outcome_map (see the module docstring).

    Every gate gets a Clifford T before it, uniformly random over the Clifford group of its qudits, and the correction
    G T^dagger G^dagger after it. Neighbouring frames are multiplied together; each two-qudit frame is then compiled
    into CX gates and single-qudit Cliffords with the fewest CX gates, and neighbouring single-qudit pieces are
    multiplied together into one gate. A single-qudit frame after the last gate on a qudit is undone classically if it
    only permutes the computational basis states, and applied as a gate otherwise."""
    from sympleq.core.circuits.circuits import Circuit
    rng = np.random.default_rng(rng)
    dims = circuit.dimensions
    if len(set(int(d) for d in dims)) != 1:
        raise NotImplementedError("Clifford twirling is implemented for qudits of one dimension.")
    d = int(dims[0])

    ops: list = []
    for gate, qudits in zip(circuit.gates, circuit.qudit_indices):
        qudits = tuple(int(q) for q in qudits)
        T = _table(d, len(qudits)).random(rng)
        _add_frame(ops, _Frame(qudits, T), d)
        ops.append(_Fixed(gate, qudits))
        U = _unitary(gate, d)
        _add_frame(ops, _Frame(qudits, U @ T.conj().T @ U.conj().T), d)

    compiled: list = []                                       # two-qudit frames compiled, single-qudit pieces merged
    for op in ops:
        if isinstance(op, _Fixed):
            compiled.append(op)
            continue
        if len(op.qudits) == 1:
            _add_frame(compiled, op, d)
            continue
        table = _table(d, 2)
        key, label = table.decompose(op.unitary)
        for gate, local, U in table.layers(key):
            if gate is not None:
                compiled.append(_Fixed(gate, op.qudits))
            else:
                _add_frame(compiled, _Frame((op.qudits[local[0]],), U), d)
        for j, q in enumerate(op.qudits):
            if label[j] or label[2 + j]:
                _add_frame(compiled, _Frame((q,), _weyl(d, (label[j], label[2 + j]))), d)

    outcome_map = _outcome_map(dims)
    for q in range(len(dims)):
        last = next((i for i in range(len(compiled) - 1, -1, -1) if q in compiled[i].qudits), None)
        if last is not None and isinstance(compiled[last], _Frame):
            permutation = _monomial_permutation(compiled[last].unitary)
            if permutation is not None:                       # outcome k of the instance is outcome pi(k)
                outcome_map[q, :d] = permutation
                del compiled[last]

    table = _table(d, 1)
    gates, qudit_indices = [], []
    for op in compiled:
        if isinstance(op, _Fixed):
            gates.append(op.gate)
        elif _is_identity(op.unitary):
            continue
        else:
            gates.append(_clifford_gate(d, *table.decompose(op.unitary)))
        qudit_indices.append(op.qudits)
    return Circuit(dims, gates, qudit_indices), outcome_map
