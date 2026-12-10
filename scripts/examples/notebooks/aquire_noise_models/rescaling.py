"""Rescaling AQUIRE's estimate by the Pauli fidelity of every measured string.

Under Pauli noise, as after twirling, a Clifford measurement circuit C multiplies the expectation value of every
Pauli string it measures by a factor that does not depend on the state:

    E[P~_i] = lambda_i <P_i>,   lambda_i = sum_E pi_E omega^<E, D_i>,

where E runs over the circuit's errors moved to its end, D_i = C P_i C^dagger is the diagonal string that is read
out, and omega^<E, D_i> is the phase that the error E gives D_i. Dividing every measured expectation value by an
estimate of lambda_i removes the noise:

    O~_r = Re sum_i c_i P~_i / lambda_i,

with P~_i the mean of the values read for string i (as in the AQUIRE paper, O~ = sum_i c_i P~_i). lambda_i
is estimated in one of two ways, pooling the cliques that contain P_i with the weights of AQUIRE's pooled
measurement data:

* Calibration on product eigenstates (calibration_settings, calibrated_fidelities). Each calibration shot runs the
  measurement circuit C of a clique on a product state that is an eigenstate of some of the clique's strings, with
  known values <P_i>. The mean of v_i / <P_i> over these shots, with v_i the value AQUIRE reads for P_i, estimates
  lambda_i directly. The product state takes one layer of single-qudit gates to prepare, and is taken as prepared
  without error.
* Mirror diagnostics (mirror_fidelities). The second half of a mirror circuit C^-1 C measures the eigenstate C^-1|b>
  of P_i, so the mean of v_i(x) / v_i(b) over the shots, with v_i(x) the value AQUIRE reads for P_i from outcome x,
  estimates lambda_i(C^-1) lambda_i(C). Taking lambda_i(C^-1) equal to lambda_i(C) gives
  lambda_i = sqrt(lambda_i,mirror), which is exact for depolarising noise only.

Error bar of O~_r: AQUIRE's statistical variance, from its covariance graph with every string scaled by
1/|lambda_i|, plus the variance from the uncertainty of the lambda_i. With calibration shots the latter is computed
from the shots themselves (calibration_variance), which includes the correlations between strings read in the same
shot; independent_fidelity_variance takes the lambda_i as independent instead. It has no term for the error of the
model behind lambda_i.
"""
from collections import Counter, defaultdict
from functools import lru_cache

import galois
import numpy as np
from sympleq.applications.measurement.aquire_utils import calculate_statistical_variance_estimate
from sympleq.applications.measurement.covariance_graph import graph
from sympleq.core.paulis import PauliSum
from sympleq.utils import complex_phase_value


def string_means(aquire):
    """P~_i of every string, the mean of its readout values in AQUIRE's measurement data (0 for strings never
    measured)."""
    counts = np.array([aquire.data[i, i, :] for i in range(aquire.data.shape[0])], dtype=float)
    d = counts.shape[1]
    total = counts.sum(axis=1)
    return np.where(total > 0, counts @ np.exp(2j * np.pi * np.arange(d) / d) / np.maximum(total, 1), 0)


def mirror_fidelities(aquire):
    """lambda_i = sqrt(mean v_i(x) / v_i(b)) from all mirror diagnostic shots, and the variance of each."""
    if aquire.config.diagnostic_mode != "mirror":
        raise ValueError("Rescaling needs mirror diagnostics.")
    p, d = aquire.H.n_paulis(), aquire.data.shape[2]
    total, n = np.zeros(p, dtype=complex), np.zeros(p)
    for clique, outcome, expected in zip(aquire.cliques, aquire.diagnostic_results, aquire.diagnostic_expected_outputs):
        P1, _, k_dict = aquire.circuit_dictionary[str(clique)]
        strings = _read_strings(k_dict)
        read, ideal = _string_values(P1, strings, outcome, d), _string_values(P1, strings, expected, d)
        for i in read:
            total[i] += read[i] / ideal[i]
            n[i] += 1
    mirror = np.where(n > 0, total / np.maximum(n, 1), 1.0)
    mirror_variance = np.where(n > 0, (1 - np.abs(mirror) ** 2) / np.maximum(n, 1), 0.0)
    lam = np.sqrt(mirror)
    return lam, mirror_variance / (4 * np.maximum(np.abs(mirror), 1e-12))


# ---------------------------------------------------------------------- calibration on product eigenstates
def _line(a, b, d):
    """The line through (a, b) in Z_d^2, for prime d: (0, 1) or (1, m), or None for (0, 0). The Weyl operators X^a Z^b
    of one qudit on a common line are powers of each other and share an eigenbasis."""
    a, b = a % d, b % d
    if a == 0:
        return None if b == 0 else (0, 1)
    return (1, (b * pow(a, -1, d)) % d)


def _string_lines(H, i):
    """The line of every qudit's factor of string i (None where it acts as the identity)."""
    return tuple(_line(int(H.x_exp[i, q]), int(H.z_exp[i, q]), int(H.dimensions[q])) for q in range(H.n_qudits()))


def _read_strings(k_dict):
    """[(string, row of P1 it is read from, s1)] for the strings of a clique, as in AQUIRE's update_data."""
    return [(int(a0), int(j0), int(s1)) for j0, entries in k_dict.items() for a0, a1, s1 in entries if a0 == a1]


def _string_values(P1, read, outcome, d):
    """{string: omega^k}, the value AQUIRE reads for every string of the clique from one outcome: the map of AQUIRE's
    update_data, for the strings in read (_read_strings)."""
    L, dims = int(P1.lcm), [int(x) for x in P1.dimensions]
    values = {}
    for i, j0, s1 in read:
        s0 = sum((int(outcome[q]) * int(P1.z_exp[j0, q]) * L) // dims[q] for q in range(len(dims))) % L
        values[i] = np.exp(2j * np.pi * (int(s0 + (int(P1.phases[j0]) + s1) / 2) % d) / d)
    return values


def product_bases(aquire, key):
    """Product eigenbases, one line per qudit, that together contain an eigenstate of every string of a clique (key:
    as in AQUIRE's circuit_dictionary). Built first-fit: each string joins the first basis it agrees with on every
    qudit it acts on, or starts a new one; a qudit that no string of a basis acts on gets the computational basis.
    Strings that commute qudit by qudit share one basis, so a quditwise clique needs one."""
    H = aquire.H
    if not all(galois.is_prime(int(d)) for d in H.dimensions):
        raise ValueError("Product eigenbases are built for prime qudit dimensions only.")
    bases = []
    for i in sorted({i for i, _, _ in _read_strings(aquire.circuit_dictionary[key][2])}):
        lines = _string_lines(H, i)
        for basis in bases:
            if all(line is None or b is None or b == line for line, b in zip(lines, basis)):
                basis[:] = [b if line is None else line for line, b in zip(lines, basis)]
                break
        else:
            bases.append(list(lines))
    return [tuple((0, 1) if b is None else b for b in basis) for basis in bases]


@lru_cache(maxsize=None)
def _eigenbasis(d, line):
    """The eigenvectors (columns) of the Weyl operators on a line, ordered by the phase of the line's generator's
    eigenvalue; for the computational basis line (0, 1), column k is |k>."""
    values, vectors = np.linalg.eig(PauliSum.xz_mat(d, *line).toarray())
    return vectors[:, np.argsort(np.round(np.angle(values) % (2 * np.pi), 9))]


def calibration_state(bases, labels, dims):
    """The calibration state: on qudit q, eigenvector labels[q] of the line bases[q]. On hardware, one layer of
    single-qudit Clifford gates prepares it from |0...0>."""
    state = np.ones(1)
    for line, k, d in zip(bases, labels, dims):
        state = np.kron(state, _eigenbasis(int(d), line)[:, k])
    return state


def ideal_value(H, i, bases, labels):
    """<P_i> on the calibration state (bases, labels), computed qudit by qudit, without the weight of P_i; None if
    the state is not an eigenstate of P_i."""
    if any(line is not None and line != b for line, b in zip(_string_lines(H, i), bases)):
        return None
    value = complex(complex_phase_value(int(H.phases[i]), int(H.lcm)))
    for q, (line, k) in enumerate(zip(bases, labels)):
        value *= _qudit_value(int(H.dimensions[q]), int(H.x_exp[i, q]), int(H.z_exp[i, q]), line, k)
    return value


@lru_cache(maxsize=None)
def _qudit_value(d, x, z, line, k):
    """<e|X^x Z^z|e> for e, eigenvector k of the line."""
    e = _eigenbasis(d, line)[:, k]
    return complex(e.conj() @ PauliSum.xz_mat(d, x, z).toarray() @ e)


def calibration_settings(aquire, rng):
    """One calibration shot per measurement shot so far, of the same clique: [(clique key, bases, labels)]. Each
    clique cycles through its product_bases from a random start, so each basis is used equally often, and the labels,
    which pick the eigenstate in each basis, are uniformly random."""
    dims = [int(d) for d in aquire.H.dimensions]
    covers, next_basis, settings = {}, {}, []
    for clique in aquire.cliques:
        key = str(clique)
        if key not in covers:
            covers[key] = product_bases(aquire, key)
            next_basis[key] = int(rng.integers(len(covers[key])))
        bases = covers[key][next_basis[key] % len(covers[key])]
        next_basis[key] += 1
        settings.append((key, bases, tuple(int(rng.integers(d)) for d in dims)))
    return settings


def _calibration_readouts(aquire, settings, outcomes):
    """Per calibration shot: (clique key, bases, {string: u_i}), with u_i = v_i / <P_i> for every string of the clique
    of which the calibration state is an eigenstate."""
    H, d = aquire.H, aquire.data.shape[2]
    reads, ideals, readouts = {}, {}, []
    for (key, bases, labels), outcome in zip(settings, outcomes):
        P1, _, k_dict = aquire.circuit_dictionary[key]
        if key not in reads:
            reads[key] = _read_strings(k_dict)
        u = {}
        for i, value in _string_values(P1, reads[key], outcome, d).items():
            if (i, bases, labels) not in ideals:
                ideals[i, bases, labels] = ideal_value(H, i, bases, labels)
            if ideals[i, bases, labels] is not None:
                u[i] = value / ideals[i, bases, labels]
        readouts.append((key, bases, u))
    return readouts


def _clique_weights(aquire, readouts):
    """lambda_ic, the number m_ic of calibration shots of clique c that read string i, and the weight
    N_ic / sum_c' N_ic' of clique c in lambda_i, over the cliques c' with such shots; all keyed by (i, c)."""
    total, count = defaultdict(complex), defaultdict(int)
    for key, _, u in readouts:
        for i, value in u.items():
            total[i, key] += value
            count[i, key] += 1
    shots = Counter(str(c) for c in aquire.cliques)
    norm = defaultdict(int)
    for i, key in count:
        norm[i] += shots[key]
    return ({ik: total[ik] / m for ik, m in count.items()}, dict(count),
            {(i, key): shots[key] / norm[i] for i, key in count})


def calibrated_fidelities(aquire, settings, outcomes):
    """lambda_i, and its variance, from calibration shots: the settings of calibration_settings and the outcome of
    each. For clique c, lambda_ic is the mean of u_i = v_i / <P_i> over the shots of c whose state is an eigenstate
    of P_i, with variance (1 - |lambda_ic|^2) / (number of such shots), since |u_i| = 1. Then
    lambda_i = sum_c (N_ic / N_i) lambda_ic, with N_ic AQUIRE's measurement shots of c, the weights of AQUIRE's pooled
    mean of P_i; a clique without such a calibration shot is left out of the weights. Strings never measured get 1."""
    lam_ic, m_ic, w_ic = _clique_weights(aquire, _calibration_readouts(aquire, settings, outcomes))
    p = aquire.H.n_paulis()
    lam, variance = np.ones(p, dtype=complex), np.zeros(p)
    for i in {i for i, _ in lam_ic}:
        lam[i] = 0
    for (i, key), value in lam_ic.items():
        lam[i] += w_ic[i, key] * value
        variance[i] += w_ic[i, key] ** 2 * (1 - abs(value) ** 2) / m_ic[i, key]
    return lam, variance


def calibration_variance(aquire, settings, outcomes, lam):
    """The variance of O~_r from the calibration shots, with the correlations between the strings that the same
    shots read. To first order O~_r changes by -Re sum_i kappa_i (lambda~_i - lambda_i), kappa_i = c_i P~_i /
    lambda_i^2, a sum of one independent term per calibration shot s, Y_s = Re sum_i kappa_i w_ic u_i(s) / m_ic over the
    strings that s reads. Under Pauli noise u_i depends only on the error that occurs, not on which eigenstate was
    prepared, so the shots of one clique and product basis are identically distributed, and the variance is the sum
    over these groups of their number of shots times the sample variance of Y_s (0 for a group of one shot)."""
    readouts = _calibration_readouts(aquire, settings, outcomes)
    _, m_ic, w_ic = _clique_weights(aquire, readouts)
    g = np.asarray(aquire.H.weights) * string_means(aquire) / lam ** 2
    groups = defaultdict(list)
    for key, bases, u in readouts:
        groups[key, bases].append(sum(g[i] * w_ic[i, key] * value / m_ic[i, key] for i, value in u.items()).real)
    return float(sum(len(y) * np.var(y, ddof=1) for y in groups.values() if len(y) > 1))


def independent_fidelity_variance(aquire, lam, lam_variance):
    """The variance of O~_r from the fidelities, taken as independent: sum_i |c_i P~_i / lambda_i^2|^2
    Var(lambda_i)."""
    c, means = np.asarray(aquire.H.weights), string_means(aquire)
    return float(np.sum(np.abs(c * means / lam ** 2) ** 2 * lam_variance))


def rescaled_estimate(aquire, lam, fidelity):
    """O~_r at AQUIRE's last update step and its error bar, for fidelities lam whose uncertainty adds the variance
    fidelity (calibration_variance or independent_fidelity_variance)."""
    c, means = np.asarray(aquire.H.weights), string_means(aquire)
    estimate = float(np.real(np.sum(c * means / lam)))
    scale = 1 / np.abs(lam)
    rescaled_graph = graph(aquire.covariance_graph.adj * np.outer(scale, scale))
    statistical = float(np.real(calculate_statistical_variance_estimate(rescaled_graph, aquire.scaling_matrix)))
    return {"estimate": estimate, "statistical_error": float(np.sqrt(statistical)),
            "fidelity_error": float(np.sqrt(fidelity)), "error_bar": float(np.sqrt(statistical + fidelity))}
