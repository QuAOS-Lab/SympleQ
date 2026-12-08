"""Rescaling AQUIRE's estimate by the Pauli fidelity of every measured string.

Under Pauli noise, as after twirling, a Clifford measurement circuit C multiplies the expectation value of every
Pauli string it measures by a factor that does not depend on the state:

    <P_i>_noisy = lambda_i <P_i>,   lambda_i = sum_E p_E omega^<E, D_i>,

where E runs over the circuit's errors moved to its end, D_i = C P_i C^dagger is the diagonal string that is read
out, and omega^<E, D_i> is the phase that the error E gives D_i. Dividing every measured expectation value by an
estimate of lambda_i removes the noise:

    O_corr = Re sum_i (c_i / lambda_i) <P_i>_noisy.

lambda_i is estimated from mirror diagnostics (C^-1 C on a random basis state |b>), pooling every mirror shot of
every clique that contains P_i, as the measurement data do. The second half of a mirror circuit measures the
eigenstate C^-1|b> of P_i, whose ideal value of D_i is known, so the mean of omega^(s_i(x) - s_i(b)) over the shots,
with s_i(x) the exponent of D_i read from outcome x, estimates lambda_i(C^-1) lambda_i(C). Taking lambda_i(C^-1) equal
to lambda_i(C) gives lambda_i = sqrt(lambda_i,mirror). This last step is exact for depolarising noise only.

Error bar of O_corr: AQUIRE's statistical variance, from its covariance graph with every string scaled by
1/|lambda_i|, plus the variance from the uncertainty of the lambda_i, sum_i |c_i <P_i>_noisy / lambda_i^2|^2
Var(lambda_i), with the lambda_i taken as independent. It has no term for the error of the model behind lambda_i.
"""
import numpy as np
from sympleq.applications.measurement.aquire_utils import calculate_statistical_variance_estimate
from sympleq.applications.measurement.covariance_graph import graph


def string_means(aquire):
    """<P_i>_noisy of every string, from AQUIRE's measurement data (0 for strings never measured)."""
    counts = np.array([aquire.data[i, i, :] for i in range(aquire.data.shape[0])], dtype=float)
    d = counts.shape[1]
    total = counts.sum(axis=1)
    return np.where(total > 0, counts @ np.exp(2j * np.pi * np.arange(d) / d) / np.maximum(total, 1), 0)


def mirror_fidelities(aquire):
    """lambda_i = sqrt(mean omega^(s_i(x) - s_i(b))) from all mirror diagnostic shots, and the variance of each."""
    if aquire.config.diagnostic_mode != "mirror":
        raise ValueError("Rescaling needs mirror diagnostics.")
    p = aquire.H.n_paulis()
    total, n = np.zeros(p, dtype=complex), np.zeros(p)
    for clique, outcome, expected in zip(aquire.cliques, aquire.diagnostic_results, aquire.diagnostic_expected_outputs):
        P1, _, k_dict = aquire.circuit_dictionary[str(clique)]           # P1: the clique's strings after C
        L = int(P1.lcm)
        shift = np.asarray(outcome, dtype=int) - np.asarray(expected, dtype=int)
        for j0, entries in k_dict.items():
            for a0, a1, _ in entries:
                if a0 == a1:                                                # string a0 is read from row j0 of P1
                    s = sum((int(shift[q]) * int(P1.z_exp[int(j0), q]) * L) // int(P1.dimensions[q])
                            for q in range(P1.n_qudits())) % L
                    total[a0] += np.exp(2j * np.pi * s / L)
                    n[a0] += 1
    mirror = np.where(n > 0, total / np.maximum(n, 1), 1.0)
    mirror_variance = np.where(n > 0, (1 - np.abs(mirror) ** 2) / np.maximum(n, 1), 0.0)
    lam = np.sqrt(mirror)
    return lam, mirror_variance / (4 * np.maximum(np.abs(mirror), 1e-12))


def rescaled_estimate(aquire, lam, lam_variance):
    """O_corr at AQUIRE's last update step and its error bar, for fidelities lam with variances lam_variance."""
    c, means = np.asarray(aquire.H.weights), string_means(aquire)
    estimate = float(np.real(np.sum(c * means / lam)))
    scale = 1 / np.abs(lam)
    rescaled_graph = graph(aquire.covariance_graph.adj * np.outer(scale, scale))
    statistical = float(np.real(calculate_statistical_variance_estimate(rescaled_graph, aquire.scaling_matrix)))
    fidelity = float(np.sum(np.abs(c * means / lam ** 2) ** 2 * lam_variance))
    return {"estimate": estimate, "statistical_error": float(np.sqrt(statistical)),
            "fidelity_error": float(np.sqrt(fidelity)), "error_bar": float(np.sqrt(statistical + fidelity))}
