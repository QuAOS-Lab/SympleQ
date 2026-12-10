"""The size of the differences between SympleQ's AQUIRE and the article's formulas (the note at the end of the
write-up's summary), on one run per commutation mode: 10^4 shots, twirled phase errors at s = 1.

(i) The mean: SympleQ uses the observed frequencies; Eq. 5a adds the prior a_imu = 1, which multiplies each string's
mean by m_i / (m_i + d). (ii) The statistical variance: SympleQ scales the covariances by m_ij / (m_i m_j), Eq. 3b by
(m_ij + 2) / ((m_i + 2)(m_j + 2)). (iii) Eq. 8b: SympleQ normalises the smoothed frequencies by m_i + 2 instead of
m_i + d_P, which changes each string's systematic error by a relative 1 / (m_i + 2) at most.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the aquire_noise_models folder
import experiment  # noqa: E402  (before numba is imported: sets NUMBA_NUM_THREADS)
import numpy as np  # noqa: E402
from sympleq.applications.measurement.aquire import Aquire  # noqa: E402

from noise_models import MODELS, GateNoiseSimulator, Twirled  # noqa: E402
from plaquette import plaquette_hamiltonian, product_state  # noqa: E402

H, psi = plaquette_hamiltonian(3, 0.01), product_state(3)
for mode in experiment.MODES:
    sim = GateNoiseSimulator(H.dimensions, [Twirled(MODELS["phase_error"](strength=1.0, d=3))])
    experiment.seed_all(7)
    aquire = Aquire(H=H, psi=psi, commutation_mode=mode)
    experiment.simulate(aquire, sim, [100, 1000, 10000])

    d = aquire.data.shape[2]
    counts = np.array([aquire.data[i, i, :] for i in range(aquire.data.shape[0])], dtype=float)
    m = counts.sum(axis=1)
    means = np.where(m > 0, counts @ np.exp(2j * np.pi * np.arange(d) / d) / np.maximum(m, 1), 0)
    c, exact = np.asarray(aquire.H.weights), float(np.real(aquire.true_mean_value))
    mean_sympleq = float(np.real(aquire.estimated_mean[-1]))
    mean_article = float(np.real(np.sum(c * means * m / (m + d))))
    S, A = aquire.scaling_matrix.astype(float), aquire.covariance_graph.adj
    error_sympleq = np.sqrt(float(np.real(aquire.statistical_variance[-1])))
    error_article = np.sqrt(float(np.real(np.sum(A * (S + 2) / np.outer(np.diag(S) + 2, np.diag(S) + 2)))))
    measured = m[m > 0]

    print(f"{mode}: m_i from {int(measured.min())} to {int(measured.max())}, exact <O> = {exact:.3f}")
    print(f"  (i) mean: SympleQ {mean_sympleq:.3f}, Eq. 5a {mean_article:.3f}, difference "
          f"{100 * (mean_article - mean_sympleq) / abs(exact):+.2f}% of |<O>|, "
          f"{abs(mean_article - mean_sympleq) / error_sympleq:.2f} statistical errors")
    print(f"  (ii) statistical error: SympleQ {error_sympleq:.4f}, Eq. 3b {error_article:.4f}, "
          f"ratio {error_article / error_sympleq:.4f}")
    print(f"  (iii) Eq. 8b: each string's systematic error changes by a relative {100 / (measured.min() + 2):.2f}% "
          "at most")
