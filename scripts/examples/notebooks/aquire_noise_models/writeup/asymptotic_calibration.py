"""The rescaled estimate of the twirl+calibration protocol with unlimited shots, from exact outcome probabilities.

For each (model, commutation mode, strength), AQUIRE's run of repeat 0 of the twirl+calibration protocol is repeated
with its seed (as experiment.run_one does), which gives that run's allocation. With the shot fraction of each clique
from that allocation, every string's readout is replaced by its exact expectation value: on psi for the measurement
shots, and on every calibration state (each product basis of the clique, rescaling.product_bases, with every label)
for the calibration shots, averaged as the calibration shots average them: over the labels uniformly and over the
clique's bases equally. The script also records how much the calibrated factor of a string varies between the
calibration states of a clique, which twirling should make zero.
"""
import itertools
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the aquire_noise_models folder
import experiment  # noqa: E402  (before numba is imported: sets NUMBA_NUM_THREADS)

OUT = os.path.join(experiment.DATA, "asymptotic_calibration.jsonl")


def asymptotic(args):
    model, mode, strength = args
    import numpy as np
    import rescaling
    from sympleq.applications.measurement.aquire import Aquire
    from noise_models import MODELS, GateNoiseSimulator, Twirled
    from plaquette import plaquette_hamiltonian, product_state

    t0 = time.time()
    H, psi = plaquette_hamiltonian(3, 0.01), product_state(3)
    sim = GateNoiseSimulator(H.dimensions, [Twirled(MODELS[model](strength=strength, d=3))])
    ideal = GateNoiseSimulator(H.dimensions)
    seed = int(np.random.SeedSequence([0, experiment.MODES.index(mode)]).generate_state(1)[0] % (2**31 - 1))
    experiment.seed_all(seed)
    aquire = Aquire(H=H, psi=psi, commutation_mode=mode)
    experiment.simulate(aquire, sim, [100, 1000, 10000])

    dims = [int(d) for d in H.dimensions]
    D, d = int(np.prod(dims)), aquire.data.shape[2]
    outcomes = np.array(np.unravel_index(np.arange(D), dims)).T
    shots = Counter(str(c) for c in aquire.cliques)
    p = aquire.H.n_paulis()
    noisy, noiseless, lam, weight = (np.zeros(p, dtype=complex), np.zeros(p, dtype=complex),
                                     np.zeros(p, dtype=complex), np.zeros(p))
    spread = 0.0
    for key, n in shots.items():
        P1, C, k_dict = aquire.circuit_dictionary[key]
        read = rescaling._read_strings(k_dict)
        values = [rescaling._string_values(P1, read, x, d) for x in outcomes]       # per outcome: {string: value}
        w = {i: np.array([v[i] for v in values]) for i, _, _ in read}
        pdf, pdf0 = sim(C, psi), ideal(C, psi)
        per_basis = {i: [] for i in w}                                              # per basis: mean u_i over labels
        for bases in rescaling.product_bases(aquire, key):
            u = {i: [] for i in w}
            for labels in itertools.product(*(range(q) for q in dims)):
                pdf_cal = sim(C, rescaling.calibration_state(bases, labels, dims))
                for i in w:
                    mu = rescaling.ideal_value(aquire.H, i, bases, labels)
                    if mu is not None:
                        u[i].append((pdf_cal @ w[i]) / mu)
            for i in w:
                if u[i]:
                    per_basis[i].append(np.mean(u[i]))
                    spread = max(spread, float(np.max(np.abs(np.array(u[i]) - u[i][0]))))
        for i in w:
            lam_ic = np.mean(per_basis[i])
            spread = max(spread, float(np.max(np.abs(np.array(per_basis[i]) - lam_ic))))
            noisy[i] += n * (pdf @ w[i])
            noiseless[i] += n * (pdf0 @ w[i])
            lam[i] += n * lam_ic
            weight[i] += n
    measured = weight > 0
    for a in (noisy, noiseless, lam):
        a[measured] /= weight[measured]
    lam[~measured] = 1
    c = np.asarray(aquire.H.weights)
    return {"model": model, "mode": mode, "strength": strength, "seed": seed,
            "exact": float(np.real(aquire.true_mean_value)),
            "noiseless_infinite": float(np.real(np.sum(c * noiseless))),
            "estimate_infinite": float(np.real(np.sum(c * noisy))),
            "calibrated_infinite": float(np.real(np.sum(c * noisy / lam))),
            "fidelity_spread": spread, "min_abs_fidelity": float(np.min(np.abs(lam[measured]))),
            "run_estimate": float(np.real(aquire.estimated_mean[-1])), "strings_measured": int(measured.sum()),
            "cliques": len(shots), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    models = ["uniform", "depolarising", "over_rotation", "dephasing", "phase_error"]
    grid = [(m, mode, s) for m in models for mode in ("general", "quditwise") for s in (0.125, 0.25, 0.5, 1.0)]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    t0 = time.time()
    with open(OUT, "w") as f, get_context("spawn").Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(asymptotic, grid), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{k}/{len(grid)} ({time.time() - t0:.0f} s): {r['model']} {r['mode']} s={r['strength']}: "
                  f"uncorrected {100 * (r['estimate_infinite'] - r['exact']) / abs(r['exact']):+.3f}%, "
                  f"calibrated {100 * (r['calibrated_infinite'] - r['exact']) / abs(r['exact']):+.2e}%, "
                  f"spread {r['fidelity_spread']:.1e}", flush=True)
