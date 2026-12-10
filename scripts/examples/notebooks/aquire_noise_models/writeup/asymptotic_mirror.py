"""The estimates of the twirl+mirror protocol with unlimited shots, from exact outcome probabilities.

For each (model, commutation mode, strength), AQUIRE's run of repeat 0 is repeated with its seed (as experiment.run_one
does), which gives the same allocation as the saved run. With the shot fraction of each clique from that allocation,
the uncorrected and the rescaled estimates are evaluated with every string's readout replaced by its exact expectation
value: the noisy readout of the measurement circuit on psi, and the mirror readout averaged over all inputs b (drawn
uniformly by AQUIRE).
"""
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the aquire_noise_models folder
import experiment  # noqa: E402  (before numba is imported: sets NUMBA_NUM_THREADS)

OUT = os.path.join(experiment.DATA, "asymptotic_mirror.jsonl")


def string_readouts(P1, k_dict, outcomes):
    """{string a0: omega exponent of its value for every outcome}, with AQUIRE's map from update_data."""
    import numpy as np
    L = int(P1.lcm)
    dims = np.array([int(d) for d in P1.dimensions])
    out = {}
    for j0, entries in k_dict.items():
        for a0, a1, s1 in entries:
            if a0 == a1:
                s0 = (outcomes * P1.z_exp[int(j0)] * L // dims).sum(axis=1) % L
                out[a0] = (s0 + int((P1.phases[int(j0)] + s1) / 2)) % L, L
    return out


def asymptotic(args):
    model, mode, strength = args
    import numpy as np
    from sympleq.applications.measurement.aquire import Aquire
    from noise_models import MODELS, GateNoiseSimulator, Twirled
    from plaquette import plaquette_hamiltonian, product_state

    t0 = time.time()
    H, psi = plaquette_hamiltonian(3, 0.01), product_state(3)
    noise = Twirled(MODELS[model](strength=strength, d=3))
    sim, ideal = GateNoiseSimulator(H.dimensions, [noise]), GateNoiseSimulator(H.dimensions)
    seed = int(np.random.SeedSequence([0, experiment.MODES.index(mode)]).generate_state(1)[0] % (2**31 - 1))
    experiment.seed_all(seed)
    aquire = Aquire(H=H, psi=psi, commutation_mode=mode, enable_diagnostics=True, diagnostic_mode="mirror")
    experiment.simulate(aquire, sim, [100, 1000, 10000])

    dims = [int(d) for d in H.dimensions]
    D = int(np.prod(dims))
    outcomes = np.array(np.unravel_index(np.arange(D), dims)).T
    shots = Counter(str(c) for c in aquire.cliques)               # shots per clique (mirror shots: the same)
    p = aquire.H.n_paulis()                                     # AQUIRE's (sorted) string order
    noisy, noiseless, mirror, weight = (np.zeros(p, dtype=complex), np.zeros(p, dtype=complex),
                                        np.zeros(p, dtype=complex), np.zeros(p))
    for key, n in shots.items():
        P1, C, k_dict = aquire.circuit_dictionary[key]
        readouts = string_readouts(P1, k_dict, outcomes)
        pdf, pdf0 = sim(C, psi), ideal(C, psi)
        mirror_circuit = C.inverse() + C
        pdf_b = [sim(mirror_circuit, np.eye(D)[b]) for b in range(D)]
        for a0, (index, L) in readouts.items():
            w = np.exp(2j * np.pi * index / L)
            noisy[a0] += n * (pdf @ w)
            noiseless[a0] += n * (pdf0 @ w)
            mirror[a0] += n * np.mean([(pdf_b[b] @ w) / w[b] for b in range(D)])
            weight[a0] += n
    measured = weight > 0
    noisy[measured] /= weight[measured]
    noiseless[measured] /= weight[measured]
    mirror[measured] /= weight[measured]
    lam = np.where(measured, np.sqrt(np.where(measured, mirror, 1)), 1)
    c = np.asarray(aquire.H.weights)
    exact = float(np.real(aquire.true_mean_value))
    return {"model": model, "mode": mode, "strength": strength, "seed": seed, "exact": exact,
            "noiseless_infinite": float(np.real(np.sum(c * noiseless))),
            "estimate_infinite": float(np.real(np.sum(c * noisy))),
            "rescaled_infinite": float(np.real(np.sum(c * noisy / lam))),
            "run_estimate": float(np.real(aquire.estimated_mean[-1])), "strings_measured": int(measured.sum()),
            "cliques": len(shots), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    models = ["uniform", "depolarising", "over_rotation", "dephasing", "phase_error"]
    grid = [(m, mode, s) for m in models for mode in ("general", "quditwise") for s in (0.125, 0.25, 0.5, 1.0)]
    t0 = time.time()
    with open(OUT, "w") as f, get_context("spawn").Pool(8) as pool:
        for k, r in enumerate(pool.imap_unordered(asymptotic, grid), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{k}/{len(grid)} ({time.time() - t0:.0f} s)", flush=True)
