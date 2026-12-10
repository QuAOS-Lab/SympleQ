"""Two checks of twirl + rescaling at the shot numbers of the paper's hardware experiment (Fig. 3 of arXiv:2605.00682:
M = 25 to 6400 measurement shots, 10 repeated runs), at the paper's noise level (s = 1).

(B) Few shots: the twirl+calibration protocol with a fresh Pauli frame on every shot (the exact twirl, as in the
    write-up), evaluated at every M of Fig. 3, for every noise model and both commutation modes.
(A) Finite random compilations: as (B), but each clique's circuit has only K random compilations
    (noise_models.RandomCompilation), which its measurement shots cycle through; each calibration shot uses the
    compilation of the measurement shot it is paired with. For the coherent models, with general commutation.

AQUIRE updates its allocation at every M. At each M the rescaled estimate uses the calibration shots paired with the
measurement shots so far: calibration_settings and the calibration outcomes draw their random numbers in shot order,
from their own seeded generators, so drawing them again at every M reproduces the earlier calibration shots. Writes
limited_shots.jsonl to experiment.DATA, and skips the runs already saved there.

    python limited_shots.py [workers]
"""
import json
import os
import sys
import time
import zlib
from collections import Counter
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the aquire_noise_models folder
import experiment  # noqa: E402  (before numba is imported: sets NUMBA_NUM_THREADS)
import numpy as np  # noqa: E402
from sympleq import int_to_bases  # noqa: E402
from sympleq.applications.measurement.aquire import Aquire  # noqa: E402

import rescaling  # noqa: E402
from noise_models import MODELS, GateNoiseSimulator, RandomCompilation, Twirled  # noqa: E402
from plaquette import plaquette_hamiltonian, product_state  # noqa: E402

STEPS = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400)   # the shot numbers M of Fig. 3 of the paper
REPEATS = 10                                             # the paper's 10 repeated runs
COMPILATIONS = (10, 30, 100)
OUT = os.path.join(experiment.DATA, "limited_shots.jsonl")


class Device:
    """The exact outcome probabilities of a clique's circuit on a state: with the exact twirl (compilations None), or
    with compilation shot % compilations of the clique's random compilations."""

    def __init__(self, noise, dims, compilations, seed):
        self.noise, self.dims, self.compilations, self.seed = noise, dims, compilations, seed
        self.twirled = GateNoiseSimulator(dims, [Twirled(noise)])
        self.sims, self.pdfs = {}, {}

    def pdf(self, key, circuit, state, shot):
        k = None if self.compilations is None else shot % self.compilations
        cache = (key, k, np.asarray(state).tobytes())
        if cache not in self.pdfs:
            sim = self.twirled
            if k is not None:
                if (key, k) not in self.sims:
                    seed = np.random.SeedSequence([self.seed, zlib.crc32(key.encode()), k])
                    self.sims[key, k] = GateNoiseSimulator(self.dims, [RandomCompilation(self.noise, seed)])
                sim = self.sims[key, k]
                sim.models[0].reset()
            pdf = np.clip(np.asarray(sim(circuit, state), dtype=float), 0, None)
            self.pdfs[cache] = pdf / pdf.sum()
        return self.pdfs[cache]


def measure(aquire, device, shots, counts):
    """Allocate and input the next measurement shots, as experiment.simulate does."""
    aquire.allocate_measurements(shots)
    outcomes = []
    for clique in aquire.cliques_since_last_update():
        key = str(clique)
        pdf = device.pdf(key, aquire.circuit_dictionary[key][1], aquire.config.psi, counts[key])
        counts[key] += 1
        outcomes.append(int_to_bases(np.random.choice(len(pdf), p=pdf), aquire.H.dimensions))
    aquire.input_measurement_data(outcomes)


def calibration(aquire, device, seed):
    """The calibration shots paired with the measurement shots so far: their settings and outcomes."""
    dims = [int(d) for d in aquire.H.dimensions]
    settings = rescaling.calibration_settings(aquire, np.random.default_rng([seed, 0]))
    rng, counts, outcomes = np.random.default_rng([seed, 1]), Counter(), []
    for key, bases, labels in settings:
        state = rescaling.calibration_state(bases, labels, dims)
        pdf = device.pdf(key, aquire.circuit_dictionary[key][1], state, counts[key])
        counts[key] += 1
        outcomes.append(np.array(np.unravel_index(rng.choice(len(pdf), p=pdf), dims)))
    return settings, outcomes


def run(model, mode, repeat, compilations=None, strength=1.0):
    t0 = time.time()
    H, psi = plaquette_hamiltonian(3, 0.01), product_state(3)
    seed = int(np.random.SeedSequence([repeat, experiment.MODES.index(mode)]).generate_state(1)[0] % (2**31 - 1))
    experiment.seed_all(seed)                          # as experiment.run_one
    device = Device(MODELS[model](strength=strength, d=3), H.dimensions, compilations, seed)
    aquire = Aquire(H=H, psi=psi, commutation_mode=mode)
    counts, done, steps = Counter(), 0, []
    for total in STEPS:
        measure(aquire, device, total - done, counts)
        done = total
        settings, outcomes = calibration(aquire, device, seed)
        lam, _ = rescaling.calibrated_fidelities(aquire, settings, outcomes)
        fidelity_variance = rescaling.calibration_variance(aquire, settings, outcomes, lam)
        rescaled = rescaling.rescaled_estimate(aquire, lam, fidelity_variance)
        covered = {i for i, _ in rescaling._clique_weights(
            aquire, rescaling._calibration_readouts(aquire, settings, outcomes))[0]}
        measured = {i for i in range(H.n_paulis()) if aquire.data[i, i, :].sum() > 0}
        both = sorted(measured & covered)
        steps.append({"shots": total, "estimate": float(np.real(aquire.estimated_mean[-1])),
                      "statistical_error": float(np.sqrt(np.real(aquire.statistical_variance[-1]))),
                      "rescaled": rescaled, "measured": len(measured), "uncovered": len(measured - covered),
                      "min_abs_fidelity": float(np.min(np.abs(lam[both]))) if both else None})
    return {"model": model, "mode": mode, "strength": strength, "repeat": repeat, "compilations": compilations,
            "seed": seed, "exact": float(np.real(aquire.true_mean_value)), "steps": steps,
            "seconds": round(time.time() - t0, 1)}


def _run(args):
    return run(*args)


def grid():
    few_shots = [(m, mode, r, None) for m in MODELS for mode in experiment.MODES for r in range(REPEATS)]
    compiled = [(m, "general", r, k) for k in COMPILATIONS for m in ("over_rotation", "phase_error")
                for r in range(REPEATS)]
    return few_shots + compiled


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    done = set()
    if os.path.exists(OUT):
        done = {(r["model"], r["mode"], r["repeat"], r["compilations"]) for r in map(json.loads, open(OUT))}
    todo = [args for args in grid() if args not in done]
    print(f"{len(todo)} runs to do, {len(done)} already saved in {os.path.basename(OUT)}", flush=True)
    t0 = time.time()
    with open(OUT, "a") as f, get_context("spawn").Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_run, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"  {k}/{len(todo)} {r['model']} {r['mode']} K={r['compilations']} repeat {r['repeat']}: "
                  f"{r['seconds']:.0f} s (total {time.time() - t0:.0f} s)", flush=True)
