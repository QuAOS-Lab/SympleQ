"""Run AQUIRE on the plaquette under one noise model, or a grid of them, saving every run.

Each run: AQUIRE as in the paper (one diagnostic shot per measurement shot; systematic error of Eq. 8b), with
measurement and diagnostic outcomes drawn from the exact noisy outcome probabilities of
noise_models.GateNoiseSimulator. The protocol sets the noise and the diagnostics:

    baseline       the gate noise as it is; H^4 diagnostics from random computational inputs (App. D)
    twirl          the gate noise Pauli-twirled (noise_models.Twirled); the same diagnostics
    twirl+mirror   the gate noise Pauli-twirled; mirror diagnostics C^-1 C from random computational inputs

Runs with mirror diagnostics also save the rescaled estimate of rescaling.py at the largest number of shots.
Seeds depend only on the commutation mode and the repeat, so for a given repeat all models, strengths and protocols
start from the same random stream; the allocation then adapts to the outcomes.
"""
import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")       # reproducible MCMC; must be set before numba is imported

import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
from sympleq.applications.measurement.aquire import Aquire  # noqa: E402

import rescaling  # noqa: E402
from noise_models import MODELS, GateNoiseSimulator, Twirled  # noqa: E402
from plaquette import plaquette_hamiltonian, product_state  # noqa: E402

MODES = ("general", "quditwise")
# protocol -> (twirled noise, AQUIRE diagnostic mode)
PROTOCOLS = {"baseline": (False, "random"), "twirl": (True, "random"), "twirl+mirror": (True, "mirror")}


@numba.njit(cache=False)
def _seed_numba(seed):
    np.random.seed(seed)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    _seed_numba(seed)                                   # AQUIRE's covariance MCMC runs in numba


def run_one(model, strength, mode, repeat, shots=(100, 1000, 10000), protocol="baseline", d=3, g2=0.01):
    """One AQUIRE run. Returns a dict with the exact value and, per update step, estimate and errors."""
    t0 = time.time()
    twirl, diagnostic_mode = PROTOCOLS[protocol]
    H, psi = plaquette_hamiltonian(d, g2), product_state(d)
    noise = MODELS[model](strength=strength, d=d)
    sim = GateNoiseSimulator(H.dimensions, [Twirled(noise) if twirl else noise])
    seed = int(np.random.SeedSequence([repeat, MODES.index(mode)]).generate_state(1)[0] % (2**31 - 1))
    seed_all(seed)
    aquire = Aquire(H=H, psi=psi, commutation_mode=mode, enable_diagnostics=True, diagnostic_mode=diagnostic_mode,
                    outcome_distribution_function=sim)
    aquire.simulate_observable(update_steps=list(shots))
    stat = np.asarray(aquire.statistical_variance, dtype=float)
    syst = np.asarray(aquire.systematic_variance, dtype=float)
    result = {"model": model, "strength": strength, "mode": mode, "repeat": repeat, "protocol": protocol,
              "diagnostic_mode": diagnostic_mode, "seed": seed, "parameters": sim.models[0].describe(),
              "exact": float(np.real(aquire.true_mean_value)), "shots": list(shots),
              "estimate": [float(np.real(x)) for x in aquire.estimated_mean],
              "statistical_error": np.sqrt(stat).tolist(), "systematic_error": np.sqrt(syst).tolist(),
              "error_bar": np.sqrt(stat + syst).tolist()}
    if diagnostic_mode == "mirror":                     # at the largest number of shots
        result["rescaled"] = rescaling.rescaled_estimate(aquire, *rescaling.mirror_fidelities(aquire))
    result["seconds"] = round(time.time() - t0, 1)
    return result


def protocol_of(run):
    """The protocol of a saved run. Runs saved before protocols existed had untwirled noise; those with zero-mode
    diagnostics belong to no current protocol."""
    if "protocol" in run:
        return run["protocol"]
    return "baseline" if run.get("diagnostic_mode", "zero") == "random" else "zero-mode diagnostics"


def normalise(run):
    """A saved run in the current format: with its protocol, and with its rescaled estimate under "rescaled" (runs
    saved before the pass/fail rescaling was dropped have "rescaled_tier1", and "rescaled_tier0", which is unused)."""
    run["protocol"] = protocol_of(run)
    if "rescaled_tier1" in run:
        run["rescaled"] = run.pop("rescaled_tier1")
    run.pop("rescaled_tier0", None)
    return run


def _key(run):
    return (run["model"], float(run["strength"]), run["mode"], int(run["repeat"]), tuple(run["shots"]),
            protocol_of(run))


def _run(args):
    return run_one(*args)


def run_grid(models, strengths, repeats, shots=(100, 1000, 10000), modes=MODES, protocols=("baseline",),
             path="results.jsonl", workers=2):
    """Run every (model, strength, mode, repeat, protocol) not already in path, in parallel; returns the saved runs
    of this grid, in the current format (normalise)."""
    grid = [(m, float(s), mode, rep, tuple(shots), protocol) for protocol in protocols for m in models
            for s in strengths for mode in modes for rep in range(repeats)]
    done = set()
    if os.path.exists(path):
        done = {_key(json.loads(line)) for line in open(path) if line.strip()}
    todo = [run for run in grid if run not in done]
    print(f"{len(todo)} runs to do, {len(grid) - len(todo)} already saved in {path}")
    t0 = time.time()
    with open(path, "a") as f, get_context("spawn").Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_run, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if k % max(1, len(todo) // 20) == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} done ({time.time() - t0:.0f} s)", flush=True)
    grid = set(grid)
    return [normalise(r) for r in (json.loads(line) for line in open(path) if line.strip()) if _key(r) in grid]
