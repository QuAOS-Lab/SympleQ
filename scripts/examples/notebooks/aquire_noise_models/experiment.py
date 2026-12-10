"""Run AQUIRE on the plaquette under one noise model, or a grid of them, saving every run.

Each run: AQUIRE as in the paper (one diagnostic shot per measurement shot; systematic error of Eq. 8b), with
measurement and diagnostic outcomes drawn from the exact noisy outcome probabilities of
noise_models.GateNoiseSimulator and given to AQUIRE through its hardware interface (simulate). The protocol sets the
noise and the diagnostics:

    baseline            the gate noise as it is; H^4 diagnostics from random computational inputs (App. D)
    twirl               the gate noise Pauli-twirled (noise_models.Twirled); the same diagnostics
    twirl+mirror        the gate noise Pauli-twirled; mirror diagnostics C^-1 C from random computational inputs
    twirl+calibration   the gate noise Pauli-twirled; instead of AQUIRE's diagnostics, one calibration shot per
                        measurement shot: the clique's measurement circuit on a random product eigenstate
                        (rescaling.calibration_settings), prepared without error

and the same with the twirl run shot by shot: pauli, pauli+mirror and pauli+calibration, and clifford,
clifford+mirror and clifford+calibration. Their gate noise is as it is, and every shot (measurement, diagnostic or
calibration) runs its own random instance of the circuit (Circuit.pauli_twirl_instance or
Circuit.clifford_twirl_instance), whose frames are gates with their own noise; the outcome is drawn from the
instance's exact outcome probabilities and mapped back by its outcome_map.

run_one saves AQUIRE's estimate and errors at every update step. Its runs with mirror diagnostics or calibration
shots also save the rescaled estimate of rescaling.py, at the largest number of shots, with fidelities from the mirror
shots (taken as independent in its error bar) or from the calibration shots. run_steps saves the same, except that the
twirl+calibration runs have the rescaled estimate at every update step, from the calibration shots paired with the
measurement shots so far, and the mirror runs have none.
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
from sympleq import int_to_bases  # noqa: E402
from sympleq.applications.measurement.aquire import Aquire  # noqa: E402

import rescaling  # noqa: E402
from noise_models import MODELS, GateNoiseSimulator, Twirled  # noqa: E402
from plaquette import plaquette_hamiltonian, product_state  # noqa: E402

MODES = ("general", "quditwise")
# saved runs and figures: data/aquire_noise_models/ at the repository root, outside git
DATA = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "data",
                                     "aquire_noise_models"))
# protocol -> (twirl: None, "exact" (noise_models.Twirled), or "pauli" or "clifford" (a random instance per shot);
#              AQUIRE's diagnostic mode, None: calibration shots instead of AQUIRE's diagnostics)
PROTOCOLS = {"baseline": (None, "random"),
             "twirl": ("exact", "random"), "twirl+mirror": ("exact", "mirror"), "twirl+calibration": ("exact", None),
             "pauli": ("pauli", "random"), "pauli+mirror": ("pauli", "mirror"), "pauli+calibration": ("pauli", None),
             "clifford": ("clifford", "random"), "clifford+mirror": ("clifford", "mirror"),
             "clifford+calibration": ("clifford", None)}


@numba.njit(cache=False)
def _seed_numba(seed):
    np.random.seed(seed)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    _seed_numba(seed)                                   # AQUIRE's covariance MCMC runs in numba


def start(model, strength, mode, repeat, protocol, d=3, g2=0.01):
    """A run's AQUIRE, noisy simulator and seed, with every random stream seeded."""
    twirl, diagnostic_mode = PROTOCOLS[protocol]
    H, psi = plaquette_hamiltonian(d, g2), product_state(d)
    noise = MODELS[model](strength=strength, d=d)
    sim = GateNoiseSimulator(H.dimensions, [Twirled(noise) if twirl == "exact" else noise])
    seed = int(np.random.SeedSequence([repeat, MODES.index(mode)]).generate_state(1)[0] % (2**31 - 1))
    seed_all(seed)
    diagnostics = {"enable_diagnostics": True, "diagnostic_mode": diagnostic_mode} if diagnostic_mode else {}
    return Aquire(H=H, psi=psi, commutation_mode=mode, **diagnostics), sim, seed


def record(aquire, sim, seed, model, strength, mode, repeat, shots, protocol):
    """A run's saved dict: its settings, the exact value and, per update step, AQUIRE's estimate and errors."""
    stat = np.asarray(aquire.statistical_variance, dtype=float)
    syst = (np.asarray(aquire.systematic_variance, dtype=float) if aquire.config.enable_diagnostics
            else np.zeros_like(stat))
    return {"model": model, "strength": strength, "mode": mode, "repeat": repeat, "protocol": protocol,
            "seed": seed, "parameters": sim.models[0].describe(),
            "exact": float(np.real(aquire.true_mean_value)), "shots": list(shots),
            "estimate": [float(np.real(x)) for x in aquire.estimated_mean],
            "statistical_error": np.sqrt(stat).tolist(), "systematic_error": np.sqrt(syst).tolist(),
            "error_bar": np.sqrt(stat + syst).tolist()}


def run_one(model, strength, mode, repeat, shots=(100, 1000, 10000), protocol="baseline", d=3, g2=0.01):
    """One AQUIRE run. Returns a dict with the exact value and, per update step, estimate and errors."""
    t0 = time.time()
    aquire, sim, seed = start(model, strength, mode, repeat, protocol, d, g2)
    twirl, diagnostic_mode = PROTOCOLS[protocol]
    simulate(aquire, sim, shots, twirl=twirl, twirl_rng=np.random.default_rng([seed, 2]))
    result = record(aquire, sim, seed, model, strength, mode, repeat, shots, protocol)
    if diagnostic_mode == "mirror":
        lam, lam_variance = rescaling.mirror_fidelities(aquire)
        result["rescaled"] = rescaling.rescaled_estimate(
            aquire, lam, rescaling.independent_fidelity_variance(aquire, lam, lam_variance))
    if diagnostic_mode is None:
        rng = np.random.default_rng(seed)
        settings = rescaling.calibration_settings(aquire, rng)
        outcomes = calibration_outcomes(aquire, sim, settings, rng, twirl=twirl,
                                        twirl_rng=np.random.default_rng([seed, 3]))
        lam, lam_variance = rescaling.calibrated_fidelities(aquire, settings, outcomes)
        result["rescaled"] = rescaling.rescaled_estimate(
            aquire, lam, rescaling.calibration_variance(aquire, settings, outcomes, lam))
        # for comparison: the fidelity error with the fidelities taken as independent
        result["rescaled"]["fidelity_error_independent"] = float(np.sqrt(
            rescaling.independent_fidelity_variance(aquire, lam, lam_variance)))
    result["seconds"] = round(time.time() - t0, 1)
    return result


def run_steps(model, strength, mode, repeat, shots=(100, 1000, 10000), protocol="baseline", d=3, g2=0.01):
    """As run_one, but a run with calibration shots saves the rescaled estimate at every update step, from the
    calibration shots paired with the measurement shots so far, and a run with mirror diagnostics saves no rescaled
    estimate. The calibration settings are drawn in shot order from their own seeded generator, so the settings of a
    step extend those of the step before, and only the new calibration shots are run, with outcomes from a generator
    kept between steps."""
    t0 = time.time()
    aquire, sim, seed = start(model, strength, mode, repeat, protocol, d, g2)
    twirl, diagnostic_mode = PROTOCOLS[protocol]
    rescaled, pdfs, settings, outcomes = [], {}, [], []
    outcome_rng, twirl_rng = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 3])

    def rescale():
        new = rescaling.calibration_settings(aquire, np.random.default_rng([seed, 0]))[len(settings):]
        outcomes.extend(calibration_outcomes(aquire, sim, new, outcome_rng, pdfs, twirl, twirl_rng))
        settings.extend(new)
        lam, _ = rescaling.calibrated_fidelities(aquire, settings, outcomes)
        rescaled.append(rescaling.rescaled_estimate(
            aquire, lam, rescaling.calibration_variance(aquire, settings, outcomes, lam)))

    simulate(aquire, sim, shots, after_step=rescale if diagnostic_mode is None else None, twirl=twirl,
             twirl_rng=np.random.default_rng([seed, 2]))
    result = record(aquire, sim, seed, model, strength, mode, repeat, shots, protocol)
    if rescaled:
        result["rescaled"] = {key: [step[key] for step in rescaled] for key in rescaled[0]}
    result["seconds"] = round(time.time() - t0, 1)
    return result


def twirl_instance(circuit, twirl, rng):
    """A random instance of the circuit, twirled shot by shot (twirl "pauli" or "clifford"), and its outcome_map."""
    return circuit.pauli_twirl_instance(rng) if twirl == "pauli" else circuit.clifford_twirl_instance(rng)


def simulate(aquire, sim, update_steps, after_step=None, twirl=None, twirl_rng=None):
    """AQUIRE's simulate_observable through its hardware interface, as on a device: at every update step, allocate
    the measurements, draw each outcome from sim on psi, and input them; with diagnostics, then construct the
    diagnostic circuits, draw each outcome from sim on the circuit's input state, and input them; then call
    after_step(), if given. sim gives the exact outcome probabilities, computed once per clique and input state;
    with twirl "pauli" or "clifford", every shot runs its own random instance of the circuit, drawn with one of two
    generators spawned from twirl_rng, one for the measurement shots and one for the diagnostic shots, so that the
    measurement shots do not depend on the diagnostic mode."""
    dims, pdfs = aquire.H.dimensions, {}
    rngs = dict(zip(("measurement", "diagnostic"), twirl_rng.spawn(2))) if twirl_rng is not None else {}

    def outcome(circuit, state, key):
        if twirl in ("pauli", "clifford"):
            instance, outcome_map = twirl_instance(circuit, twirl, rngs[key[0]])
            pdf = np.clip(np.asarray(sim(instance, state), dtype=float), 0, None)
            x = int_to_bases(np.random.choice(len(pdf), p=pdf / pdf.sum()), dims)
            return outcome_map[np.arange(len(dims)), x]
        key += (np.asarray(state).tobytes(),)
        if key not in pdfs:
            pdf = np.clip(np.asarray(sim(circuit, state), dtype=float), 0, None)
            pdfs[key] = pdf / pdf.sum()
        return int_to_bases(np.random.choice(len(pdfs[key]), p=pdfs[key]), dims)

    done = 0
    for total in update_steps:
        aquire.allocate_measurements(total - done)
        aquire.input_measurement_data([outcome(aquire.circuit_dictionary[str(c)][1], aquire.config.psi,
                                               ("measurement", str(c))) for c in aquire.cliques_since_last_update()])
        if aquire.config.enable_diagnostics:
            aquire.construct_diagnostic_circuits()
            n = len(aquire.diagnostic_results)
            aquire.input_diagnostic_data([
                outcome(c, aquire.diagnostic_states[n + i], ("diagnostic", str(aquire.cliques[n + i])))
                for i, c in enumerate(aquire.diagnostic_circuits_since_last_update())])
        if after_step is not None:
            after_step()
        done = total


def calibration_outcomes(aquire, sim, settings, rng, pdfs=None, twirl=None, twirl_rng=None):
    """One outcome per calibration shot: the clique's measurement circuit, run by sim on the calibration state,
    which is given exactly, as psi is for the measurement shots. pdfs: a cache of the outcome probabilities, kept
    between calls if given. With twirl "pauli" or "clifford", every shot runs its own random instance of the
    circuit, drawn with twirl_rng."""
    dims = [int(d) for d in aquire.H.dimensions]
    pdfs, outcomes = ({} if pdfs is None else pdfs), []
    for key, bases, labels in settings:
        if twirl in ("pauli", "clifford"):
            instance, outcome_map = twirl_instance(aquire.circuit_dictionary[key][1], twirl, twirl_rng)
            pdf = sim(instance, rescaling.calibration_state(bases, labels, dims))
            x = np.array(np.unravel_index(rng.choice(len(pdf), p=pdf), dims))
            outcomes.append(outcome_map[np.arange(len(dims)), x])
            continue
        if (key, bases, labels) not in pdfs:
            pdfs[key, bases, labels] = sim(aquire.circuit_dictionary[key][1],
                                           rescaling.calibration_state(bases, labels, dims))
        pdf = pdfs[key, bases, labels]
        outcomes.append(np.array(np.unravel_index(rng.choice(len(pdf), p=pdf), dims)))
    return outcomes


def _key(run):
    return (run["model"], float(run["strength"]), run["mode"], int(run["repeat"]), tuple(run["shots"]),
            run["protocol"])


def _run(task):
    run, args = task
    return run(*args)


def _running(lock):
    """The process id in the lock file, if that process is running."""
    try:
        pid = int(open(lock).read())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return None
    return pid


def run_grid(models, strengths, repeats, shots=(100, 1000, 10000), modes=MODES, protocols=("baseline",),
             path="results.jsonl", workers=2, run=run_one):
    """Run every (model, strength, mode, repeat, protocol) not already in path with run (run_one or run_steps), in
    parallel; returns the saved runs of this grid. While it runs, run_grid.lock in the folder of path holds its process
    id, and a run_grid of another process into the same folder only returns the saved runs."""
    grid = [(m, float(s), mode, rep, tuple(shots), protocol) for protocol in protocols for m in models
            for s in strengths for mode in modes for rep in range(repeats)]
    done = set()
    if os.path.exists(path):
        done = {_key(json.loads(line)) for line in open(path) if line.strip()}
    todo = [args for args in grid if args not in done]
    print(f"{len(todo)} runs to do, {len(grid) - len(todo)} already saved in {os.path.basename(path)}")
    lock = os.path.join(os.path.dirname(os.path.abspath(path)), "run_grid.lock")
    other = _running(lock)
    if todo and other not in (None, os.getpid()):
        print(f"  process {other} is running into this folder: only the saved runs are returned")
        todo = []
    if todo:
        with open(lock, "w") as f:
            f.write(str(os.getpid()))
        t0 = time.time()
        try:
            with open(path, "a") as f, get_context("spawn").Pool(workers) as pool:
                for k, r in enumerate(pool.imap_unordered(_run, [(run, args) for args in todo]), 1):
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    if k % max(1, len(todo) // 20) == 0 or k == len(todo):
                        print(f"  {k}/{len(todo)} done ({time.time() - t0:.0f} s)", flush=True)
        finally:
            os.remove(lock)
    grid = set(grid)
    saved = (json.loads(line) for line in open(path) if line.strip())
    return list({_key(r): r for r in saved if _key(r) in grid}.values())        # one run per key
