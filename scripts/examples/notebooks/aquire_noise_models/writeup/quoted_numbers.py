"""Every number that the write-up quotes from the saved runs, by section of the write-up (takes seconds).

Reads, from experiment.DATA: results.jsonl (the notebook's runs), asymptotic_calibration.jsonl
(asymptotic_calibration.py) and asymptotic_mirror.jsonl (asymptotic_mirror.py). Errors and error bars are in % of
|<O>|, at the largest number of shots; z = error / error bar.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the aquire_noise_models folder
import experiment  # noqa: E402
from noise_models import MODELS  # noqa: E402
from noise_models.simulator import P_LOCAL  # noqa: E402
from plaquette import plaquette_hamiltonian  # noqa: E402

STRENGTHS = (0.125, 0.25, 0.5, 1.0)
GC, BC = experiment.MODES                                  # general and bitwise (quditwise) commutation
# method: (protocol, whether the rescaled estimate is used instead of AQUIRE's)
METHODS = {"baseline": ("baseline", False), "twirl": ("twirl", False), "rescaled": ("twirl+calibration", True),
           "twirl + mirror diagnostics": ("twirl+mirror", False)}


def load(name):
    with open(os.path.join(experiment.DATA, name)) as f:
        return [json.loads(line) for line in f if line.strip()]


RUNS = load("results.jsonl")


def select(method, mode=None, model=None, strength=None):
    """The runs of a method that match the given mode, model and strength (None: any)."""
    protocol, _ = METHODS[method]
    return [r for r in RUNS if r["protocol"] == protocol and mode in (None, r["mode"]) and model in (None, r["model"])
            and strength in (None, r["strength"])]


def errors(method, **match):
    """(error, error bar) arrays of the matching runs."""
    rescaled = METHODS[method][1]
    rows = []
    for r in select(method, **match):
        estimate, bar = ((r["rescaled"]["estimate"], r["rescaled"]["error_bar"]) if rescaled
                         else (r["estimate"][-1], r["error_bar"][-1]))
        rows.append((100 * (estimate - r["exact"]) / abs(r["exact"]), 100 * bar / abs(r["exact"])))
    return np.array(rows).reshape(-1, 2).T


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def within(method, k=2, **match):
    err, bar = errors(method, **match)
    return float(np.mean(np.abs(err / bar) < k))


def mean_of(method, key, **match):
    """The mean of a component of the rescaled error bar, in % of |<O>|."""
    return float(np.mean([100 * r["rescaled"][key] / abs(r["exact"]) for r in select(method, **match)]))


def heading(text):
    print(f"\n== {text}")


heading("Table 1: root-mean-square error (% of runs with |z| < 2), over all models")
for method in ("baseline", "twirl", "rescaled"):
    cells = [f"{rms(errors(method, mode=mode, strength=s)[0]):.1f} ({100 * within(method, mode=mode, strength=s):.0f})"
             for mode in (GC, BC) for s in STRENGTHS]
    print(f"  {method:9s} GC: {'  '.join(cells[:4])}   BC: {'  '.join(cells[4:])}")

heading("Results, baseline: runs within 2 error bars, general commutation")
n = sum(len(errors("baseline", mode=GC, model=m)[0]) for m in ("uniform", "depolarising", "over_rotation"))
k = sum(int(within("baseline", mode=GC, model=m) * len(errors("baseline", mode=GC, model=m)[0]))
        for m in ("uniform", "depolarising", "over_rotation"))
print(f"  uniform, depolarising, over-rotation, all strengths: {k} of {n}")
for m in ("dephasing", "phase_error"):
    err, bar = errors("baseline", mode=GC, model=m, strength=1.0)
    share = within("baseline", mode=GC, model=m, strength=1.0)
    print(f"  {m} at s = 1: mean z {np.mean(err / bar):.2f}, {100 * share:.0f}% within 2 error bars")

heading("Results, twirling: mean error and mean error bar at s = 1, general commutation (baseline -> twirl)")
for m in MODELS:
    e0, b0 = errors("baseline", mode=GC, model=m, strength=1.0)
    e1, b1 = errors("twirl", mode=GC, model=m, strength=1.0)
    print(f"  {m:14s} error {e0.mean():+.1f} -> {e1.mean():+.1f}   error bar {b0.mean():.1f} -> {b1.mean():.1f}")

heading("Results, rescaling: mean error at s = 1")
for mode in (GC, BC):
    print(f"  {mode:10s}" + "".join(f"  {m} {errors('rescaled', mode=mode, model=m, strength=1.0)[0].mean():+.2f}"
                                    for m in MODELS))
rms_cells = [rms(errors("rescaled", mode=mode, strength=s)[0]) for mode in (GC, BC) for s in STRENGTHS]
print(f"  root-mean-square error per mode and strength: {min(rms_cells):.1f} to {max(rms_cells):.1f}")
err, bar = errors("rescaled")
z = err / bar
print(f"  all {len(z)} runs: {100 * np.mean(abs(z) < 1):.0f}% within 1 error bar, {100 * np.mean(abs(z) < 2):.0f}% "
      f"within 2, root-mean-square z {rms(z):.2f}; mean error {err.mean():+.2f} "
      f"+- {err.std(ddof=1) / np.sqrt(len(err)):.2f}")
cells = {(mode, m, s): within("rescaled", mode=mode, model=m, strength=s) for mode in (GC, BC) for m in MODELS
         for s in STRENGTHS}
worst = min(cells, key=lambda cell: cells[cell])
print(f"  cells of 8 runs within 2 error bars: {100 * cells[worst]:.0f}% ({worst[1]}, {worst[0]}, s = {worst[2]}) to "
      f"{100 * max(cells.values()):.0f}%")
for mode in (GC, BC):
    bars = [errors("rescaled", mode=mode, strength=s)[1].mean() for s in STRENGTHS]
    print(f"  {mode:10s} mean error bar: " + ", ".join(f"s = {s}: {b:.1f}" for s, b in zip(STRENGTHS, bars)))

heading("Error bar of the rescaled estimate: its terms at s = 1 (mean, % of |<O>|)")
for mode in (GC, BC):
    statistical, fidelity = (mean_of("rescaled", key, mode=mode, strength=1.0)
                             for key in ("statistical_error", "fidelity_error"))
    independent = mean_of("rescaled", "fidelity_error_independent", mode=mode, strength=1.0)
    aquire = float(np.mean([100 * r["statistical_error"][-1] / abs(r["exact"])
                            for r in select("rescaled", mode=mode, strength=1.0)]))
    bar = errors("rescaled", mode=mode, strength=1.0)[1].mean()
    print(f"  {mode:10s} statistical {statistical:.2f}, fidelities {fidelity:.2f} (taken as independent "
          f"{independent:.2f}, {100 * (1 - independent / fidelity):.0f}% less); error bar / statistical term "
          f"{bar / statistical:.2f}, / AQUIRE's statistical error {bar / aquire:.2f}")

heading("Mirror diagnostics instead (AQUIRE's own estimate and error bar, twirled noise)")
MIRROR = "twirl + mirror diagnostics"
err, bar = np.concatenate([errors(MIRROR, mode=GC, strength=s) for s in STRENGTHS[1:]], axis=1)
print(f"  general commutation, s >= 1/4: {100 * np.mean(abs(err / bar) < 2):.0f}% of {len(err)} runs within "
      "2 error bars")
bars = {m: errors(MIRROR, mode=GC, model=m, strength=1.0)[1].mean() for m in ("dephasing", "phase_error")}
print(f"  general commutation, s = 1: root-mean-square error {rms(errors(MIRROR, mode=GC, strength=1.0)[0]):.1f}; "
      f"mean error bar dephasing {bars['dephasing']:.1f}, phase_error {bars['phase_error']:.1f}")

heading("Table 2 and unlimited shots (asymptotic_calibration.jsonl)")
asym = {(a["model"], a["mode"], a["strength"]): a for a in load("asymptotic_calibration.jsonl")}
for m in MODELS:
    cells = [asym[m, mode, 1.0] for mode in (GC, BC)]
    bias = [100 * (a["estimate_infinite"] - a["exact"]) / abs(a["exact"]) for a in cells]
    print(f"  {m:14s} bias of AQUIRE's estimate at s = 1: {GC} {bias[0]:+.2f}  {BC} {bias[1]:+.2f}")
worst = max(abs(a["calibrated_infinite"] - a["exact"]) / abs(a["exact"]) for a in asym.values())
print(f"  rescaled estimate, every cell: relative error at most {worst:.1e}; fidelities agree between calibration "
      f"states to {max(a['fidelity_spread'] for a in asym.values()):.1e}")
for mode in (GC, BC):
    print(f"  {mode:10s} smallest |lambda_i| at s = 1: "
          f"{min(a['min_abs_fidelity'] for k, a in asym.items() if k[1] == mode and k[2] == 1.0):.2f}")

heading("Mirror shots as fidelity measurements, unlimited shots (asymptotic_mirror.jsonl)")
mirror = load("asymptotic_mirror.jsonl")
for mode in (GC, BC):
    worst = max((a for a in mirror if a["mode"] == mode), key=lambda a: abs(a["rescaled_infinite"] - a["exact"]))
    print(f"  {mode:10s} largest bias of the mirror-rescaled estimate: "
          f"{100 * (worst['rescaled_infinite'] - worst['exact']) / abs(worst['exact']):+.2f} ({worst['model']}, "
          f"s = {worst['strength']})")

heading("Assumptions: over-correction from preparation errors of the calibration states, at s = 1")
H = plaquette_hamiltonian(3, 0.01)
weight = max(int(np.sum((np.asarray(H.x_exp[i]) != 0) | (np.asarray(H.z_exp[i]) != 0)))
             for i in range(H.n_paulis()))
print(f"  largest string weight w = {weight}, w * s * xi_loc = {100 * weight * P_LOCAL:.2f}%")
