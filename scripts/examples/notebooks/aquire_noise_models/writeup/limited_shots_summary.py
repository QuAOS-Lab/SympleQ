"""Summary of limited_shots.py (takes seconds): the rescaled estimate at the shot numbers M of the paper's Fig. 3,
with a fresh Pauli frame on every shot (check B) and with K random compilations per clique (check A).

Errors and error bars are in % of |<O>|; z = error / error bar; "AQUIRE" is AQUIRE's own estimate from the same runs
(twirled noise, no diagnostics, so its error bar is statistical only).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the aquire_noise_models folder
import experiment  # noqa: E402
from noise_models import MODELS  # noqa: E402

with open(os.path.join(experiment.DATA, "limited_shots.jsonl")) as f:
    RUNS = [json.loads(line) for line in f if line.strip()]
STEPS = [s["shots"] for s in RUNS[0]["steps"]]


def table(runs, m):
    """(AQUIRE error, AQUIRE bar, rescaled error, rescaled bar, fidelity term, uncovered strings) at M = m, per run."""
    rows = []
    for r in runs:
        s = next(s for s in r["steps"] if s["shots"] == m)
        x, scale = s["rescaled"], 100 / abs(r["exact"])
        rows.append((scale * (s["estimate"] - r["exact"]), scale * s["statistical_error"],
                     scale * (x["estimate"] - r["exact"]), scale * x["error_bar"], scale * x["fidelity_error"],
                     s["uncovered"]))
    return np.array(rows).T


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def line(label, runs, m):
    """Runs with a rescaled error above 50% of |<O>| (a fidelity estimated as nearly 0 from a few calibration shots)
    are counted as blow-ups and left out of the rescaled root-mean-square and mean error."""
    e, b, er, br, fid, unc = table(runs, m)
    z, ok = er / br, np.abs(er) < 50
    return (f"{label:>8} {len(e):3d} | {rms(e):5.1f} {np.mean(e):+5.1f} {100 * np.mean(abs(e / b) < 2):4.0f}% | "
            f"{rms(er[ok]):5.1f} {np.mean(er[ok]):+5.1f}+-{np.std(er[ok], ddof=1) / np.sqrt(ok.sum()):3.1f} "
            f"{100 * np.mean(abs(z) < 1):4.0f}% {100 * np.mean(abs(z) < 2):4.0f}% {rms(z):5.2f} | "
            f"{np.median(br):5.1f} {np.median(fid):5.2f} | {np.mean(unc):4.1f} {np.sum(~ok):3d}")


HEADER = ("       M runs | AQUIRE: rms  mean |z|<2 | rescaled: rms  mean        |z|<1 |z|<2 rms z | median bar, "
          "fidelity term | uncovered strings, blow-ups")


def select(mode=None, model=None, compilations=None):
    return [r for r in RUNS if r["compilations"] == compilations and mode in (None, r["mode"])
            and model in (None, r["model"])]


print("== B: a fresh frame on every shot, all models, at every M")
for mode in experiment.MODES:
    print(f"-- {mode} commutation\n{HEADER}")
    for m in STEPS:
        print(line(str(m), select(mode), m))

print("\n== B, per model, general commutation")
for model in MODELS:
    print(f"-- {model}\n{HEADER}")
    for m in (100, 400, 1600, 6400):
        print(line(str(m), select("general", model), m))

print("\n== A: K random compilations per clique, general commutation (K = inf: a fresh frame on every shot)")
for model in ("over_rotation", "phase_error"):
    print(f"-- {model}\n" + HEADER.replace("       M", "    K, M"))
    for m in (400, 1600, 6400):
        for k in sorted({r["compilations"] for r in RUNS if r["compilations"]}) + [None]:
            runs = select("general", model, k)
            if runs:
                print(line(f"{k or 'inf'},{m}", runs, m))

print("\n== For reference: AQUIRE as published (baseline protocol of results.jsonl, H^4 diagnostics, error bar with "
      "its systematic term), s = 1, all models; its update steps are 100, 1000 and 10^4 shots")
with open(os.path.join(experiment.DATA, "results.jsonl")) as f:
    BASELINE = [r for r in map(json.loads, f) if r["protocol"] == "baseline" and r["strength"] == 1.0]
for mode in experiment.MODES:
    for j, m in enumerate(BASELINE[0]["shots"]):
        runs = [r for r in BASELINE if r["mode"] == mode]
        e = np.array([100 * (r["estimate"][j] - r["exact"]) / abs(r["exact"]) for r in runs])
        b = np.array([100 * r["error_bar"][j] / abs(r["exact"]) for r in runs])
        print(f"  {mode:10s} M={m:5d}: rms {rms(e):4.1f}, mean {np.mean(e):+4.1f}, "
              f"{100 * np.mean(abs(e / b) < 2):3.0f}% within 2 error bars, median error bar {np.median(b):4.1f}")
