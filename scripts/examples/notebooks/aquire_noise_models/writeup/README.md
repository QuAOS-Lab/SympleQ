# Scripts behind the write-up's numbers

Each number quoted in the write-up *AQUIRE under gate-level noise: twirling and rescaling* comes from the notebook's
figures or from one of the scripts in this folder. Run the scripts from any directory. All data is read from and written to
`experiment.DATA`, which is `data/aquire_noise_models/` at the repository root. That folder is not in git.

| Script | Reproduces | Reads | Writes | Time |
|---|---|---|---|---|
| `quoted_numbers.py` | Every number quoted from the saved runs, printed by section: Table 1; the Results paragraphs on the baseline, twirling, rescaling and the mirror diagnostics; the terms of the rescaled error bar (Methods, *Error bar*); Table 2 and the unlimited-shot figures; the bias of mirror shots used as fidelity measurements (Results, *Repairing the diagnostics instead*); the bound in *Assumptions* | `results.jsonl`, `asymptotic_calibration.jsonl`, `asymptotic_mirror.jsonl` | nothing | seconds |
| `asymptotic_calibration.py [workers]` | Twirl + rescaling with unlimited shots, from exact outcome probabilities | nothing | `asymptotic_calibration.jsonl` | about 15 min on 6 processes |
| `asymptotic_mirror.py` | Twirl + mirror diagnostics with unlimited shots | nothing | `asymptotic_mirror.jsonl` | about 15 min on 8 processes |
| `hardware_mode_calibration_check.py` | The check in Appendix A, with AQUIRE given only the Hamiltonian and the outcomes | nothing | nothing | about 2 min |
| `limited_shots.py [workers]` | Twirl + rescaling at the shot numbers of the paper's Fig. 3 (M = 25 to 6400, 10 repeats, s = 1): with a fresh Pauli frame on every shot for every model and both commutation modes, and with K = 10, 30, 100 random compilations per clique for the coherent models | nothing | `limited_shots.jsonl` | about 95 min on 8 processes |
| `limited_shots_summary.py` | Its summary, by number of shots and of compilations, with AQUIRE as published for reference | `limited_shots.jsonl`, `results.jsonl` | nothing | seconds |
| `article_vs_sympleq.py` | The note *SympleQ's AQUIRE and the article* after the summary: how far SympleQ's AQUIRE is from the article's Eqs. 3b, 5a and 8b on one run per commutation mode | nothing | nothing | about 2 min |

## Order

`quoted_numbers.py` needs three data files, made by three independent steps:

* `results.jsonl` comes from the notebook `../aquire_noise_models.ipynb`, which also draws the figures into
  `data/aquire_noise_models/`. It takes about 80 min per protocol on 8 cores. `experiment.run_grid` skips runs that are
  already saved, so a second run of the notebook only redraws the figures. The notebook runs the three methods of the
  write-up; the runs with mirror diagnostics, which the mirror paragraph of the Results quotes, need `"twirl+mirror"`
  added to `PROTOCOLS` in the notebook (another 80 min).
* `asymptotic_calibration.jsonl` and `asymptotic_mirror.jsonl` come from the two `asymptotic_*.py` scripts. Each script
  repeats AQUIRE's run of repeat 0 with the seed that `experiment.run_one` uses, to get the same allocation, then
  replaces every readout by its exact expectation value.

The other scripts run their own simulations and need no saved data.
