# Learned preconditioner for self-consistent field iterations

Code, data and trained networks for H. Ehteshami and P. J. Hasnip, *Learned preconditioner for self-consistent field
iterations: one dimensional jellium–insulator–vacuum heterostructures*.

The LDOS preconditioner of Herbst and Levitt [J. Phys.: Condens. Matter **33**, 085503 (2021)] is extended with a learned
rescaling of the LDOS and a learned local polarizability, predicted by a convolutional network. The test bed is a small
plane-wave Kohn–Sham code for layered cells of jellium, model insulators and vacuum.

## Installation

Conda:

```bash
conda env create -f environment.yml
conda activate learned-precond
```

pip (Python 3.13):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Layout

| folder | contents |
|---|---|
| `src/` | the program: Kohn–Sham solver and SCF loop (`pwdft.py`), cell generator (`systems.py`), preconditioners and network (`precond.py`), hand-over (`handover.py`), training (`train.py`), shared benchmark code (`common.py`) |
| `scripts/` | the scripts that produce the results and figures of the paper; `run_all.sh` runs them in order |
| `data/` | SCF trajectories of the 32 training and 6 validation cells at $k_BT$ = 0.03 Ha, the same at 0.003 Ha (`kT0.003/`), and the cell list (`cells.json`) |
| `checkpoints/` | the 44 trained networks used in the paper (see below) |
| `results/` | raw results (one record per SCF run) and summaries, as used in the paper |
| `tests/` | checks against GPAW (`gpaw_ref/`), the Lang–Kohn comparison, and the DFTK comparison (`dftk_check/`) |

`MANIFEST.sha256` holds the checksums of the data, networks and results: `shasum -a 256 -c MANIFEST.sha256`.

## Quick checks

All commands run from the repository root.

```bash
python src/common.py                          # self-test, a few seconds
python -m unittest tests.test_jellium         # 162 checks against GPAW and basic physics, ~2 min
python scripts/analyze.py                     # benchmark statistics from results/, writes results/summary.json and figures/
python scripts/make_figures.py                # remaining figures of the paper, under a minute, written to figures/
```

## Full reproduction

```bash
NPROC=8 bash scripts/run_all.sh               # all results from the stored networks; several days on 8 cores
TRAIN=1 NPROC=8 bash scripts/run_all.sh       # the same, retraining all networks first
```

Results are written to `results/`, logs to `logs/`. A single benchmark suite runs with
`python scripts/bench.py <suite>[_fl] <nproc>`; the suffix `_fl` starts from the fragment density (the paper's default),
without it from the smeared positive charge (the poor start).

| paper | script | results |
|---|---|---|
| condition numbers | `scripts/condition.py` | `condition_fresh.json` |
| SCF benchmark | `scripts/bench.py fresh_fl`, `scripts/analyze.py` | `fresh_fl.json`, `summary.json` |
| Anderson settings, hand-over rule | `scripts/bench.py sweep[_fl]`, `rule`, `scripts/tune.py` | `sweep*.json`, `rule.json`, `tuned*.json` |
| ablation | `scripts/bench.py fresh_fl`, `scripts/analyze.py` | `fresh_fl.json`, `summary.json` |
| hyperparameters | `scripts/bench.py hp_fl`, `hptest_fl`, `scripts/hp.py` | `hp_fl.json`, `hp_best.json`, `hp_summary.json` |
| HL's optimal damping | `scripts/bench.py hlstep[_fl]`, `scripts/analyze_extra.py` | `hlstep*.json`, `extra_summary.json` |
| temperature and switching function | `scripts/bench.py frag_temp`, `temp_fl`, `scripts/temp.py` | `temp_fl.json`, `temp_summary.json` |
| poor start and hand-over | `scripts/bench.py fresh`, `extra`, `frag` | `fresh.json`, `extra.json`, `frag_info.json` |
| inner-solve accuracy | `scripts/bench.py exact_fl`, `scripts/exact.py` | `exact_fl.json`, `exact_summary.json` |
| step error | `scripts/newton.py`, `scripts/floor_analysis.py` | `baselines_fit.json`, `newton_*.json`, `floor_analysis.json` |
| test-bed properties | `scripts/cellprops.py`, `scripts/insulator_ldos.py`, `scripts/insulator_eps.py` | `gap.json`, `ldosfrac.json`, `kmesh.json`, `timing.json`, `insulator_*.json` |
| validation | `tests/test_jellium.py`, `tests/lang_kohn_compare.py`, `tests/dftk_check/run.sh` | `tests/results/`, `tests/dftk_check/compare.json` |
| figures | `scripts/make_figures.py`, `scripts/analyze.py` | `figures/` |

## Networks

`python src/train.py <epochs> <mode> <seed> <tag> [kT0.003]` writes `checkpoints/<tag>.pt`.

| tags | model | training |
|---|---|---|
| `full_s0`–`s4` | full model | 4 epochs, seeds 0–4 |
| `aonly_s0`–`s4`, `polonly_s0`–`s4`, `iso_s0`–`s4` | ablation: LDOS rescaling only, polarizability only, isotropic polarizability | 4 epochs, seeds 0–4 |
| `hp_c<width>_d<depth>_lr<rate>_s0`–`s2`, `full_e8_s0`–`s2` | hyperparameter study (width, depth, learning rate, 8 epochs) | seeds 0–2 |
| `lowT_s0`–`s2` | full model trained at $k_BT$ = 0.003 Ha | 4 epochs, seeds 0–2 |

The GPAW reference data in `tests/gpaw_ref/` were computed with `tests/gpaw_reference.py` in the environment
`tests/environment_gpaw.yml`. The DFTK comparison needs Julia ≥ 1.10 (`tests/dftk_check/Project.toml`).

## License

BSD 3-Clause, see `LICENSE`.
