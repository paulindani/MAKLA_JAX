# Code for reproducing the experiments of "Divide, Interact, Sample: The Two-System Paradigm" by Chok, Lee, Paulin, and Vasil

This repository contains the reference implementation, benchmarks, and paper
materials for the MAKLA-BCSS-2 family of samplers — kinetic-Langevin
(underdamped) counterparts to MALA, with optional in-sampler covariance
adaptation (1-system / 2-system) and ensemble coupling. The codebase also
includes a parallel MALA family for comparison and a NUTS benchmarking harness
covering both BlackJAX and CmdStan.

## High-level structure

```
.
├── source/                       # core sampler library (importable Python package)
│   ├── Samplers/                 # one wrapper per sampler family + JIT kernels
│   └── utils.py                  # `covariance` helper used by the JAX kernels
├── bench_*.py                    # per-sampler bench drivers + orchestrators (see below)
├── plot_12way_paper_figures.py   # paper figure generation
├── bs_nuts.py                    # standalone NumPy NUTS, sanity-check tool
├── jax_models/                   # 47 PosteriorDB targets in JAX, 45 used for bench
├── jax_models_big/               # 3 high-dimensional PosteriorDB models (d=237/394/531)
├── jax_models_synthetic/         # synthetic targets exposed via the bench loader
├── stan_models/                  # CmdStan companions to the JAX models
├── Synthetic/                    # closed-form synthetic targets (Student-t d=10, banana d=2)
├── paper_results/                # archived NPZs used to generate the paper's figures
│   ├── results_9way/             # 12-way bench (9 BlackJAX × 45 models)
│   ├── results_cmdstan_3way/     # 12-way bench (3 CmdStan × 45 models)
│   ├── results_big/              # CPU fp64 8-way × 3 hard high-D models
│   ├── results_big_gpu/          # GPU fp32 8-way × 3 hard high-D models
│   └── results_8way_synthetic/   # 8-way synthetic-target run
├── results_9way/, results_big/, results_big_gpu/, …     # NEW bench runs land here
└── Two_System_Sampler/           # paper sources (LaTeX + figures + bib)
```

## Portability

All top-level bench orchestrators use a portable `REPO = Path("")` and
`PYTHON = "python"`. To run anything in the repo, **`cd` to the `MAKLA/`
directory** and activate a Python virtual environment with the necessary
packages installed (so `python` resolves to the venv interpreter). Every
script then resolves paths relative to the current working directory.

## Dependencies

The experiments need **Python ≥ 3.11** (3.14 was used for the paper) and
the packages below. Pinned versions are the ones used to produce the
published results; later versions should work on the bench side but have
not been validated against the figures.

| Package      | Version (paper) | Where it's used |
|---|---|---|
| `jax`        | 0.10.0          | every JIT kernel in `source/Samplers/JaxCodes/` plus the BlackJAX NUTS path |
| `blackjax`   | 1.5             | the 5 NUTS variants in `bench_nuts.py` (called by `bench_9way_45.py` / `bench_8way_3hard.py`) |
| `numpy`      | 2.4.4           | bench post-processing, NPZ I/O, MAP search |
| `scipy`      | 1.17.1          | `trust-ncg` MAP step in `bench_common.pso_trust_ncg_map`, Hessian factorisation, special functions in some posteriors |
| `pyswarms`   | 1.3.0           | particle-swarm warm-start before the trust-NCG step in `bench_common.pso_trust_ncg_map` |
| `matplotlib` | 3.10.8          | `plot_12way_paper_figures.py` |
| `cmdstanpy`  | 1.3.0           | CmdStan invocation in `bench_cmdstan_3way_45.py` and the helper in `bs_nuts.py` |
| `bridgestan` | 2.7.0           | NumPy-side log-density / gradient for the Stan models in `bs_nuts.py` |

`cmdstanpy` requires the **CmdStan** C++ toolchain to be installed
separately. The easiest way is one-shot via cmdstanpy itself:

```python
import cmdstanpy; cmdstanpy.install_cmdstan()
```

`bridgestan` similarly needs the BridgeStan source tree; set
`BRIDGESTAN_DIR` to its install path or rely on the default
`~/.bridgestan/`.

### Quick setup

```bash
# fresh venv with the paper's pinned versions:
python3.14 -m venv .venv
source .venv/bin/activate
pip install \
    "jax==0.10.0" "blackjax==1.5" "numpy==2.4.4" "scipy==1.17.1" \
    "pyswarms==1.3.0" "matplotlib==3.10.8" \
    "cmdstanpy==1.3.0" "bridgestan==2.7.0"

# install the CmdStan C++ binary used by cmdstanpy (~5 min):
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
```

For GPU runs (the `bench_8way_3hard_float32_gpu.py` script), install
JAX with the matching CUDA wheel instead, e.g.

```bash
pip install "jax[cuda13]==0.10.0"
```

## The `source/` package

Importable as `from source.Samplers import ...`. Each sampler family is a
`Samplers/<Name>.py` thin wrapper (state-dict API the benches consume) over a
`Samplers/JaxCodes/<name>_jax.py` JIT kernel.

```
source/
├── Samplers/
│   ├── MAKLA.py            ─┐
│   ├── CoupledMAKLA.py      ├─ wrappers: build per-chain caches,
│   ├── AdaptiveMAKLA.py     │            jit/shard_map the kernel,
│   ├── MALA.py              ├─            expose `init_*` + `*_jaxrun`
│   ├── CoupledMALA.py       │
│   ├── AdaptiveMALA.py     ─┘
│   └── JaxCodes/
│       ├── makla_jax.py             ─┐
│       ├── coupled_makla_jax.py      ├─ JIT inner kernels: OBABO step
│       ├── adaptive_makla_jax.py     │  (MAKLA-BCSS-2) or Langevin step
│       ├── mala_jax.py               │  (MALA), with cached lpost + grad
│       ├── coupled_mala_jax.py       │
│       └── adaptive_mala_jax.py     ─┘
└── utils.py                            (`covariance` helper used by the JAX kernels)
```

### Wrapper API (uniform across all six samplers)

```python
state = init_<name>(rng_key, vlpost, vgrad, beta_init,
                    h=..., logdensity_fn=..., test_fn=..., test_dim=...,
                    mesh=mesh)            # builds JIT runners + per-chain caches
state, m, sm, accept = <name>_jaxrun(state, num_iters)   # advance + accumulate stats
```

Optional `mesh` enables `shard_map` parallelism across the `'chain'` axis.
Optional `test_fn`/`test_dim` accumulate running stats in a transformed coord
system (e.g. constrained X for ESS while the chain runs in Hessian-rescaled Y).

### Kernel design

* **MAKLA-BCSS-2 family** (`makla_jax.py`, `coupled_makla_jax.py`,
  `adaptive_makla_jax.py`) — single Blanes–Casas–Sanz-Serna 2-stage HMC ME
  step per iteration with cached `lpost` and preconditioned grad (the "kick");
  2 fused `(lpost, grad)` model evaluations per step.
* **MALA family** (`mala_jax.py`, `coupled_mala_jax.py`, `adaptive_mala_jax.py`) —
  one Metropolis-adjusted Langevin step per iteration, 1 fused eval per step.

Both families return per-chain accept rates so `shard_map` can gather them
without a `psum` collective; `init_*` builds two paths internally
(no-mesh = `jax.jit`; with-mesh = `jit(shard_map(...))`) and dispatches in
the `*_jaxrun` step.

## Top-level bench scripts

The main directory contains five **orchestrators** (one per experiment in the
paper, plus a thin GPU wrapper around one of them) and one **per-sampler
bench driver** per sampler family. The orchestrators sequence the
per-sampler drivers as subprocesses and merge NPZ outputs by model.

### Orchestrators — paper experiments

| Script | Experiment in paper | Targets | Samplers |
|---|---|---|---|
| `bench_8way_synthetic.py`      | Section 7.1, synthetic geometries | 2 synthetic (Student-t d=10, banana d=2) | 8 = 4 MAKLA-BCSS-2 family + 4 MALA family (fixed-acc≥0.574 criterion) |
| `bench_9way_45.py`             | Section 7.2, BlackJAX side of the 45-model PosteriorDB sweep | 45 PosteriorDB models | 9 = 4 MAKLA-BCSS-2 family + 5 BlackJAX NUTS variants |
| `bench_cmdstan_3way_45.py`     | Section 7.2, CmdStan side of the 45-model PosteriorDB sweep | 45 PosteriorDB models | 3 CmdStan NUTS variants (DA, window-adapt diag, window-adapt full) |
| `bench_8way_3hard.py`          | Section 7.3, three high-dimensional non-Gaussian PosteriorDB models | 3 hard models: GLMM1 (d=237), Mth (d=394), 2pl_irt (d=531) | 8 = 3 MAKLA-BCSS-2 (static / 1-sys / 2-sys) + 5 BlackJAX NUTS variants |
| `bench_8way_3hard_float32_gpu.py` | Section 7.3 GPU companion: same 8×3 grid in fp32 | same 3 hard models | same 8 samplers, with `JAX_ENABLE_X64=0` and float32-safe ε defaults |

### Usage details — paper experiments

Four of the orchestrators are subprocess-launchers: they iterate over
(sampler, model) pairs, set the right per-sampler environment variables,
and call the matching per-sampler bench driver. NPZs from each per-sampler
run are **merged** into a single file (so re-running with `--skip` or new
models doesn't blow away earlier entries). The fifth,
`bench_8way_3hard_float32_gpu.py`, is a thin wrapper that sets float32 /
GPU-safe environment variables and execs `bench_8way_3hard.py`.

#### `bench_8way_synthetic.py` — Section 7.1, synthetic targets

8 samplers (4 MAKLA-BCSS-2 family + 4 MALA family) × 2 synthetic targets.
The MAKLA-BCSS-2 family uses the decay h-search criterion `acc ≥ 1 − h/16`;
the MALA family uses a fixed acceptance target of 0.574 (Roberts–Rosenthal
optimal-scaling). Targets are loaded from `jax_models_synthetic/`.

```bash
# Both default targets, all 8 samplers (writes to results_8way_synthetic/):
python -u bench_8way_synthetic.py

# Only one target -- existing entries in the NPZs are preserved:
python -u bench_8way_synthetic.py --targets synthetic_student_t_d10

# Drop some samplers:
python -u bench_8way_synthetic.py --skip mala_fxa amala_1sys_fxa

# Cheaper run (defaults are 2000 burn-in / 8000 sample dt-time):
python -u bench_8way_synthetic.py --burnin-time 1000 --sample-time 4000

# Custom output folder:
python -u bench_8way_synthetic.py --out-dir /tmp/synth_test
```

CLI flags: `--targets`, `--skip`, `--out-dir`, `--burnin-time`, `--sample-time`.

#### `bench_9way_45.py` — Section 7.2, BlackJAX 9-way on PosteriorDB

4 MAKLA-BCSS-2 family + 5 BlackJAX NUTS variants × 45 PosteriorDB models,
sequential (one sampler finishes before the next starts so timings are clean).
Combined with `bench_cmdstan_3way_45.py` this produces the 12-way panel of
Section 7.2.

```bash
# Full sweep (writes to results_9way/):
python -u bench_9way_45.py

# Skip samplers we've already run:
python -u bench_9way_45.py --skip nuts_van_wnd_diag coupled_makla

# Switch the MAKLA inner integrator across all 4 MAKLA samplers in one go
# (bcss2 = default, verlet = original BAB, bcss3 = 3-stage):
python -u bench_9way_45.py --makla-integrator verlet

# Don't run anything, just print the summary from cached NPZs:
python -u bench_9way_45.py --report-only

# Custom output folder:
python -u bench_9way_45.py --out-dir /custom/path
```

CLI flags: `--out-dir`, `--makla-integrator`, `--skip`, `--report-only`.

#### `bench_cmdstan_3way_45.py` — Section 7.2, CmdStan companion

The three CmdStan NUTS variants used in the 12-way comparison:
* `nuts_hess_da` — Hessian metric + dual-averaging step (`window=0` keeps
  the user-supplied metric frozen, so the Hessian info actually persists).
* `nuts_van_wnd_diag` — identity init metric, Stan's standard 3-phase
  window adaptation, diagonal mass.
* `nuts_van_wnd_full` — same, dense mass.

The two `hess_wnd_*` variants are intentionally omitted: Stan's Phase II
window adaptation overwrites any user-supplied initial metric, so they
become statistically indistinguishable from their `van_wnd_*` counterparts.

```bash
# Full sweep (writes to results_cmdstan_3way/):
python -u bench_cmdstan_3way_45.py

# Pick a subset of variants:
python -u bench_cmdstan_3way_45.py --variants nuts_hess_da

# Pick a subset of models:
python -u bench_cmdstan_3way_45.py --models arK_arK diamonds_diamonds

# Change run sizing:
python -u bench_cmdstan_3way_45.py --num-warmup 4000 --num-samples 16000 \
                                   --num-chains 200 --parallel-chains 28

# Custom output folder:
python -u bench_cmdstan_3way_45.py --out-dir /custom/path
```

CLI flags: `--out-dir`, `--variants`, `--skip`, `--models`, `--num-chains`,
`--parallel-chains`, `--num-warmup`, `--num-samples`.

#### `bench_8way_3hard.py` — Section 7.3, three hard high-D models (CPU, fp64)

8 samplers × 3 high-dimensional non-Gaussian PosteriorDB targets. Targets
live in `jax_models_big/`. The 1-sys / 2-sys adaptive runs use the same
5 000-dt adaptation schedule that worked on the radon n=20 benchmark; the
static MAKLA-BCSS-2 run skips the adaptation phase entirely and uses the
Hessian-at-MAP preconditioner throughout (see the docstring at the top of
the script for the full env-var list). NUTS variants use the standard
2000 warmup / 2000 burn-in / 8000 samples.

By default this is the **CPU fp64** run. Use `bench_8way_3hard_float32_gpu.py`
(below) for the GPU fp32 companion.

```bash
# Full 24-run sweep (writes to results_big/):
python -u bench_8way_3hard.py

# Re-use NPZs already on disk; only re-run what's missing:
# (this is the default -- re-running idempotently skips completed cells)
python -u bench_8way_3hard.py

# Skip whole samplers:
python -u bench_8way_3hard.py --skip-sampler makla 2sys

# Skip whole models:
python -u bench_8way_3hard.py --skip-model Mth 2pl_irt

# Force re-run a cell that already has an NPZ:
python -u bench_8way_3hard.py --force --skip-sampler 1sys nuts_hess_da \
        nuts_hess_wnd_diag nuts_hess_wnd_full nuts_van_wnd_diag nuts_van_wnd_full

# Just print summary, no runs:
python -u bench_8way_3hard.py --report-only

# Custom output folder:
python -u bench_8way_3hard.py --out-dir /custom/path
```

CLI flags: `--out-dir`, `--skip-sampler`, `--skip-model`, `--force`,
`--report-only`.

#### `bench_8way_3hard_float32_gpu.py` — Section 7.3 GPU companion

Thin wrapper around `bench_8way_3hard.py` that sets three env vars before
launching the bench, producing a float32 / GPU-safe run with the
appropriate numerical floors:

```python
BENCH_USE_X64=0          # JAX_ENABLE_X64=0
BENCH_EPS=1e-4           # ridge floor for cov projection in fp32
BENCH_STUCK_ABS_EPS=1e-5 # stuck-chain abs threshold in fp32
```

It defaults `--out-dir` to `results_big_gpu` (so fp32 NPZs don't overwrite
the fp64 CPU outputs) and forwards every other CLI argument unchanged to
`bench_8way_3hard.py`.

```bash
# Full 24-run sweep, fp32 (writes to results_big_gpu/):
python -u bench_8way_3hard_float32_gpu.py

# Re-use cached NPZs; only re-run missing cells:
python -u bench_8way_3hard_float32_gpu.py

# Skip a sampler or model, identical flags to bench_8way_3hard.py:
python -u bench_8way_3hard_float32_gpu.py --skip-sampler makla
python -u bench_8way_3hard_float32_gpu.py --skip-model GLMM1

# Override the default --out-dir if you want a different folder:
python -u bench_8way_3hard_float32_gpu.py --out-dir results_float32_alt
```

For GPU execution, install `jax[cuda13]` (or the appropriate CUDA build)
and the script will use the visible GPU automatically. Set
`CUDA_VISIBLE_DEVICES` if you need to target a specific device.

### Per-sampler bench drivers (invoked by the orchestrators)

| Script | Sampler | Phases per model |
|---|---|---|
| `bench_makla.py`           | basic MAKLA-BCSS-2                              | MAP → Hessian → h-search → burn-in → sample |
| `bench_3phase_atf.py`      | adaptive MAKLA-BCSS-2 (1- or 2-system, `BENCH_NUM_SYSTEMS`) | MAP → Hessian → adaptation w/ rolling cov → finalize → h-refine → burn-in → sample |
| `bench_coupled_makla.py`   | coupled MAKLA-BCSS-2                            | MAP → Hessian → h-search → burn-in → sample (per-shard independent ensemble pairs) |
| `bench_mala.py`            | basic MALA                                      | mirrors `bench_makla.py` (overdamped Langevin instead of BCSS-2) |
| `bench_3phase_atf_mala.py` | adaptive MALA (1- or 2-system)                  | mirrors `bench_3phase_atf.py` |
| `bench_coupled_mala.py`    | coupled MALA                                    | mirrors `bench_coupled_makla.py` |
| `bench_nuts.py`            | BlackJAX NUTS, 5 variants                       | one of {Hess+DA, Hess+WA-diag, Hess+WA-full, vanilla+WA-diag, vanilla+WA-full}, selected via `BENCH_NUTS_PRECOND` and `BENCH_NUTS_WARMUP` |

All driver scripts honour these env vars where applicable:

| Env var | Meaning |
|---|---|
| `BENCH_BURNIN_TIME`, `BENCH_SAMPLE_TIME` | diffusion-time budget; actual step count = `ceil(time / h)` |
| `BENCH_ONLY` | comma-separated subset of model names to run |
| `BENCH_LIMIT` | run only the first N models |
| `BENCH_SKIP_ODE` | drop the two ODE-based PosteriorDB models |
| `BENCH_NPZ` | output NPZ path |
| `BENCH_PAR_RUNS`, `BENCH_N_CHAINS_*` | chain count overrides |
| `BENCH_H_START`, `BENCH_H_LO`, `BENCH_TARGET_FACTOR`, `BENCH_ACC_TARGET` | h-search controls |
| `BENCH_NUM_SYSTEMS` | 1 or 2 (adaptive variants) |
| `BENCH_INTEGRATOR` | `bcss2` (default), `verlet`, or `bcss3` |
| `BENCH_USE_X64` | `1` (default, fp64) or `0` (fp32 / GPU) |
| `BENCH_EPS`, `BENCH_STUCK_ABS_EPS` | numerical floors (raise both in fp32) |
| `BENCH_MODELS_PKG` | comma-separated model-package fallback order (e.g. `jax_models_big,jax_models`) |
| `BENCH_NUTS_PRECOND`, `BENCH_NUTS_WARMUP`, `BENCH_NUTS_MAX_DOUBLINGS` | NUTS variant selectors |

### Shared utilities

* **`bench_common.py`** — shared bench infrastructure imported by every
  driver: model loading (`load_model`, `get_model_names`), MAP search
  (`pso_trust_ncg_map`), Hessian preconditioning, sharded mesh helpers,
  ESS / R̂ / bootstrap aggregation (`process_ess`,
  `bootstrap_ess_grad_stats`, `compute_rhat`), NPZ I/O, and timing
  wrappers (`time_call`, `block`).

### Other top-level scripts

#### `plot_12way_paper_figures.py` — Section 7.2 figures and tables

Generates the published-paper figures and summary tables for the 12-way
PosteriorDB comparison: 4 MAKLA-BCSS-2 family samplers + 5 BlackJAX NUTS
variants + 3 CmdStan NUTS variants on 45 models. The grid is laid out
4 rows × 3 columns; each cell is one sampler.

By default the script **reads** archived NPZs from
`paper_results/results_9way/` (BlackJAX) and
`paper_results/results_cmdstan_3way/` (CmdStan) — i.e. the inputs that
produced the published figures. To plot a fresh bench run instead,
either copy the new NPZs into those folders or pass
`--bkj-dir`/`--cs-dir`.

It **writes** to `<repo>/Two_System_Sampler/images/`:

| Output | What it is |
|---|---|
| `12way_min_grad_per_ess.pdf` | 4×3 panel grid of worst-component Grad/ESS vs. dimension (paper's Figure 3) |
| `12way_ess_min_per_sec.pdf`  | 4×3 panel grid of total worst-component ESS/sec vs. dimension (paper's Figure 4) |
| *(stdout)*                   | Mean-error report — coordinatewise posterior-mean disagreement (in units of posterior s.d.) against the 1-sys Adaptive MAKLA-BCSS-2 reference; flags cells above `--mean-err-threshold` |
| *(stdout)*                   | R̂ failure report — per-sampler list of models with `R̂_max > --rhat-threshold` (paper's Table 3) |
| *(stdout)*                   | Geometric-mean report — across-model geomean of Grad/ESS and total ESS/sec, plus median step size h̃ and median per-iteration gradient cost N̄∇ (paper's Table 2) |

```bash
# Regenerate the published figures + tables from archived NPZs:
python plot_12way_paper_figures.py

# Plot a fresh run instead of the archived results:
python plot_12way_paper_figures.py \
    --bkj-dir results_9way --cs-dir results_cmdstan_3way

# Drop the figures into a different folder:
python plot_12way_paper_figures.py --out-dir /tmp/figs

# Loosen the convergence threshold (default 1.01):
python plot_12way_paper_figures.py --rhat-threshold 1.02

# Tighten the mean-accuracy threshold (default 1.0 s.d.):
python plot_12way_paper_figures.py --mean-err-threshold 0.5
```

CLI flags: `--bkj-dir`, `--cs-dir`, `--out-dir`, `--mean-err-threshold`,
`--rhat-threshold`.

#### `bs_nuts.py` — NumPy NUTS for sanity-checking

Standalone NumPy NUTS implementation backed by `bridgestan` for
evaluating the Stan log-density. Used as a sanity-check tool to
disentangle BlackJAX-vs-CmdStan implementation differences from
algorithmic differences. Not invoked by the bench orchestrators — call
its `nuts_sample(...)` API directly from a Python session.

## Targets

* **`jax_models/<name>.py`** — 47 PosteriorDB models in JAX, one Python
  module each. Each module exposes `nlp(x)` (negative log posterior),
  `unconstrained_dim()`, `constrained_dim()`, and constrain/unconstrain
  helpers. Two of the 47 are excluded from the 45-model panel because
  the posterior mode could not be found.
* **`jax_models_big/<name>.py`** — three high-dimensional non-Gaussian
  PosteriorDB models used by `bench_8way_3hard.py` (GLMM1, Mth,
  fims_2pl_irt) plus a handful of large radon variants. The bench
  scripts honour `BENCH_MODELS_PKG=jax_models_big,jax_models` so they
  pick these up automatically.
* **`jax_models_synthetic/<name>.py`** — re-exports of the closed-form
  synthetic targets in `Synthetic/` for the bench loader.
* **`stan_models/<name>.stan`** + `.json` — the matching CmdStan models
  for `bench_cmdstan_3way_45.py`.
* **`Synthetic/banana_gc_d2.py`**, **`Synthetic/student_t_d10.py`** —
  closed-form synthetic targets used by `bench_8way_synthetic.py`. The
  bench loader picks them up via `jax_models_synthetic/`.

## Output

NPZs from each per-sampler bench have one entry per model, with fields
`chosen_h`, `mean_acc`, `ess`, `grad_per_ess`, `rhat`, `mean`, `std`,
`t_*` plus bootstrap SEs. The orchestrators merge NPZs across runs (so
re-running with `BENCH_ONLY=...` doesn't blow away earlier entries), and
the paper's figure script reads from the per-sampler NPZs directly.

By default new bench runs land in:

* `results_8way_synthetic/`  — output of `bench_8way_synthetic.py`
* `results_9way/`            — output of `bench_9way_45.py`
* `results_cmdstan_3way/`    — output of `bench_cmdstan_3way_45.py`
* `results_big/`             — output of `bench_8way_3hard.py` (CPU fp64)
* `results_big_gpu/`         — output of `bench_8way_3hard_float32_gpu.py` (GPU fp32)

The archived NPZs that produced the published figures live in
`paper_results/results_*/`; the plot script reads from there.

## Quick recipes

Run the full PosteriorDB sweep (BlackJAX side, ~hours on CPU):

```bash
python -u bench_9way_45.py 2>&1 | tee results_9way/9way.log
```

Run the CmdStan companion sweep:

```bash
python -u bench_cmdstan_3way_45.py 2>&1 | tee results_cmdstan_3way/3way.log
```

Run the three hard high-D models on CPU fp64:

```bash
python -u bench_8way_3hard.py 2>&1 | tee results_big/8way.log
```

Run the same on GPU fp32:

```bash
python -u bench_8way_3hard_float32_gpu.py 2>&1 | tee results_big_gpu/8way_gpu.log
```

Run the synthetic-target sweep:

```bash
python -u bench_8way_synthetic.py 2>&1 | tee results_8way_synthetic/8way.log
```

Run a single sampler on a single PosteriorDB model:

```bash
BENCH_ONLY=diamonds_diamonds BENCH_NPZ=/tmp/test.npz \
    python -u bench_makla.py
```

Run 1-sys adaptive MAKLA-BCSS-2 on the synthetic banana with the
fixed-acc criterion:

```bash
BENCH_ONLY=synthetic_banana_gc_d2 \
BENCH_NUM_SYSTEMS=1 BENCH_ACC_TARGET=0.8 BENCH_H_START=1.0 \
    python -u bench_3phase_atf.py
```

Regenerate the paper figures from the archived NPZs in `paper_results/`:

```bash
python plot_12way_paper_figures.py
```
