"""8-way orchestrator across the three genuinely-hard non-radon models in
`jax_models_big/`.

Sampler list (8 = 3 MAKLA-family + 5 BlackJAX NUTS):
  MAKLA family (BCSS-2 inner Hamiltonian core; 2 grad evals/integrator step)
    makla            : bench_makla.py    (no in-sampler adaptation)
    1sys             : bench_3phase_atf.py with NUM_SYSTEMS=1
    2sys             : bench_3phase_atf.py with NUM_SYSTEMS=2

  BlackJAX NUTS family (5 variants)
    nuts_hess_da             : Hessian-rescaled lp + dual-averaging step
    nuts_hess_wnd_diag       : Hessian-rescaled lp + window adapt, diag mass
    nuts_hess_wnd_full       : Hessian-rescaled lp + window adapt, full mass
    nuts_van_wnd_diag        : Vanilla lp + window adapt, diag mass
    nuts_van_wnd_full        : Vanilla lp + window adapt, full mass

Model list (3, all picked because they have non-Gaussian likelihoods and
per-group random effects -- no clean analytical marginalization):
  GLMM1     : 235-site Poisson GLMM                                (d=237)
  Mth       : capture-recapture with time + heterogeneity          (d=394)
  2pl_irt   : 2PL Item Response Theory with latent regression      (d=531)

Total: 8 samplers x 3 models = 24 runs.

Settings
--------
The MAKLA / 1sys / 2sys runs use the same adaptation schedule that
worked on the radon n=20 / adapt-5k benchmark:
    BENCH_INTEGRATOR=bcss2
    BENCH_NUM_SYSTEMS={1,2}        (only for 1sys/2sys)
    BENCH_N_CHAINS_ADAPT=20        (only for 1sys/2sys)
    BENCH_ADAPT_TIME=5000          (only for 1sys/2sys)
    BENCH_RESET_TIMES=250,500,...,2500   (10 partial restarts)
    BENCH_BURNIN_TIME=5000
    BENCH_SAMPLE_TIME=30000        (matches the 45-model defaults in
                                    bench_3phase_atf.py / bench_makla.py)

Base MAKLA shares BURNIN/SAMPLE_TIME but skips the adaptation phase
entirely -- the static Hessian-at-MAP preconditioner is used throughout.

NUTS variants use the standard 2000 warmup / 2000 burnin / 8000 sample
iterations (matching `bench_9way_45.py` so per-grad metrics are
apples-to-apples with the existing PosteriorDB tables). All NUTS variants
use the BlackJAX default `max_num_doublings=10` for consistency.

NPZ naming: `bench_<sampler_label>_<model_label>.npz` so the existing
`bench_2sys_GLMM1.npz` / `bench_makla_GLMM1.npz` files (from the now-
archived bench_2sys_3hard.py / bench_makla_3hard.py orchestrators) are
re-used by-name when present and not re-run unless `--force`.

Usage
-----
  # Run all 8 samplers on all 3 models (sequential, ~3-6 hours total):
  ~/venv314/bin/python -u bench_8way_3hard.py

  # Skip samplers we've already run for these models (re-uses NPZ cache):
  ~/venv314/bin/python -u bench_8way_3hard.py --skip-sampler makla 2sys

  # Only run on one model (sample of progress):
  ~/venv314/bin/python -u bench_8way_3hard.py --skip-model Mth 2pl_irt

  # Re-run something even if its NPZ exists:
  ~/venv314/bin/python -u bench_8way_3hard.py --force --skip-sampler 1sys nuts_hess_da nuts_hess_wnd_diag nuts_hess_wnd_full nuts_van_wnd_diag nuts_van_wnd_full

  # Just print summary report (no runs):
  ~/venv314/bin/python -u bench_8way_3hard.py --report-only

Output
------
NPZ + log files in `results_big/` by default:
    bench_<sampler_label>_<model_label>.npz
    <sampler_label>_<model_label>.log
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


REPO    = Path("")
PYTHON  = "python"
DEFAULT_OUT_DIR = REPO / "results_big"


# ---- Settings shared across MAKLA / 1sys / 2sys / NUTS ----

# `BENCH_MODELS_PKG` (comma-separated) tells `bench_common.load_model` to
# try `jax_models_big` first, falling back to the standard `jax_models`
# panel. This lets the regular `bench_makla.py` / `bench_3phase_atf.py` /
# `bench_nuts.py` scripts run the high-d models without needing
# dedicated `_big` wrappers. (PSO + trust-NCG MAP-finding is fast enough
# at d=237-531 (~0.4-2.1s per model) that we don't bother caching.)
HIGHD_BASE_ENV = {
    "BENCH_MODELS_PKG": "jax_models_big,jax_models",
}

ADAPTIVE_ENV = {
    **HIGHD_BASE_ENV,
    "BENCH_INTEGRATOR":     "bcss2",
    "BENCH_N_CHAINS_ADAPT": "20",
    "BENCH_ADAPT_TIME":     "5000",
    "BENCH_RESET_TIMES":    "250,500,750,1000,1250,1500,1750,2000,2250,2500",
    "BENCH_BURNIN_TIME":    "5000",
    "BENCH_SAMPLE_TIME":    "30000",   # match the 45-model bench_3phase_atf.py default
}

MAKLA_ENV = {
    **HIGHD_BASE_ENV,
    "BENCH_INTEGRATOR":  "bcss2",
    "BENCH_BURNIN_TIME": "5000",
    "BENCH_SAMPLE_TIME": "30000",      # match the 45-model bench_makla.py default
}

NUTS_ENV = {
    **HIGHD_BASE_ENV,
    "BENCH_NUM_WARMUP":     "2000",
    "BENCH_NUTS_BURNIN":    "2000",
    "BENCH_NUTS_NUM_SAMPS": "8000",
    # Chunk burn-in (2000) and sample (8000) into 500-iter pieces so the
    # device-side fori_loop releases its transient buffers between chunks.
    # Required for high-dim cells (notably nuts_van_wnd_full × Mth at d=394
    # with a dense 394x394 mass matrix, and any depth-10 / d>=500 NUTS
    # cell) which otherwise OOM on 16 GB RAM. See bench_nuts.py::_chunked_run
    # for semantics; weighted-mean Polyak merging across chunks is
    # bit-equivalent to a single fori_loop call.
    "BENCH_FORILOOP_CHUNK_SIZE": "500",
}


# ---- Sampler launch table ----
# Each entry: (sampler_label, script_basename, env_overrides)
# NPZ filename is computed dynamically per (sampler_label, model_label).
# We call the regular bench_*.py scripts (no _big wrappers); the high-d
# model lookup + cached MAP are handled via HIGHD_BASE_ENV above.
SAMPLERS = [
    # MAKLA family
    ("makla", "bench_makla.py", MAKLA_ENV),
    ("1sys",  "bench_3phase_atf.py", {**ADAPTIVE_ENV, "BENCH_NUM_SYSTEMS": "1"}),
    ("2sys",  "bench_3phase_atf.py", {**ADAPTIVE_ENV, "BENCH_NUM_SYSTEMS": "2"}),
    # BlackJAX NUTS family
    ("nuts_hess_da",       "bench_nuts.py",
     {**NUTS_ENV, "BENCH_NUTS_PRECOND": "hess",    "BENCH_NUTS_WARMUP": "da"}),
    ("nuts_hess_wnd_diag", "bench_nuts.py",
     {**NUTS_ENV, "BENCH_NUTS_PRECOND": "hess",    "BENCH_NUTS_WARMUP": "window_diag"}),
    ("nuts_hess_wnd_full", "bench_nuts.py",
     {**NUTS_ENV, "BENCH_NUTS_PRECOND": "hess",    "BENCH_NUTS_WARMUP": "window_full"}),
    # All NUTS variants use the BlackJAX default `max_num_doublings=10`
    # for consistency with the 45-model panel and the high-dim panel.
    ("nuts_van_wnd_diag",  "bench_nuts.py",
     {**NUTS_ENV, "BENCH_NUTS_PRECOND": "vanilla", "BENCH_NUTS_WARMUP": "window_diag"}),
    ("nuts_van_wnd_full",  "bench_nuts.py",
     {**NUTS_ENV, "BENCH_NUTS_PRECOND": "vanilla", "BENCH_NUTS_WARMUP": "window_full"}),
]


# ---- Model list ----
# (model_label, jax_models_big.<name>)
MODELS = [
    ("GLMM1",   "GLMM_data_GLMM1_model"),
    ("Mth",     "Mth_data_Mth_model"),
    ("2pl_irt", "fims_Aus_Jpn_irt_2pl_latent_reg_irt"),
]


# ---- Per-cell env overrides ----
# Layered ON TOP of the per-sampler env in `SAMPLERS` for that specific
# (sampler, model) pair only. Use sparingly; intended for cases where
# the default sampler config is infeasible on a particular model.
#
# Note: `nuts_hess_da` on `2pl_irt` (d=531) at depth=10 allocates a tree
# buffer of ~1.2 GB ensemble-wide (= 2^10 * 2 * 531 * 8 B per chain * 140
# chains). On 16 GB machines this can trigger macOS jetsam during the
# sample phase. The `BENCH_FORILOOP_CHUNK_SIZE=500` setting in NUTS_ENV
# above releases the tree buffer between 500-iter chunks and is
# expected to keep the run within budget. Re-add a per-cell cap here
# if you observe OOM at depth 10.
PER_CELL_ENV_OVERRIDES = {}


def npz_path_for(out_dir, sampler_label, model_label):
    return out_dir / f"bench_{sampler_label}_{model_label}.npz"


def log_path_for(out_dir, sampler_label, model_label):
    return out_dir / f"{sampler_label}_{model_label}.log"


def run_one(sampler_label, model_label, model_name, script,
             extra_env, npz_path, log_path):
    env = {**os.environ, **extra_env,
           "BENCH_ONLY": model_name,
           "BENCH_NPZ":  str(npz_path)}
    cmd = [PYTHON, "-u", str(REPO / script)]
    print(f"\n[{sampler_label} | {model_label}] launching {' '.join(cmd)}")
    print(f"[{sampler_label} | {model_label}] model = {model_name}")
    print(f"[{sampler_label} | {model_label}] env override: {extra_env}")
    print(f"[{sampler_label} | {model_label}] log -> {log_path}")
    print(f"[{sampler_label} | {model_label}] npz -> {npz_path}")
    t0 = time.perf_counter()
    with open(log_path, "w") as f:
        result = subprocess.run(cmd, cwd=str(REPO), env=env,
                                stdout=f, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"[{sampler_label} | {model_label}] FAILED rc={result.returncode}")
        with open(log_path) as f:
            print(f.read()[-3000:])
        return None
    print(f"[{sampler_label} | {model_label}] DONE in {wall:.1f}s")
    return wall


def report(out_dir):
    sys.path.insert(0, str(REPO))
    from bench_common import load_npz, fmt_metric

    sampler_labels = [s[0] for s in SAMPLERS]
    model_labels   = [m[0] for m in MODELS]

    # Load every available NPZ
    data = {}   # data[(sampler, model)] = fields dict (or None)
    for sampler_label, _, _ in SAMPLERS:
        for model_label, model_name in MODELS:
            npz = npz_path_for(out_dir, sampler_label, model_label)
            if not npz.exists():
                data[(sampler_label, model_label)] = None
                continue
            d = load_npz(str(npz))
            data[(sampler_label, model_label)] = d.get(model_name, {})

    def _fmt(metric, fmt_spec=None, divisor=1.0):
        """Print a per-cell table for `metric`. fmt_spec=None uses the
        smart fmt_metric helper (auto-picks decimals based on magnitude),
        which is appropriate for ESS / grad-per-ESS / throughput; pass an
        explicit spec like '.4f' for fixed-precision metrics like R-hat.
        """
        print(f"\n  {metric}")
        print(f"  {'sampler':<22s}" + "".join(f"{m:>14s}" for m in model_labels))
        print("  " + "-" * (22 + 14 * len(model_labels)))
        for s in sampler_labels:
            row = f"  {s:<22s}"
            for m_label in model_labels:
                f = data[(s, m_label)]
                if f is None:
                    row += f"{'(no npz)':>14s}"
                elif 'error' in f:
                    row += f"{'(ERR)':>14s}"
                elif metric not in f:
                    row += f"{'(no field)':>14s}"
                else:
                    try:
                        v = float(f[metric]) / divisor
                        if fmt_spec is None:
                            row += f"{fmt_metric(v):>14s}"
                        else:
                            row += f"{v:>{14}{fmt_spec}}"
                    except (TypeError, ValueError):
                        row += f"{'(bad val)':>14s}"
            print(row)

    # Direct ESS_min/sec_total (computed inline since not stored as a single
    # field in the npz; equals ess_min * n_chains / t_sample). When the
    # worst-component ess_min is 0 (chain stuck) we report 0 explicitly
    # rather than dropping the cell.
    for key, fields in data.items():
        if fields is None or 'error' in fields:
            continue
        try:
            em  = float(fields.get('ess_min', float('nan')))
            ts  = float(fields.get('t_sample', float('nan')))
            bm  = float(fields.get('boot_ess_min_per_sec', float('nan')))
            bmt = float(fields.get('boot_ess_min_per_sec_total', float('nan')))
            if ts > 0 and bm > 0 and bmt > 0:
                # Recover n_chains from the bootstrap fields' ratio.
                n_chains = bmt / bm
                fields['_direct_ess_min_per_sec_total'] = (
                    max(em, 0.0) * n_chains / ts)
            elif ts > 0 and em >= 0:
                # Fallback when boot fields missing: assume default 140 chains.
                fields['_direct_ess_min_per_sec_total'] = em * 140.0 / ts
        except Exception:
            pass

    print(f"\n{'='*80}")
    print(f"  Summary -- {out_dir}")
    print(f"  (point estimates from all chains; SD via B=200 bootstrap, see _sd cols)")
    print(f"{'='*80}")
    _fmt("grad_per_ess_avg")                          # direct point, smart fmt
    _fmt("grad_per_ess_max")                          # direct point, smart fmt
    _fmt("_direct_ess_min_per_sec_total")             # direct point, smart fmt
    _fmt("rhat_max",                        ".4f")    # fixed precision for R-hat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--skip-sampler", nargs="*", default=[],
                    help="sampler labels to skip across all models")
    ap.add_argument("--skip-model", nargs="*", default=[],
                    help="model labels to skip across all samplers")
    ap.add_argument("--force", action="store_true",
                    help="re-run even if the (sampler, model) NPZ already "
                         "exists (default: skip already-completed runs)")
    ap.add_argument("--report-only", action="store_true",
                    help="don't run anything, just summarise existing NPZs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skip_samplers = set(args.skip_sampler)
    skip_models   = set(args.skip_model)

    if not args.report_only:
        walls = {}
        for model_label, model_name in MODELS:
            if model_label in skip_models:
                print(f"\n[{model_label}] SKIPPED via --skip-model")
                continue
            print(f"\n{'='*70}")
            print(f"  Model: {model_label} ({model_name})")
            print(f"{'='*70}")
            for sampler_label, script, extra_env in SAMPLERS:
                if sampler_label in skip_samplers:
                    print(f"\n[{sampler_label} | {model_label}] SKIPPED via --skip-sampler")
                    continue
                npz = npz_path_for(out_dir, sampler_label, model_label)
                log = log_path_for(out_dir, sampler_label, model_label)
                if npz.exists() and not args.force:
                    print(f"\n[{sampler_label} | {model_label}] CACHE HIT -- "
                          f"NPZ exists at {npz}; skipping (use --force to re-run)")
                    continue
                # Layer per-cell overrides on top of the per-sampler env.
                cell_env = dict(extra_env)
                cell_overrides = PER_CELL_ENV_OVERRIDES.get(
                    (sampler_label, model_label), {})
                if cell_overrides:
                    cell_env.update(cell_overrides)
                walls[(sampler_label, model_label)] = run_one(
                    sampler_label, model_label, model_name,
                    script, cell_env, npz, log)

        print(f"\n{'='*70}\nWall-time per (sampler, model):")
        for (s, m), w in walls.items():
            tag = f"{s} | {m}"
            print(f"  {tag:<35s} {w:.1f}s" if w is not None
                  else f"  {tag:<35s} FAILED")

    report(out_dir)


if __name__ == "__main__":
    main()
