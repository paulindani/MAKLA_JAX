"""9-way orchestrator: run 4 MAKLA-family + 5 NUTS-family samplers on all 45
PosteriorDB models, sequentially, and save per-sampler NPZ files.

Sampler list (9):
  MAKLA-family (all use the BCSS-2 inner Hamiltonian core by default,
  Blanes-Casas-Sanz-Serna 2014 -- 2 grad evals per integrator step. Set
  `--makla-integrator verlet` (or `bcss3`) to flip the integrator on all
  four MAKLA samplers at once.)
    makla            : bench_makla.py
    3atf_1sys        : bench_3phase_atf.py with NUM_SYSTEMS=1
    3atf_2sys        : bench_3phase_atf.py with NUM_SYSTEMS=2
    coupled_makla    : bench_coupled_makla.py

  NUTS-family
    nuts_hess_da             : Hessian-rescaled lp + dual-averaging step (identity mass)
    nuts_hess_wnd_diag       : Hessian-rescaled lp + window_adaptation, diag mass
    nuts_hess_wnd_full       : Hessian-rescaled lp + window_adaptation, full mass
    nuts_van_wnd_diag        : Vanilla lp + window_adaptation, diag mass
    nuts_van_wnd_full        : Vanilla lp + window_adaptation, full mass

Sequential execution (one sampler finishes before the next starts) is intentional
-- timing measurements would otherwise be polluted by device contention.

Usage:
  ~/venv314/bin/python bench_9way_45.py
  ~/venv314/bin/python bench_9way_45.py --out-dir /custom/path
  ~/venv314/bin/python bench_9way_45.py --skip nuts_van_wnd_diag coupled_makla
  ~/venv314/bin/python bench_9way_45.py --makla-integrator verlet
  ~/venv314/bin/python bench_9way_45.py --report-only

By default, NPZ + log files are written to <repo>/results_9way/, the same
directory read by `plot_12way_paper_figures.py` (12-way = these 9 +
3 CmdStan NUTS variants in `results_cmdstan_3way/`).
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
DEFAULT_OUT_DIR = REPO / "results_9way"


# Sampler launch table -- (label, script, npz basename, extra env vars).
#
# NOTE on chain initialisation: BlackJAX NUTS variants now use INIT_NOISE=0
# (start all 140 chains at the exact MAP) and NUM_WARMUP=2000 dual-averaging
# iterations -- both matching `bench_cmdstan_3way_45.py`'s defaults so the
# JAX-vs-CmdStan NUTS comparison is apples-to-apples. The previous defaults
# (INIT_NOISE=1.0, NUM_WARMUP=1000) catastrophically penalised BlackJAX NUTS
# on funnel-shaped posteriors (eight_schools_noncentered, gp_pois_regr) by
# scattering chains into different funnel arms before the limited DA had
# time to converge -- producing R-hat=20 and ess_min=1 on chains that were
# otherwise running fine, simply because chain means disagreed.
#
# These defaults are set in bench_nuts.py itself; we don't override them
# in `extra_env` here. (To restore the old 1-stdev init noise for
# diagnostic purposes, set BENCH_INIT_NOISE=1.0 and BENCH_NUM_WARMUP=1000.)
#
# NOTE on MAKLA family inner-integrator: all 4 MAKLA variants now default to
# the BCSS-2 inner Hamiltonian core (Blanes-Casas-Sanz-Serna 2014 2-stage HMC
# ME, 2 grad evals/step). The bench scripts read `BENCH_INTEGRATOR` (default
# `bcss2` -- see source/Samplers/JaxCodes/_bab_core.DEFAULT_INTEGRATOR) and
# scale `ngradtot_per_chain` by the per-step grad cost so g/ESS is correct
# regardless of integrator choice. We pin `BENCH_INTEGRATOR` here for each
# MAKLA entry so the orchestrator is defensive against shell env-var leaks;
# the `--makla-integrator` CLI flag overrides this for all 4 in one call.
# MAKLA chains keep INIT_NOISE=1.0 from their own bench files (MAKLA is
# robust to init perturbation).
SAMPLERS = [
    # --- MAKLA family (BCSS-2 inner core by default) ---
    ("makla",              "bench_makla.py",         "bench_makla.npz",              {"BENCH_INTEGRATOR": "bcss2"}),
    # 3atf_*: single-shard adaptation (the bench's default; the sharded
    # variant lives in ____old/sharded_adaptation/ for reference).
    # BENCH_TARGET_FACTOR / BENCH_REFINE_TARGET_FACTOR are left at their
    # defaults of 16, so acc target = 1 - h/16 everywhere.
    # 1-sys / 2-sys adaptive MAKLA: 5000 dt of adaptation (vs the 2000
    # default in bench_3phase_atf.py) with 10 partial restarts evenly
    # spaced at 250-dt intervals through the first half of adapt
    # (last restart at 0.5 * ADAPT_TIME = 2500, matching the paper's
    # "no restarts in last half" rule). The longer adapt schedule was
    # found necessary on stiff models (one_comp_mm_elim_abs) -- under
    # the 2000-dt default + bootstrap-init the chains weren't well
    # mixed at adapt-end and refine seeded from a partial-typical-set,
    # producing R-hat > 1.01 and 3-4x worse g/ESS_worst than under the
    # 5000-dt schedule. See `bench_2sys_one_comp_5kadapt_30ksamp.npz`
    # for the controlled comparison.
    ("3atf_1sys",          "bench_3phase_atf.py",    "bench_3atf_1sys.npz",          {"BENCH_NUM_SYSTEMS": "1", "BENCH_INTEGRATOR": "bcss2", "BENCH_ADAPT_TIME": "5000", "BENCH_RESET_TIMES": "250,500,750,1000,1250,1500,1750,2000,2250,2500"}),
    ("3atf_2sys",          "bench_3phase_atf.py",    "bench_3atf_2sys.npz",          {"BENCH_NUM_SYSTEMS": "2", "BENCH_INTEGRATOR": "bcss2", "BENCH_ADAPT_TIME": "5000", "BENCH_RESET_TIMES": "250,500,750,1000,1250,1500,1750,2000,2250,2500"}),
    ("coupled_makla",      "bench_coupled_makla.py", "bench_coupled_makla.npz",      {"BENCH_INTEGRATOR": "bcss2"}),
    # --- NUTS family (5 variants) ---
    ("nuts_hess_da",       "bench_nuts.py",          "bench_nuts_hess_da.npz",       {"BENCH_NUTS_PRECOND": "hess",    "BENCH_NUTS_WARMUP": "da"}),
    ("nuts_hess_wnd_diag", "bench_nuts.py",          "bench_nuts_hess_wnd_diag.npz", {"BENCH_NUTS_PRECOND": "hess",    "BENCH_NUTS_WARMUP": "window_diag"}),
    ("nuts_hess_wnd_full", "bench_nuts.py",          "bench_nuts_hess_wnd_full.npz", {"BENCH_NUTS_PRECOND": "hess",    "BENCH_NUTS_WARMUP": "window_full"}),
    # All NUTS variants use the BlackJAX default `max_num_doublings=10`
    # (= up to 1024 leapfrog steps per iter) for consistency across the
    # panel. On poorly-conditioned vanilla cells this can stall warmup
    # for many minutes; previously these two were capped at 7 but we
    # standardised on 10 to keep the comparison apples-to-apples.
    ("nuts_van_wnd_diag",  "bench_nuts.py",          "bench_nuts_van_wnd_diag.npz",  {"BENCH_NUTS_PRECOND": "vanilla", "BENCH_NUTS_WARMUP": "window_diag"}),
    ("nuts_van_wnd_full",  "bench_nuts.py",          "bench_nuts_van_wnd_full.npz",  {"BENCH_NUTS_PRECOND": "vanilla", "BENCH_NUTS_WARMUP": "window_full"}),
]


def run_one(label, script, npz_path, log_path, extra_env):
    env = {**os.environ, **extra_env, "BENCH_NPZ": str(npz_path)}
    cmd = [PYTHON, str(REPO / script)]
    print(f"\n[{label}] launching {' '.join(cmd)}")
    if extra_env:
        print(f"[{label}] env: {extra_env}")
    print(f"[{label}] log -> {log_path}")
    print(f"[{label}] npz -> {npz_path}")
    t0 = time.perf_counter()
    with open(log_path, "w") as f:
        result = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=f, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"[{label}] FAILED with rc={result.returncode}")
        with open(log_path) as f:
            print(f.read()[-3000:])
        return None
    print(f"[{label}] DONE in {wall:.1f}s")
    return wall


def report(out_dir):
    sys.path.insert(0, str(REPO))
    from bench_common import load_npz, fmt_metric

    per_sampler = {}
    for label, _, npz_basename, _ in SAMPLERS:
        npz = out_dir / npz_basename
        if not npz.exists():
            print(f"  (missing) {npz}")
            continue
        per_sampler[label] = load_npz(str(npz))

    if not per_sampler:
        print("No NPZs found to report.")
        return

    all_models = sorted(set().union(*(set(d.keys()) for d in per_sampler.values())))
    sampler_labels = list(per_sampler.keys())

    def _print_table(title, field_pt, field_sd, fmt_pt, fmt_sd, lower_is_better):
        col_w = 22
        total_w = 45 + col_w * len(sampler_labels) + 6
        print(f"\n{'='*total_w}")
        print(f"  {title}")
        print(f"{'='*total_w}")
        hdr = f"  {'model':40s} {'d':>3s}  | "
        for s in sampler_labels:
            hdr += f"{s:>{col_w}s} | "
        print(hdr)
        print("  " + "-" * (45 + (col_w + 3) * len(sampler_labels)))

        log_geos = {s: [] for s in sampler_labels}
        for m in all_models:
            d_val = 0
            for s in sampler_labels:
                f = per_sampler[s].get(m, {})
                if 'd' in f:
                    d_val = int(float(f['d'])); break
            row = f"  {m:40s} {d_val:>3d}  | "
            for s in sampler_labels:
                f = per_sampler[s].get(m, {})
                if 'error' in f:
                    row += f"{'  ERR':>{col_w}s} | "
                elif field_pt in f:
                    v  = float(f[field_pt])
                    sd = float(f[field_sd])
                    # Smart magnitude-aware format so sub-1 ESS/sec values
                    # don't print as 0 and stuck-chain inf renders cleanly.
                    cell = f"{fmt_metric(v):>{fmt_pt[0]}s} ± {fmt_metric(sd):>{fmt_sd[0]}s}  | "
                    row += cell
                    if v > 0 and np.isfinite(v):
                        log_geos[s].append(np.log(v))
                else:
                    row += f"{'  --':>{col_w}s} | "
            print(row)

        print()
        verb = "(lower is better)" if lower_is_better else "(higher is better)"
        print(f"  Geometric mean across models {verb}:")
        for s in sampler_labels:
            if log_geos[s]:
                gm = float(np.exp(np.mean(log_geos[s])))
                print(f"    {s:22s} {fmt_metric(gm):>12s}   (n={len(log_geos[s])})")

    # Compute the direct ESS_min/sec_total point estimate inline (the npz
    # only stores the per-chain `ess_min` directly; total/sec is built by
    # ess_min * n_chains / t_sample, with n_chains recovered exactly from
    # the bootstrap-mean ratio so this works for both 140-chain MAKLA and
    # Coupled MAKLA's 14*8d ensembles).
    for sl in sampler_labels:
        for m in all_models:
            f = per_sampler[sl].get(m, {})
            if not f or 'error' in f:
                continue
            try:
                em  = float(f.get('ess_min', float('nan')))
                ts  = float(f.get('t_sample', float('nan')))
                bm  = float(f.get('boot_ess_min_per_sec', float('nan')))
                bmt = float(f.get('boot_ess_min_per_sec_total', float('nan')))
                if em > 0 and ts > 0 and bm > 0 and bmt > 0:
                    f['_direct_ess_min_per_sec_total'] = em * (bmt / bm) / ts
            except Exception:
                pass

    # Tables now show DIRECT POINT ESTIMATES (computed once on all chains)
    # for the central value, with bootstrap SDs from B=200 chain-resamples
    # for the +/- column.
    _print_table(
        "g/ess_worst (lower is better) -- algorithmic efficiency per gradient call",
        "grad_per_ess_max", "boot_grad_per_ess_max_sd",
        (10, ".2f"), (6, ".2f"), lower_is_better=True)

    _print_table(
        "TOTAL ess_worst/sec (higher is better) -- wall-clock throughput across all chains",
        "_direct_ess_min_per_sec_total", "boot_ess_min_per_sec_total_sd",
        (12, ".0f"), (5, ".0f"), lower_is_better=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--makla-integrator", default=None,
                    choices=["verlet", "bcss2", "bcss3"],
                    help="Override BENCH_INTEGRATOR for the 4 MAKLA samplers "
                         "(verlet | bcss2 | bcss3). Default: each driver's "
                         "configured default (bcss2). Doesn't affect NUTS.")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="sampler labels to skip (e.g. --skip nuts_van_wnd_diag coupled_makla)")
    ap.add_argument("--report-only", action="store_true",
                    help="don't run anything, just summarise existing NPZs in --out-dir")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = set(args.skip)

    # MAKLA-only label set, used to scope the --makla-integrator override.
    makla_labels = {"makla", "3atf_1sys", "3atf_2sys", "coupled_makla"}

    walls = {}
    if not args.report_only:
        for label, script, npz_basename, extra_env in SAMPLERS:
            if label in skip:
                print(f"\n[{label}] SKIPPED via --skip")
                continue
            run_env = dict(extra_env)
            if args.makla_integrator is not None and label in makla_labels:
                run_env["BENCH_INTEGRATOR"] = args.makla_integrator
            walls[label] = run_one(
                label, script,
                out_dir / npz_basename,
                out_dir / f"{label}.log",
                run_env)

        print(f"\n{'='*70}\nWall-time per sampler:")
        for label, w in walls.items():
            print(f"  {label:22s} {w:.1f}s" if w is not None else f"  {label:22s} FAILED")

    report(out_dir)


if __name__ == "__main__":
    main()
