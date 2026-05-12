"""3-variant CmdStan NUTS orchestrator on all 45 PosteriorDB models.

Of the five BlackJAX NUTS variants in `bench_nuts.py`, only THREE are
practically distinct in CmdStan:

  nuts_hess_da       NUTS with FIXED Hessian metric Σ̂; only step size
                     adapts via dual averaging (window=0 keeps the
                     metric frozen, so the Hessian information actually
                     persists into sampling).
  nuts_van_wnd_diag  NUTS with identity initial metric, Stan's standard
                     3-phase window adaptation, diagonal mass.
  nuts_van_wnd_full  NUTS with identity initial metric, Stan's standard
                     3-phase window adaptation, dense mass.

`nuts_hess_wnd_diag` and `nuts_hess_wnd_full` are NOT included here
because CmdStan exposes preconditioning only through the *initial*
mass matrix (`metric_file=...`), and Stan's Phase II window adaptation
COMPLETELY OVERWRITES that initial metric with the chain-estimated
one. With 2000 warmup steps Phase II always converges, so the final
metric depends only on chain samples and the `hess_wnd_*` variants
become statistically indistinguishable from their `van_wnd_*`
counterparts. Verified empirically on arK_arK at 140×2000/8000:

    hess_wnd_full vs van_wnd_full   1,016 K vs 1,210 K ess_min/sec_total
                                    step 0.70 vs 0.69
    hess_wnd_diag vs van_wnd_diag     124 K vs   114 K ess_min/sec_total
                                    step 0.12 vs 0.12

Both within bootstrap SE.

In contrast BlackJAX's `nuts_hess_wnd_*` retains the Hessian information
because the Hessian is folded into the log-posterior coordinate
transform itself (Y = chol_M @ X), not just into the mass matrix --
something CmdStan can't replicate without writing a custom Stan model
per posterior. So those two variants are inherently a JAX-only
experiment.

Each variant runs 140 chains in parallel (`parallel_chains=14` OS
processes at a time), with 2000 warmup + 8000 samples per chain by
default (matching `bench_nuts.py`'s NUTS_BURNIN=2000 / NUTS_NUM_SAMPS=8000).

Outputs (per variant) are saved as NPZ files with the same field schema
as `bench_nuts.py`, so the report function in `bench_9way_45.py` (or
the new plotting script) can read them directly:

  bench_cmdstan_nuts_hess_da.npz
  bench_cmdstan_nuts_van_wnd_diag.npz
  bench_cmdstan_nuts_van_wnd_full.npz

Each NPZ contains, per model:
  d, t_map, t_hess, t_adapt, t_burnin, t_sample, mean_acc,
  ngradtot_per_chain, grads_per_iter,
  ess, grad_per_ess, ess_min, ess_max, ess_avg,
  grad_per_ess_min, grad_per_ess_max, grad_per_ess_avg,
  rhat, rhat_max, rhat_min,
  mean, std,
  boot_grad_per_ess_avg(_sd), boot_grad_per_ess_max(_sd),
  boot_ess_avg_per_sec(_sd), boot_ess_min_per_sec(_sd),
  boot_ess_avg_per_sec_total(_sd), boot_ess_min_per_sec_total(_sd),
  cmdstan_variant, n_div, mean_treedepth.

CLI usage:
  ~/venv314/bin/python bench_cmdstan_3way_45.py
  ~/venv314/bin/python bench_cmdstan_3way_45.py --skip nuts_van_wnd_diag
  ~/venv314/bin/python bench_cmdstan_3way_45.py --models arK_arK arma_arma11
  ~/venv314/bin/python bench_cmdstan_3way_45.py --num-chains 140 --num-warmup 2000 --num-samples 8000

Override via env vars (used inside the per-variant runs):
  BENCH_NUM_CHAINS, BENCH_PARALLEL_CHAINS, BENCH_NUM_WARMUP, BENCH_NUM_SAMPLES,
  BENCH_BOOTSTRAP_B, BENCH_SEED.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import concurrent.futures
from pathlib import Path

import numpy as np


REPO = Path("")
DEFAULT_OUT_DIR = REPO / "results_cmdstan_3way"

sys.path.insert(0, str(REPO))
from bench_common import (
    fmt_metric, bootstrap_ess_grad_stats, compute_rhat, get_model_names,
    process_ess, save_npz,
)
from bs_nuts import (
    load_stan_model, find_map_and_metric, _build_cmdstan_executable,
)


# ---- Defaults --------------------------------------------------------------

NUM_CHAINS      = int(os.environ.get("BENCH_NUM_CHAINS",      140))
PARALLEL_CHAINS = int(os.environ.get("BENCH_PARALLEL_CHAINS",  14))
# Match bench_nuts.py: NUTS_BURNIN=2000, NUTS_NUM_SAMPS=8000.
NUM_WARMUP      = int(os.environ.get("BENCH_NUM_WARMUP",     2000))
NUM_SAMPLES     = int(os.environ.get("BENCH_NUM_SAMPLES",    8000))
BOOTSTRAP_B     = int(os.environ.get("BENCH_BOOTSTRAP_B",     200))
SEED            = int(os.environ.get("BENCH_SEED",             42))
ADAPT_DELTA     = float(os.environ.get("BENCH_ADAPT_DELTA",   0.8))
MAX_DEPTH       = int(os.environ.get("BENCH_MAX_DEPTH",        10))


# ---- 3 NUTS variants -------------------------------------------------------

# Each tuple: (label, display_name, hessian_preconditioning, metric_kind, mass_adapt).
#   metric_kind:  'dense_e' or 'diag_e'
#   mass_adapt:   True -> Stan's default 3-phase adaptation (metric is
#                 RE-ESTIMATED in Phase II from chain variance, so the
#                 initial metric_file is discarded);
#                 False -> only Phase I/III (step size only, metric fixed
#                 at the supplied metric_file -- this is the only setting
#                 in CmdStan that actually preserves the Hessian metric).
VARIANTS = [
    ("nuts_hess_da",      "NUTS Hessian + dual-averaging step (fixed metric)", True,  "dense_e", False),
    ("nuts_van_wnd_diag", "NUTS no preconditioning + window adapt (diag)",     False, "diag_e",  True),
    ("nuts_van_wnd_full", "NUTS no preconditioning + window adapt (full)",     False, "dense_e", True),
]


# ----------------------------------------------------------------------------
# CmdStan launcher
# ----------------------------------------------------------------------------

def _build_init_constrained(bs_model, x_unc):
    """Convert unconstrained MAP -> constrained dict for cmdstan init JSON.
    Translates bridgestan's `name.i` flat-listing into cmdstan's list form."""
    cnames = bs_model.param_names()
    constrained = bs_model.param_constrain(x_unc)
    inits = {}
    for nm, v in zip(cnames, constrained):
        if "." in nm:
            base, *idx = nm.split(".")
            inits.setdefault(base, {})[int(idx[0]) - 1] = float(v)
        else:
            inits[nm] = float(v)
    inits = {k: ([v[i] for i in sorted(v)] if isinstance(v, dict) else v)
             for k, v in inits.items()}
    return inits


def _run_cmdstan_chain(args):
    chain_id, cmd, csv_path = args
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # Surface a useful tail of stderr/stdout so we don't lose the
        # cmdstan error message inside ThreadPoolExecutor.
        tail = (res.stderr or res.stdout or "").strip()[-400:]
        raise RuntimeError(
            f"cmdstan chain {chain_id} failed (rc={res.returncode}): {tail}")
    return chain_id, csv_path


def cmdstan_sample(model_name, *, num_chains, parallel_chains,
                    num_warmup, num_samples,
                    metric_kind, inv_metric, init_constrained,
                    mass_adapt, seed, max_depth, adapt_delta,
                    out_subdir):
    """Launch `num_chains` cmdstan subprocesses in parallel.

    Args:
      metric_kind:      'dense_e' or 'diag_e'
      inv_metric:       np.ndarray for the metric file, or None (Stan default
                        = identity metric).
      init_constrained: dict of CONSTRAINED parameters for init JSON, or None
                        (Stan's default `init=2`, i.e. uniform on [-2, 2]).
      mass_adapt:       if False, set window=0 so no Phase II metric adaptation
                        (only step-size adaptation in init_buffer + term_buffer).
    """
    exe, data_path = _build_cmdstan_executable(model_name)
    out_dir = Path(f"/tmp/bench_cmdstan_3way_45/{out_subdir}/{model_name}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # Write metric / init JSONs inside out_dir AFTER the rmtree, otherwise
    # the cleanup above wipes them out before cmdstan starts.
    metric_path = None
    if inv_metric is not None:
        metric_path = out_dir / "metric.json"
        metric_path.write_text(json.dumps(
            {"inv_metric": np.asarray(inv_metric).tolist()}))
    init_path = None
    if init_constrained is not None:
        init_path = out_dir / "init.json"
        init_path.write_text(json.dumps(init_constrained))

    def build_args(chain_id):
        csv = out_dir / f"chain_{chain_id}.csv"
        cmd = [str(exe), f"id={chain_id}",
               "sample", f"num_samples={num_samples}",
               f"num_warmup={num_warmup}", "save_warmup=0",
               "adapt", "engaged=1", f"delta={adapt_delta}"]
        if not mass_adapt:
            # window=0 -> no Phase II metric adaptation. The whole warmup
            # is the term_buffer phase, which runs DUAL AVERAGING on the
            # step size with the user-supplied (frozen) metric.
            #
            # init_buffer is a NO-adaptation burn-in in Stan -- contrary
            # to its name it does NOT adapt step size, so we set it to 0.
            # The pathological combo `term_buffer=0,window=0` and
            # `term_buffer=1,window=0` either skip DA entirely or hit a
            # degenerate metric-estimate code path; `term_buffer=N,window=0`
            # is the only setting that mirrors BlackJAX's `tune_step_size`.
            cmd += ["init_buffer=0", f"term_buffer={num_warmup}", "window=0"]
        # else: Stan's default 3-phase warmup (init_buffer=75, term_buffer=50,
        # window=25, doubling) adapts both step and metric.
        cmd += ["algorithm=hmc", "engine=nuts", f"max_depth={max_depth}",
                f"metric={metric_kind}"]
        if metric_path is not None:
            cmd += [f"metric_file={metric_path}"]
        cmd += ["data", f"file={data_path}"]
        if init_path is not None:
            cmd += [f"init={init_path}"]
        cmd += ["random", f"seed={seed + chain_id}",
                "output", f"file={csv}", "refresh=0"]
        return cmd, csv

    t0 = time.perf_counter()
    csv_paths = [None] * num_chains
    work = [(i, *build_args(i)) for i in range(1, num_chains + 1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_chains) as ex:
        for cid, csv in ex.map(_run_cmdstan_chain, work):
            csv_paths[cid - 1] = csv
    t_total_wall = time.perf_counter() - t0

    # Parse per-chain "Elapsed Time: X (Warm-up) / Y (Sampling)" footer.
    warm_times, samp_times, final_steps = [], [], []
    for csv in csv_paths:
        with open(csv) as f:
            lines = list(f)
        for i, line in enumerate(lines):
            if "# Step size = " in line:
                final_steps.append(float(line.split("=")[-1]))
            elif "Elapsed Time" in line:
                warm_times.append(float(line.split()[-3]))
                samp_times.append(float(lines[i + 1].split()[1]))
                break

    # Wall-clock per worker = sum-of-per-chain-times for chains assigned to
    # that worker. With ThreadPoolExecutor(max_workers=parallel_chains) and
    # uniform per-chain timings, each worker handles n_chains/parallel_chains
    # chains. The user-wait sample-phase wall is therefore approximately
    # sum(samp_times) / parallel_chains -- NOT the per-chain max.
    #
    # The previous reporting (t_sample_max as t_sample) was wrong by a
    # factor of n_chains/parallel_chains and inflated all CmdStan throughput
    # numbers by 10x at our default 140 chains / 14-way parallelism.
    n_workers = max(1, parallel_chains)
    t_warmup_wall = float(np.sum(warm_times) / n_workers) if warm_times else float("nan")
    t_sample_wall = float(np.sum(samp_times) / n_workers) if samp_times else float("nan")
    return dict(
        csv_paths=csv_paths,
        t_total_wall=t_total_wall,
        # NEW: wall-clock estimates (the time the user actually waits).
        t_warmup_wall=t_warmup_wall,
        t_sample_wall=t_sample_wall,
        # Kept for completeness but should NOT be used as denominators for
        # ess/sec computations.
        t_warmup_max=float(np.max(warm_times)) if warm_times else float("nan"),
        t_sample_max=float(np.max(samp_times)) if samp_times else float("nan"),
        t_warmup_mean=float(np.mean(warm_times)) if warm_times else float("nan"),
        t_sample_mean=float(np.mean(samp_times)) if samp_times else float("nan"),
        median_step=float(np.median(final_steps)) if final_steps else float("nan"),
    )


def parse_chains(csv_paths, target_params):
    """Read every chain's CSV, return per-chain means/sqmeans for the named
    parameters plus diagnostics (n_leapfrog, divergent, treedepth)."""
    chain_means, chain_sqmeans = [], []
    n_lf_total = 0
    n_div_total = 0
    td_sum = 0.0
    td_count = 0
    n_draws = None
    matched = None
    accept_sum = 0.0
    accept_count = 0
    for csv in csv_paths:
        rows = []
        hdr = None
        with open(csv) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                if hdr is None:
                    hdr = line.strip().split(",")
                    continue
                rows.append(line.strip().split(","))
        arr = np.array([[float(c) for c in r] for r in rows])
        hi = {h: i for i, h in enumerate(hdr)}
        if matched is None:
            matched = [p for p in target_params if p in hi]
            n_draws = arr.shape[0]
        idx = [hi[p] for p in matched]
        param_arr = arr[:, idx]
        chain_means.append(param_arr.mean(axis=0))
        chain_sqmeans.append((param_arr ** 2).mean(axis=0))
        n_lf_total += int(arr[:, hi["n_leapfrog__"]].sum())
        n_div_total += int(arr[:, hi["divergent__"]].sum())
        td_sum += float(arr[:, hi["treedepth__"]].sum())
        td_count += arr.shape[0]
        if "accept_stat__" in hi:
            accept_sum += float(arr[:, hi["accept_stat__"]].sum())
            accept_count += arr.shape[0]
    means = np.stack(chain_means, axis=0)
    sqmeans = np.stack(chain_sqmeans, axis=0)
    return dict(
        means=means, sqmeans=sqmeans,
        n_leapfrog_total=n_lf_total,
        n_divergent_total=n_div_total,
        mean_treedepth=td_sum / td_count if td_count else float("nan"),
        n_draws_per_chain=n_draws,
        param_names=matched,
        mean_accept=accept_sum / accept_count if accept_count else float("nan"),
    )


# ----------------------------------------------------------------------------
# Per-variant per-model runner
# ----------------------------------------------------------------------------

def run_one(model_name, variant):
    label, display, use_hess, metric_kind, mass_adapt = variant
    print(f"\n--- {model_name}  /  variant: {label}  ({display}) ---", flush=True)
    fields = {}
    try:
        # 1) bridgestan compile + load
        t0 = time.perf_counter()
        bs = load_stan_model(model_name)
        d = bs.param_unc_num()
        fields["d"] = d
        fields["t_compile"] = time.perf_counter() - t0
        fields["t_map"] = 0.0
        fields["t_hess"] = 0.0

        # 2) MAP + Hessian (only needed for hess variants AND for chain init).
        t0 = time.perf_counter()
        info = find_map_and_metric(bs)
        fields["t_map"] = time.perf_counter() - t0
        Sigma = info["Sigma"]                                       # (d, d)
        # Same-thing-different-name to match BlackJAX bench schema.
        fields["map_fun"] = float(-info["log_p_at_map"])

        # Init JSON: every variant inits chains at the MAP (matches BlackJAX
        # behaviour, where vanilla NUTS also starts at MAP).
        init_constrained = _build_init_constrained(bs, info["x_map"])

        # Pick the metric the variant wants Stan to start from (None -> identity).
        if use_hess:
            inv_metric = (np.diag(Sigma) if metric_kind == "diag_e"
                          else np.asarray(Sigma))
        else:
            inv_metric = None

        # 3) Run cmdstan in parallel.
        res = cmdstan_sample(
            model_name,
            num_chains=NUM_CHAINS, parallel_chains=PARALLEL_CHAINS,
            num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES,
            metric_kind=metric_kind,
            inv_metric=inv_metric,
            init_constrained=init_constrained,
            mass_adapt=mass_adapt,
            seed=SEED, max_depth=MAX_DEPTH, adapt_delta=ADAPT_DELTA,
            out_subdir=label,
        )
        # Use wall-clock estimates (sum-of-per-chain-times / parallel_chains),
        # NOT the per-chain max -- the latter is independent of n_chains and
        # inflates ess/sec by n_chains/parallel_chains. Keep _max under
        # different field names for diagnostics.
        fields["t_burnin"]            = res["t_warmup_wall"]
        fields["t_adapt"]             = res["t_warmup_wall"]
        fields["t_sample"]            = res["t_sample_wall"]
        fields["t_total_wall"]        = res["t_total_wall"]
        fields["t_warmup_max_chain"]  = res["t_warmup_max"]
        fields["t_sample_max_chain"]  = res["t_sample_max"]
        fields["tuned_step_size"]     = res["median_step"]

        # 5) Parse per-chain CSVs -> means, sqmeans, diagnostics.
        diag = parse_chains(res["csv_paths"], target_params=bs.param_names())
        means   = diag["means"]
        sqmeans = diag["sqmeans"]
        nD = diag["n_draws_per_chain"]
        ngrad_per_chain = float(diag["n_leapfrog_total"]) / NUM_CHAINS
        fields["ngradtot_per_chain"] = ngrad_per_chain
        fields["grads_per_iter"]     = ngrad_per_chain / nD
        fields["mean_acc"]           = diag["mean_accept"]
        fields["n_div"]              = diag["n_divergent_total"]
        fields["mean_treedepth"]     = diag["mean_treedepth"]
        fields["constrained_dim"]    = means.shape[1]

        # 6) ESS + grad/ESS (same path as bench_nuts).
        ess, gpe = process_ess(means, sqmeans, NUM_CHAINS, ngrad_per_chain)
        ess = np.asarray(ess); gpe = np.asarray(gpe)

        # 7) Pooled posterior mean / std.
        pooled_mean = means.mean(axis=0)
        pooled_var  = sqmeans.mean(axis=0) - pooled_mean ** 2
        pooled_std  = np.sqrt(np.maximum(pooled_var, 0.0))

        # 8) Classical Gelman-Rubin R-hat.
        rhat = compute_rhat(means, sqmeans, nD)

        fields["mean"]             = pooled_mean.astype(np.float64)
        fields["std"]              = pooled_std.astype(np.float64)
        fields["ess"]              = ess.astype(np.float64)
        fields["grad_per_ess"]     = gpe.astype(np.float64)
        fields["ess_min"]          = float(np.min(ess))
        fields["ess_max"]          = float(np.max(ess))
        fields["ess_avg"]          = float(np.mean(ess))
        fields["grad_per_ess_min"] = float(np.min(gpe))
        fields["grad_per_ess_max"] = float(np.max(gpe))
        fields["grad_per_ess_avg"] = float(np.mean(gpe))
        fields["rhat"]             = rhat.astype(np.float64)
        fields["rhat_max"]         = float(np.max(rhat))
        fields["rhat_min"]         = float(np.min(rhat))

        # 9) Bootstrap SE (chain resampling) -- same helper as bench_nuts.
        boot = bootstrap_ess_grad_stats(
            means, sqmeans, NUM_CHAINS, ngrad_per_chain,
            t_sample=fields["t_sample"], B=BOOTSTRAP_B, seed=0)
        fields.update({f"boot_{k}": v for k, v in boot.items()})
        # Total-throughput variants (multiply per-chain rate by chain count).
        fields["boot_ess_avg_per_sec_total"]    = boot["ess_avg_per_sec"]    * NUM_CHAINS
        fields["boot_ess_avg_per_sec_total_sd"] = boot["ess_avg_per_sec_sd"] * NUM_CHAINS
        fields["boot_ess_min_per_sec_total"]    = boot["ess_min_per_sec"]    * NUM_CHAINS
        fields["boot_ess_min_per_sec_total_sd"] = boot["ess_min_per_sec_sd"] * NUM_CHAINS

        fields["cmdstan_variant"] = label

        print(f"  d={d}  step={fields['tuned_step_size']:.4f}  "
              f"grads/iter={fields['grads_per_iter']:.2f}  "
              f"div={diag['n_divergent_total']}  td={diag['mean_treedepth']:.2f}  "
              f"t_warmup_wall={res['t_warmup_wall']:.1f}s  "
              f"t_sample_wall={res['t_sample_wall']:.1f}s  "
              f"(per-chain max: warm={res['t_warmup_max']:.1f}s, smp={res['t_sample_max']:.1f}s)")
        print(f"  ess(avg/worst) = {fmt_metric(fields['ess_avg'])} / {fmt_metric(fields['ess_min'])}")
        print(f"  g/ess_avg = {fmt_metric(boot['grad_per_ess_avg'])} ± {fmt_metric(boot['grad_per_ess_avg_sd'])}     "
              f"g/ess_worst = {fmt_metric(boot['grad_per_ess_max'])} ± {fmt_metric(boot['grad_per_ess_max_sd'])}")
        print(f"  ess_avg/sec (total) = {fmt_metric(fields['boot_ess_avg_per_sec_total'])} ± "
              f"{fmt_metric(fields['boot_ess_avg_per_sec_total_sd'])}     "
              f"ess_worst/sec (total) = {fmt_metric(fields['boot_ess_min_per_sec_total'])} ± "
              f"{fmt_metric(fields['boot_ess_min_per_sec_total_sd'])}")
        print(f"  R-hat(min/max) = {fields['rhat_min']:.4f} / {fields['rhat_max']:.4f}")
    except Exception as e:
        print(f"  FAILED: {repr(e)[:200]}")
        import traceback; traceback.print_exc()
        fields["error"] = repr(e)[:300]
    return fields


# ----------------------------------------------------------------------------
# Top-level orchestration
# ----------------------------------------------------------------------------

def npz_basename(label):
    return f"bench_cmdstan_{label}.npz"


def run_variant_across_models(variant, models, out_dir):
    """Run one variant across all models and save a single NPZ."""
    label, display, *_ = variant
    print(f"\n{'='*78}\n  Variant: {label}  ({display})\n{'='*78}")
    per_model = {}
    for m in models:
        per_model[m] = run_one(m, variant)
        # incremental save -- so a partial run leaves a usable NPZ
        save_npz(str(out_dir / npz_basename(label)), per_model)
    return per_model


def main():
    # `global` must come before any *use* of the names below, because Python
    # binds variable scope at compile time on the basis of any assignment in
    # the function body.
    global NUM_CHAINS, PARALLEL_CHAINS, NUM_WARMUP, NUM_SAMPLES
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                    help="folder for per-variant NPZ files (default: <repo>/results_cmdstan_3way)")
    ap.add_argument("--variants", nargs="*", default=None,
                    help=f"variants to run (default: all 3). Choices: "
                         f"{[v[0] for v in VARIANTS]}")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="variants to skip")
    ap.add_argument("--models", nargs="*", default=None,
                    help="models to run (default: all 45)")
    ap.add_argument("--num-chains", type=int, default=NUM_CHAINS)
    ap.add_argument("--parallel-chains", type=int, default=PARALLEL_CHAINS)
    ap.add_argument("--num-warmup", type=int, default=NUM_WARMUP)
    ap.add_argument("--num-samples", type=int, default=NUM_SAMPLES)
    args = ap.parse_args()

    # Apply CLI overrides as module globals so run_one / cmdstan_sample see them.
    NUM_CHAINS      = args.num_chains
    PARALLEL_CHAINS = args.parallel_chains
    NUM_WARMUP      = args.num_warmup
    NUM_SAMPLES     = args.num_samples

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_models = sorted(get_model_names())
    models = args.models if args.models else all_models
    skip = set(args.skip)
    variants = ([v for v in VARIANTS if v[0] in args.variants] if args.variants
                else VARIANTS)
    variants = [v for v in variants if v[0] not in skip]

    print(f"Running {len(variants)} variants on {len(models)} models")
    print(f"  num_chains={NUM_CHAINS}  parallel_chains={PARALLEL_CHAINS}  "
          f"num_warmup={NUM_WARMUP}  num_samples={NUM_SAMPLES}")
    print(f"  out_dir = {out_dir}")

    walls = {}
    for variant in variants:
        t0 = time.perf_counter()
        try:
            run_variant_across_models(variant, models, out_dir)
            walls[variant[0]] = time.perf_counter() - t0
        except KeyboardInterrupt:
            print("\nInterrupted -- partial NPZ saved.")
            sys.exit(1)
        except Exception as e:
            print(f"  Variant {variant[0]} failed: {e}")

    print(f"\n{'='*60}\nWall time per variant:")
    for label, w in walls.items():
        print(f"  {label:24s} {w:.1f}s")


if __name__ == "__main__":
    main()
