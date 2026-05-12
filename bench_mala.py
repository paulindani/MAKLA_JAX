"""Benchmark BASIC MALA on all 45 models with phase-precise timing.

This file mirrors `bench_makla.py` for direct head-to-head comparison
between basic MAKLA (kinetic Langevin) and basic MALA (overdamped
Langevin). Same Hessian-preconditioned coordinates, same h-adaptation,
same diffusion-time semantics, same 140-chain × 14-shard parallelism.

Pipeline per model:
  PSO + trust-ncg MAP ─► Hessian eigendecomposition (rescaled coords) ─►
  step-size adaptation (h shrinks 0.8x until acc >= 1 - h/16) ─►
  burnin (mala_jaxrun)  ─► sampling (mala_jaxrun)

Differences from bench_makla.py:
  * Uses `init_mala` / `mala_jaxrun` from `source.Samplers.MALA`.
  * No OU friction (γ) -- MALA has no momentum.
  * No leapfrog steps -- MALA does one Langevin step per iter.
  * Per-step h jitter retained (matches MAKLA's 0.75/0.25 keep/shrink mixture).

All per-model results (timings, hyperparams, ESS, posterior means/stds)
are saved into a single `bench_mala.npz`.
"""

import os
import time

# Import bench_common FIRST -- it sets XLA_FLAGS before jax import, which is
# required for multi-device CPU shard_map to work.
from bench_common import (
    fmt_metric, block, bootstrap_ess_grad_stats, compute_rhat, constrained_dim,
    flatten_constrained, get_chain_mesh, get_model_names, hessian_precondition,
    load_model, make_rescaled, process_ess, pso_trust_ncg_map, save_npz,
    shard_chain_axis, time_call,
)

import jax
USE_X64 = int(os.environ.get("USE_X64", 1))
jax.config.update("jax_enable_x64", bool(USE_X64))

import jax.numpy as jnp
import numpy as np
from jax import random

from source.Samplers import init_mala, mala_jaxrun


# -- hyperparameters (match bench_makla.py for direct comparability).
PAR_RUNS       = int(os.environ.get("BENCH_PAR_RUNS", 140))
SAMPLE_TIME    = float(os.environ.get("BENCH_SAMPLE_TIME", 30000))
BURNIN_TIME    = float(os.environ.get("BENCH_BURNIN_TIME",  5000))
SKIP_ODE       = int(os.environ.get("BENCH_SKIP_ODE", 0))
INIT_NOISE     = 1.0       # stddev of chain init blob around y0 (rescaled coords)
EPS_REG        = float(os.environ.get("BENCH_EPS", 1e-4))

# Build the chain-parallelism mesh once (same logic as bench_makla.py).
_MESH = get_chain_mesh()
_N_SHARDS = _MESH.devices.size
if PAR_RUNS % _N_SHARDS != 0:
    divisors = [d for d in range(1, _N_SHARDS + 1) if PAR_RUNS % d == 0]
    _N_SHARDS = max(divisors)
    _MESH = get_chain_mesh(_N_SHARDS)
_PAR_PER_SHARD = PAR_RUNS // _N_SHARDS
print(f"[bench_mala] n_devices={len(jax.devices())}  "
      f"shards={_N_SHARDS}  par_per_shard={_PAR_PER_SHARD}")

# Step-size adaptation (matches bench_makla.py: acc >= 1 - h/TARGET_FACTOR).
# NOTE: this is the MAKLA criterion (target -> 1 as h -> 0). MALA's
# optimal scaling is ~0.574 (Roberts & Rosenthal 2001), so this criterion
# will pick a smaller h than MALA-optimal -- but using the MAKLA criterion
# keeps the bench comparison apples-to-apples (same h-search procedure on
# every sampler).
H_START         = float(os.environ.get("BENCH_H_START", 0.6))
H_DECREASE_FACTOR = float(os.environ.get("BENCH_H_DECREASE_FACTOR", 0.8))
H_LO            = float(os.environ.get("BENCH_H_LO", 0.0001))
TARGET_FACTOR   = float(os.environ.get("BENCH_TARGET_FACTOR", 16.0))
# Fixed acceptance-rate target. When set, the h-search uses
# `acc >= BENCH_ACC_TARGET` instead of the decay form `1 - h/TARGET_FACTOR`.
# Used by the "fixed-acc" variants in the 21-way orchestrator (e.g. 0.574
# for MALA -- Roberts & Rosenthal 2001 optimal scaling).
_FIXED_ACC_RAW  = os.environ.get("BENCH_ACC_TARGET")
FIXED_ACC       = float(_FIXED_ACC_RAW) if _FIXED_ACC_RAW is not None else None


def _acc_passes(h, acc):
    """Acceptance criterion: fixed-target if BENCH_ACC_TARGET set, else
    MAKLA-style decay 1 - h/TARGET_FACTOR."""
    if FIXED_ACC is not None:
        return acc >= FIXED_ACC

    return acc >= 1.0 - h / TARGET_FACTOR


def _acc_target_show(h):
    """Target value to show in the trace line."""
    return FIXED_ACC if FIXED_ACC is not None else (1.0 - h / TARGET_FACTOR)
TRIAL_SAMPLE_TIME = 400
TRIAL_BURNIN_TIME = 200
MAX_TRIES       = 40        # 0.6 * 0.8^39 ≈ 0.0001, matching H_LO
BOOTSTRAP_B     = int(os.environ.get("BENCH_BOOTSTRAP_B",    200))
BOOTSTRAP_SEED  = int(os.environ.get("BENCH_BOOTSTRAP_SEED", 0))

NPZ_PATH       = os.environ.get("BENCH_NPZ", "bench_mala.npz")
ONLY_MODELS    = os.environ.get("BENCH_ONLY", "")
LIMIT          = int(os.environ.get("BENCH_LIMIT", 0))


def _steps_for_time(diffusion_time, h):
    """Convert diffusion-time budget into MALA step count (matches MAKLA)."""
    return max(1, int(np.ceil(float(diffusion_time) / float(h))))


# -----------------------------------------------------------------------------
# Adaptation: simple geometric-decrease search using init_mala / mala_jaxrun.
# -----------------------------------------------------------------------------

def adapt_h(state0, n_b_for, n_s_for):
    """Find a valid h via simple geometric-decrease search (mirrors
    `bench_makla.adapt_h`)."""
    def trial(h):
        state = {**state0, 'h': h}
        state, _, _, _ = mala_jaxrun(state, n_b_for(h), is_burnin=True)
        out, dt = time_call(mala_jaxrun, state, n_s_for(h))
        _, _, _, mean_acc = out
        acc = float(jnp.asarray(mean_acc).mean())
        return acc, dt

    def show(h, acc, feasible):
        print(f"    h={h:.4f}  acc={acc:.3f}  target={_acc_target_show(h):.3f}  "
              f"({'ACCEPT' if feasible else 'too big'})")

    t_total = 0.0
    n_trials = 0
    h = H_START
    while n_trials < MAX_TRIES and h >= H_LO:
        acc, dt = trial(h); t_total += dt; n_trials += 1
        feasible = _acc_passes(h, acc)
        show(h, acc, feasible)
        if feasible:
            return h, n_trials, t_total, acc
        h *= H_DECREASE_FACTOR

    return h / H_DECREASE_FACTOR, n_trials, t_total, acc


def run_one(name):
    print(f"\n=== {name} ===", flush=True)
    fields = {}
    try:
        # --- model + MAP + Hessian ---
        t0 = time.perf_counter()
        module, d, jit_nlp, grad_nlp, hess_nlp = load_model(name)
        x0, map_fun = pso_trust_ncg_map(d, jit_nlp, grad_nlp, hess_nlp)
        block(x0)
        fields["d"]       = d
        fields["t_map"]   = time.perf_counter() - t0
        fields["map_fun"] = map_fun

        t0 = time.perf_counter()
        dim_tf, inv_dim_tf = hessian_precondition(x0, hess_nlp)
        block(dim_tf); block(inv_dim_tf)
        rescaled_nlp, rescaled_grad = make_rescaled(jit_nlp, dim_tf, d)
        # Scalar log-density in rescaled (Y) coordinates.
        def lp_Y(y): return -rescaled_nlp(y)
        vlp_Y  = jax.jit(jax.vmap(lp_Y))
        vgr_Y  = jax.jit(jax.vmap(jax.grad(lp_Y)))
        fields["t_hess"] = time.perf_counter() - t0

        # MALA test function: y (rescaled) → x_unc (original unconstrained)
        # → x_con (CONSTRAINED parameters, flattened in declaration order).
        # Matches bench_makla.py: ESS reported in the same coordinate system
        # Stan/CmdStan writes its CSV (constrained), so cross-implementation
        # comparisons are apples-to-apples.
        con_dim = constrained_dim(module)
        @jax.jit
        def test_fn(y):
            x_unc = (y.reshape([1, d]) @ dim_tf).reshape([d,])
            return flatten_constrained(module.constrain_params(x_unc))
        fields["constrained_dim"] = con_dim

        # --- chain init (rescaled coords) ---
        y0 = (x0.reshape([1, d]) @ inv_dim_tf).reshape([d,])
        key = random.key(int(os.environ.get("BENCH_SEED", 476654)))
        xstart = (jnp.ones([PAR_RUNS, 1]) @ y0.reshape([1, d])
                  + random.normal(key, shape=[PAR_RUNS, d]) * INIT_NOISE)
        xstart = shard_chain_axis(xstart, _MESH)

        # --- build base-MALA state. Hessian preconditioner is absorbed
        # into the y → x rescaling, so the kernel runs with identity metric.
        state0 = init_mala(
            key, vlp_Y, vgr_Y, xstart,
            h=H_START, lr_accept_ratio=0.75,
            C_init=1.0, e=EPS_REG,
            mesh=_MESH, logdensity_fn=lp_Y,
            test_fn=test_fn, test_dim=con_dim,
        )

        # --- adaptation ---
        n_b_for = lambda h: _steps_for_time(TRIAL_BURNIN_TIME, h)
        n_s_for = lambda h: _steps_for_time(TRIAL_SAMPLE_TIME, h)
        h, n_tries, t_adapt, mean_acc_adapt = adapt_h(state0, n_b_for, n_s_for)
        fields["chosen_h"]       = h
        fields["adapt_tries"]    = n_tries
        fields["t_adapt"]        = t_adapt
        fields["adapt_last_acc"] = mean_acc_adapt

        n_burnin = _steps_for_time(BURNIN_TIME, h)
        n_sample = _steps_for_time(SAMPLE_TIME, h)
        fields["n_burnin_steps"] = n_burnin
        fields["n_sample_steps"] = n_sample

        state = {**state0, 'h': h}

        # --- timed burnin ---
        out, t_burnin = time_call(mala_jaxrun, state, n_burnin, is_burnin=True)
        state, _, _, _ = out
        fields["t_burnin"] = t_burnin

        # --- timed sample ---
        out, t_sample = time_call(mala_jaxrun, state, n_sample)
        state, means, sqmeans, mean_acc = out
        fields["t_sample"] = t_sample
        fields["mean_acc"]           = float(jnp.mean(mean_acc))
        fields["ngradtot_per_chain"] = float(n_sample)

        # --- ESS + pooled posterior mean / std + classical R-hat ---
        ess, gpe = process_ess(means, sqmeans, PAR_RUNS, n_sample)
        m_arr  = np.asarray(means)
        sm_arr = np.asarray(sqmeans)
        pooled_mean = m_arr.mean(axis=0)
        pooled_var  = sm_arr.mean(axis=0) - pooled_mean ** 2
        pooled_std  = np.sqrt(np.maximum(pooled_var, 0.0))
        rhat = compute_rhat(m_arr, sm_arr, n_sample)

        fields["mean"]             = pooled_mean.astype(np.float64)
        fields["std"]              = pooled_std.astype(np.float64)
        fields["ess"]              = np.asarray(ess, dtype=np.float64)
        fields["grad_per_ess"]     = np.asarray(gpe, dtype=np.float64)
        fields["ess_min"]          = float(np.min(ess))
        fields["ess_max"]          = float(np.max(ess))
        fields["ess_avg"]          = float(np.mean(ess))
        fields["grad_per_ess_min"] = float(np.min(gpe))
        fields["grad_per_ess_max"] = float(np.max(gpe))
        fields["grad_per_ess_avg"] = float(np.mean(gpe))
        fields["rhat"]             = rhat.astype(np.float64)
        fields["rhat_max"]         = float(np.max(rhat))
        fields["rhat_min"]         = float(np.min(rhat))

        # --- Bootstrap SE estimates for grad/ESS and ESS/sec ---
        boot = bootstrap_ess_grad_stats(
            means, sqmeans, PAR_RUNS, float(n_sample),
            t_sample=t_sample, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
        fields.update({f"boot_{k}": v for k, v in boot.items()})
        ess_avg_per_sec_total    = boot['ess_avg_per_sec']    * PAR_RUNS
        ess_avg_per_sec_total_sd = boot['ess_avg_per_sec_sd'] * PAR_RUNS
        ess_min_per_sec_total    = boot['ess_min_per_sec']    * PAR_RUNS
        ess_min_per_sec_total_sd = boot['ess_min_per_sec_sd'] * PAR_RUNS
        fields["boot_ess_avg_per_sec_total"]    = ess_avg_per_sec_total
        fields["boot_ess_avg_per_sec_total_sd"] = ess_avg_per_sec_total_sd
        fields["boot_ess_min_per_sec_total"]    = ess_min_per_sec_total
        fields["boot_ess_min_per_sec_total_sd"] = ess_min_per_sec_total_sd

        print(f"  t_map={fields['t_map']:.2f}  t_hess={fields['t_hess']:.2f}  "
              f"t_adapt={t_adapt:.2f}  t_burnin={t_burnin:.2f}  t_sample={t_sample:.2f}")
        print(f"  h={h:.4f}  n_burn/n_samp={n_burnin}/{n_sample}  "
              f"acc={fields['mean_acc']:.3f}  "
              f"ess(avg/worst)={fmt_metric(fields['ess_avg'])}/{fmt_metric(fields['ess_min'])}")
        print(f"  g/ess_avg = {fmt_metric(boot['grad_per_ess_avg'])} ± {fmt_metric(boot['grad_per_ess_avg_sd'])}     "
              f"g/ess_worst = {fmt_metric(boot['grad_per_ess_max'])} ± {fmt_metric(boot['grad_per_ess_max_sd'])}")
        print(f"  ess_avg/sec (total) = {fmt_metric(ess_avg_per_sec_total)} ± {fmt_metric(ess_avg_per_sec_total_sd)}     "
              f"ess_worst/sec (total) = {fmt_metric(ess_min_per_sec_total)} ± {fmt_metric(ess_min_per_sec_total_sd)}")
        print(f"  R-hat(min/max)={fields['rhat_min']:.4f}/{fields['rhat_max']:.4f}")
    except Exception as e:
        print(f"  FAILED: {repr(e)[:200]}")
        fields["error"] = repr(e)[:300]
    return fields


def main():
    per_model = {}
    n_ok = 0
    names = get_model_names()
    if SKIP_ODE:
        before = len(names)
        names = [n for n in names if "hudson" not in n and "one_comp" not in n]
        print(f"[bench_mala] SKIP_ODE=1 -> {before}->{len(names)} models")
    if ONLY_MODELS:
        wanted = [s.strip() for s in ONLY_MODELS.split(",") if s.strip()]
        names = [n for n in names if any(w in n for w in wanted)]
        print(f"[bench_mala] BENCH_ONLY filter -> {len(names)} models: {names}")
    if LIMIT > 0:
        names = names[:LIMIT]
        print(f"[bench_mala] BENCH_LIMIT={LIMIT} -> {len(names)} models")
    for name in names:
        per_model[name] = run_one(name)
        if "error" not in per_model[name]:
            n_ok += 1
        save_npz(NPZ_PATH, per_model)
    print(f"\nDone. {n_ok}/{len(names)} succeeded. NPZ: {NPZ_PATH}")


if __name__ == "__main__":
    main()
