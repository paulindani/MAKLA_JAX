"""Benchmark MAKLA on all 45 models with phase-precise timing.

Pipeline per model:
  PSO + trust-ncg MAP ─► Hessian eigendecomposition (rescaled coords) ─►
  step-size adaptation (h shrinks 0.8x until acc >= 1 - h/16) ─►
  burnin (vmap_makla_burnin)  ─► sampling (vmap_makla_sample)

Each phase is timed via `time_call` (which `block_until_ready`s on the
output). Burnin/sample kernels are pre-warmed with a 1-iter call so JIT
compile time is not counted toward the reported phase timings.

All per-model results (timings, hyperparams, ESS, posterior means/stds)
are saved into a single `bench_makla.npz`.
"""

import os
import time

# Import bench_common FIRST -- it sets XLA_FLAGS before jax import, which is
# required for multi-device CPU shard_map to work.
from bench_common import (
    fmt_metric, block, bootstrap_ess_grad_stats, compute_rhat, constrained_dim,
    flatten_constrained, get_chain_mesh, get_model_names, hessian_precondition,
    load_model, process_ess, pso_trust_ncg_map, save_npz,
    shard_chain_axis, time_call,
)

import jax
# Precision is controlled by `BENCH_USE_X64` in bench_common (default 1 = fp64,
# set to 0 for fp32). Don't re-call jax.config.update here -- it would
# override bench_common's setting.

import jax.numpy as jnp
import numpy as np
from jax import random

from source.Samplers import init_makla, makla_jaxrun
from source.Samplers.JaxCodes._bab_core import INTEGRATORS, DEFAULT_INTEGRATOR


# -- hyperparameters (match the latest version of the notebook MCMC cell).
# PAR_RUNS and skip-ODE can be overridden via env vars for ad-hoc tests.
PAR_RUNS       = int(os.environ.get("BENCH_PAR_RUNS", 140))
# Preconditioner regulariser passed to init_makla (added to C before
# normalization). Default 1e-4 -- override via BENCH_EPS for fp32 runs
# where smaller values are below machine precision.
EPS_REG        = float(os.environ.get("BENCH_EPS", 1e-4))
# Inner Hamiltonian-core integrator. Default `'bcss2'` (2-stage BCSS,
# Blanes-Casas-Sanz-Serna 2014) — set via `BENCH_INTEGRATOR=verlet|bcss2|bcss3`.
# Per-step gradient cost: 1, 2, 3 respectively. Selected once at init time
# so the JIT graph contains no per-step branching; the bench then scales
# `ngradtot_per_chain` by `grads_per_step` so g/ESS reflects the true cost.
INTEGRATOR     = os.environ.get("BENCH_INTEGRATOR", DEFAULT_INTEGRATOR)
if INTEGRATOR not in INTEGRATORS:
    raise ValueError(
        f"BENCH_INTEGRATOR={INTEGRATOR!r} unknown. Choices: {list(INTEGRATORS)}")
GRADS_PER_STEP = INTEGRATORS[INTEGRATOR]['grads_per_step']
# `SAMPLE_TIME` and `BURNIN_TIME` are interpreted as DIFFUSION TIMES (not
# integer iter counts). At step size h, the actual number of MAKLA steps run
# is `ceil(SAMPLE_TIME / h)`. There is NO thinning — every MAKLA step
# contributes to the running mean / sqmean accumulators. ESS is then
# computed on those running means via the variance-reduction estimator.
# Diffusion time = (number of steps) × h, so SAMPLE_TIME=4000 means roughly
# 4000 units of diffusion time regardless of h.
SAMPLE_TIME    = float(os.environ.get("BENCH_SAMPLE_TIME", 30000))
BURNIN_TIME    = float(os.environ.get("BENCH_BURNIN_TIME",  5000))
GAM            = float(os.environ.get("BENCH_GAM", 0.1))
SKIP_ODE       = int(os.environ.get("BENCH_SKIP_ODE", 0))
USE_VAL_AND_GRAD = int(os.environ.get("BENCH_VAL_AND_GRAD", 1))   # 1 = explicit fusion (default), 0 = separate calls (XLA CSEs to same effect)
INIT_NOISE     = 1.0       # stddev of chain init blob around y0 (rescaled coords)

# Build the chain-parallelism mesh once. With PAR_RUNS=140 and 14 devices
# the shard_map gives 10 chains per device. If PAR_RUNS isn't divisible by
# the device count, we trim the mesh to the largest divisor.
_MESH = get_chain_mesh()
_N_SHARDS = _MESH.devices.size
if PAR_RUNS % _N_SHARDS != 0:
    # pick the largest divisor of PAR_RUNS not exceeding available devices
    divisors = [d for d in range(1, _N_SHARDS + 1) if PAR_RUNS % d == 0]
    _N_SHARDS = max(divisors)
    _MESH = get_chain_mesh(_N_SHARDS)
_PAR_PER_SHARD = PAR_RUNS // _N_SHARDS
print(f"[bench_makla] n_devices={len(jax.devices())}  "
      f"shards={_N_SHARDS}  par_per_shard={_PAR_PER_SHARD}")

# Step-size adaptation: simple monotone-decrease search. Start at H_START and
# multiply by H_DECREASE_FACTOR each step until the acceptance condition
# acc >= 1 - h/TARGET_FACTOR is satisfied. Trade-off vs bisection: gives up
# fine-tuning the step size for a much smaller number of trials and a
# deterministic walk pattern. The first h that passes is returned (so the
# returned h is the LARGEST h on the geometric ladder satisfying the target).
H_START         = float(os.environ.get("BENCH_H_START", 2.4))
H_DECREASE_FACTOR = float(os.environ.get("BENCH_H_DECREASE_FACTOR", 0.8))
H_LO            = float(os.environ.get("BENCH_H_LO", 0.0001))  # safety floor
TARGET_FACTOR   = float(os.environ.get("BENCH_TARGET_FACTOR", 16.0))
# Fixed acceptance-rate target. When set, the h-search uses
# `acc >= BENCH_ACC_TARGET` instead of the decay form `1 - h/TARGET_FACTOR`.
# Used by the "fixed-acc" variants in the 21-way orchestrator (e.g. 0.8 for
# MAKLA, 0.574 for MALA -- Roberts & Rosenthal 2001 optimal scaling).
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
TRIAL_SAMPLE_TIME = 400     # diffusion-time budget for h-trial sampling
TRIAL_BURNIN_TIME = 200     # diffusion-time budget for h-trial burnin
MAX_TRIES       = 40        # 0.6 * 0.8^39 ≈ 0.0001, matching H_LO
BOOTSTRAP_B     = int(os.environ.get("BENCH_BOOTSTRAP_B",    200))   # # of bootstrap resamples for ESS/sec and grad/ESS SE
BOOTSTRAP_SEED  = int(os.environ.get("BENCH_BOOTSTRAP_SEED", 0))
                             # reaches H_LO=0.001 in 30 steps

# Thinning: when h < 1, run ceil(1/h) MAKLA steps per "logical iter" so the
# chain covers unit distance per logical iter. Matches the bench_3phase_atf
# behavior; applied during h-adapt trials AND final burnin + sample.
# USE_THINNING is removed — chain length is now `ceil(SAMPLE_TIME / h)` and
# every MAKLA step contributes to the running mean / sqmean accumulators.

NPZ_PATH       = os.environ.get("BENCH_NPZ", "bench_makla.npz")
ONLY_MODELS    = os.environ.get("BENCH_ONLY", "")
LIMIT          = int(os.environ.get("BENCH_LIMIT", 0))


def _steps_for_time(diffusion_time, h):
    """Convert a diffusion-time budget into an integer number of MAKLA steps
    at step size `h`: `n_steps = ceil(diffusion_time / h)`.

    A "diffusion time" of T means the chain runs for ~T units of physical
    time (approximately the relaxation time of the underlying SDE). The
    actual integration uses ceil(T/h) steps, no thinning.
    """
    return max(1, int(np.ceil(float(diffusion_time) / float(h))))


# -----------------------------------------------------------------------------
# Adaptation: simple geometric-decrease search using init_makla / makla_jaxrun.
# -----------------------------------------------------------------------------

def adapt_h(state0, n_b_for, n_s_for):
    """Find a valid h via simple geometric-decrease search.

    Strategy:
      h = H_START
      while acc(h) < 1 - h/TARGET_FACTOR:
          h *= H_DECREASE_FACTOR
      return h

    Returns the FIRST h on the geometric ladder
        H_START, H_START·f, H_START·f², ...
    that satisfies the target acceptance condition (where f = H_DECREASE_FACTOR).
    Trade-off vs bisection: less fine-tuning of the step size, but a much
    simpler and more predictable walk (no "phase 1 probe + phase 2 bisect").
    """
    def trial(h):
        # Reset to the initial chain state but with this trial's h. Other
        # state leaves (beta, caches, rng_key, runners, mesh) carry over
        # from `state0`. Both makla_jaxrun calls then advance `state` for
        # this trial only -- `state0` is not mutated.
        state = {**state0, 'h': h}
        state, _, _, _ = makla_jaxrun(state, n_b_for(h), is_burnin=True)
        out, dt = time_call(makla_jaxrun, state, n_s_for(h))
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

    # Did not converge; return the smallest h tried with whatever acc we got.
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

        # --- Hessian preconditioning (cached symmetric Riemannian form) ---
        # Chains sample in original x-coordinates; the symmetric H^{-1/2} factor
        # enters via the integrator's `C @ g` / `vn @ C.T` matmuls in
        # `_make_step_bound`. FSAL caches the post-matmul kick `g @ C`, saving
        # one matmul per step vs the old z-coords form. Previous z-coords version
        # is preserved at `bench_makla_old.py`.
        t0 = time.perf_counter()
        dim_tf, _inv_dim_tf = hessian_precondition(x0, hess_nlp)
        block(dim_tf)
        # Raw log-density / gradient in x-coords. init_makla flips signs
        # internally (logdensity_fn = log p; lpost = -log p = nlp).
        def lp_X(x): return -jit_nlp(x)
        vlp_X = jax.jit(jax.vmap(lp_X))
        vgr_X = jax.jit(jax.vmap(jax.grad(lp_X)))
        fields["t_hess"] = time.perf_counter() - t0

        # MAKLA test function: x_unc → x_con (CONSTRAINED parameters, flattened
        # in declaration order). ESS is computed in the same coordinate system
        # Stan/CmdStan writes to its CSV (constrained), so cross-implementation
        # comparisons are apples-to-apples. Note constrained_dim !=
        # unconstrained_dim for models with simplex/positive_ordered etc.
        # parameters. Single-chain (scalar) — init_makla applies vmap inside.
        con_dim = constrained_dim(module)
        @jax.jit
        def test_fn(x_unc):
            return flatten_constrained(module.constrain_params(x_unc))
        fields["constrained_dim"] = con_dim

        # --- chain init in x-coords (around the MAP) ---
        # Sample noise as dim_tf @ ξ with ξ ~ N(0, INIT_NOISE^2) to match the
        # spread the old z-coords version had after y → x mapping.
        key = random.key(int(os.environ.get("BENCH_SEED", 476654)))
        xi0 = random.normal(key, shape=[PAR_RUNS, d]) * INIT_NOISE
        xstart = (jnp.ones([PAR_RUNS, 1]) @ x0.reshape([1, d])
                  + xi0 @ dim_tf)
        # Place chain-batched arrays on the mesh so shard_map sees local
        # (zero-copy) inputs on each device shard.
        xstart = shard_chain_axis(xstart, _MESH)

        # --- build base-MAKLA state (one-time JIT compile of the sharded
        # runners; `makla_jaxrun` reuses them across burnin/sample/h-trials).
        # C=dim_tf passes the symmetric H^{-1/2} preconditioner to the
        # integrator: drift uses `vn @ C.T = vn @ M`, kick uses `g @ C = g @ M`,
        # and FSAL caches `g @ M` between consecutive macro steps.
        state0 = init_makla(
            key, vlp_X, vgr_X, xstart,
            h=H_START, lr_accept_ratio=0.75, alpha=GAM,
            e=EPS_REG, C=dim_tf,
            mesh=_MESH, logdensity_fn=lp_X,
            test_fn=test_fn, test_dim=con_dim,
            integrator=INTEGRATOR,
        )
        fields["integrator"]     = INTEGRATOR
        fields["grads_per_step"] = GRADS_PER_STEP

        # --- adaptation ---
        n_b_for = lambda h: _steps_for_time(TRIAL_BURNIN_TIME, h)
        n_s_for = lambda h: _steps_for_time(TRIAL_SAMPLE_TIME, h)
        h, n_tries, t_adapt, mean_acc_adapt = adapt_h(state0, n_b_for, n_s_for)
        fields["chosen_h"]       = h
        fields["adapt_tries"]    = n_tries
        fields["t_adapt"]        = t_adapt
        fields["adapt_last_acc"] = mean_acc_adapt

        # No thinning: BURNIN_TIME and SAMPLE_TIME are diffusion-time budgets.
        # The actual MAKLA-step counts are ceil(time / h), and every step
        # contributes to the running mean / sqmean accumulators. Chain
        # length scales as 1/h so the diffusion time is approximately
        # constant across choices of h.
        n_burnin = _steps_for_time(BURNIN_TIME, h)
        n_sample = _steps_for_time(SAMPLE_TIME, h)
        fields["n_burnin_steps"] = n_burnin
        fields["n_sample_steps"] = n_sample

        # Reset chain to xstart with chosen h. JIT runners already compiled
        # in init_makla -- below makla_jaxrun calls reuse them.
        state = {**state0, 'h': h}

        # --- timed burnin ---
        out, t_burnin = time_call(makla_jaxrun, state, n_burnin, is_burnin=True)
        state, _, _, _ = out
        fields["t_burnin"] = t_burnin

        # --- timed sample ---
        out, t_sample = time_call(makla_jaxrun, state, n_sample)
        state, means, sqmeans, mean_acc = out
        fields["t_sample"] = t_sample
        fields["mean_acc"]           = float(jnp.mean(mean_acc))
        # `ngradtot_per_chain` reflects the TRUE gradient cost: each integrator
        # step does GRADS_PER_STEP gradient evaluations (1 for Verlet, 2 for
        # BCSS-2, 3 for BCSS-3). Scaling here propagates the correct cost
        # through process_ess / bootstrap_ess_grad_stats so g/ESS is
        # apples-to-apples across integrator choices.
        ngradtot_per_chain = float(n_sample * GRADS_PER_STEP)
        fields["ngradtot_per_chain"] = ngradtot_per_chain

        # --- ESS + pooled posterior mean / std + classical R-hat ---
        # No sample storage / no Vehtari R-hat — just the running accumulators.
        ess, gpe = process_ess(means, sqmeans, PAR_RUNS, ngradtot_per_chain)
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
            means, sqmeans, PAR_RUNS, ngradtot_per_chain,
            t_sample=t_sample, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
        fields.update({f"boot_{k}": v for k, v in boot.items()})
        # TOTAL throughput across all chains: multiply per-chain rate by PAR_RUNS.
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
        # Drop the two diffrax-based ODE models for targeted timing tests.
        before = len(names)
        names = [n for n in names if "hudson" not in n and "one_comp" not in n]
        print(f"[bench_makla] SKIP_ODE=1 -> {before}->{len(names)} models")
    if ONLY_MODELS:
        wanted = [s.strip() for s in ONLY_MODELS.split(",") if s.strip()]
        names = [n for n in names if any(w in n for w in wanted)]
        print(f"[bench_makla] BENCH_ONLY filter -> {len(names)} models: {names}")
    if LIMIT > 0:
        names = names[:LIMIT]
        print(f"[bench_makla] BENCH_LIMIT={LIMIT} -> {len(names)} models")
    for name in names:
        per_model[name] = run_one(name)
        if "error" not in per_model[name]:
            n_ok += 1
        save_npz(NPZ_PATH, per_model)   # persist incrementally
    print(f"\nDone. {n_ok}/{len(names)} succeeded. NPZ: {NPZ_PATH}")


if __name__ == "__main__":
    main()
