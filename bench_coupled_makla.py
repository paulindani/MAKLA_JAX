"""Benchmark coupled MAKLA on all 45 models with phase-precise timing.

Pipeline per model (mirrors bench_makla.py / bench_nuts.py phases):
  PSO + trust-ncg MAP ─► Hessian eigendecomp (rescaled coords) ─►
  step-size adaptation (h shrinks until acc >= 1 - h/16) ─►
  burnin (coupled_makla_jaxrun)  ─► sampling (coupled_makla_jaxrun)

COORD SYSTEM (matches bench_makla.py / bench_nuts.py):

  Chains run in rescaled (Hessian-preconditioned) coords
  Y = X @ inv_dim_tf, where dim_tf = eigvec @ diag(1/sqrt|eigval|) @ eigvec.T
  is the inverse square root of the Hessian at the MAP. Under Laplace
  approximation, cov(Y) ≈ I, so the log-density seen by CMAKLA is
  approximately isotropic. CMAKLA's in-sampler cov-based preconditioner
  captures the RESIDUAL (post-Hessian) curvature structure -- i.e. the
  deviation of the true posterior from its local Gaussian approximation.

  Running means / sqmeans come out in Y coords; we back-transform to
  original X coords post-run (linearity for the mean; diagonal-cov
  approximation for the std, exact under isotropic Y).

CHAIN COUNT:

  PER SHARD: CHAIN_MULT * d chains (default 16 * d). The per-system
  covariance is estimated each iter from N_per_system_per_shard chains,
  so we want N_per_system_per_shard > d to keep it non-degenerate.
  CHAIN_MULT=16 -> N_per_system_per_shard = 8d, well-conditioned for
  any d. Total chains = N_SHARDS * CHAIN_MULT * d.

DEFAULTS:

  Independent sharded mode (INDEPENDENT_SHARDS=1, N_SHARDS=14) -- each of
  the 14 CPU devices runs its OWN complete CoupledMAKLA (own pair of
  ensembles, own local cov, own PRNG sub-key) in parallel via shard_map
  with NO cross-shard collectives. This avoids the psum thread-barrier
  overhead that dominates the single-shard global-cov path on CPU.

  Override with BENCH_INDEPENDENT_SHARDS=0 for the single-device path
  (mesh=None) or with BENCH_N_SHARDS=k for a different shard count.

OUTPUT:

  bench_coupled_makla.npz with the same field schema as bench_makla.npz.
  At the end, if bench_makla.npz and bench_nuts.npz both exist, prints a
  3-way posterior-mean discrepancy table and an efficiency comparison.
"""

import os
import time

# bench_common sets XLA_FLAGS before importing jax.
from bench_common import (
    fmt_metric, block, bootstrap_ess_grad_stats, compute_rhat, constrained_dim,
    flatten_constrained, get_chain_mesh, get_model_names, hessian_precondition,
    load_model, load_npz, make_rescaled, process_ess, pso_trust_ncg_map,
    save_npz, time_call,
)

import jax
# Precision is set by bench_common via `BENCH_USE_X64`; do not override here.

import jax.numpy as jnp
import numpy as np
from jax import random

from source.Samplers.CoupledMAKLA import init_coupled_makla, coupled_makla_jaxrun
from source.Samplers.JaxCodes._bab_core import INTEGRATORS, DEFAULT_INTEGRATOR


# -----------------------------------------------------------------------------
# Hyperparameters -- aligned with bench_makla.py for direct comparability.
# All "*_TIME" constants are DIFFUSION TIMES; actual iter counts are
# ceil(time / h). Accept-criterion is the geometric-ladder version of
# bench_makla (acc >= 1 - h / TARGET_FACTOR), no bisection.
# -----------------------------------------------------------------------------
BURNIN_TIME       = float(os.environ.get("BENCH_BURNIN_TIME", 2000))
SAMPLE_TIME       = float(os.environ.get("BENCH_SAMPLE_TIME", 8000))
GAM               = float(os.environ.get("BENCH_GAM", 0.1))   # OU drift coefficient (alpha)
LEAPFROG_STEPS    = 1
EPS_REG           = float(os.environ.get("BENCH_EPS", 1e-6))  # ε ridge inside Π_Γ
COV_MAX_NORM      = float(os.environ.get("BENCH_K_COV", 1e4))  # operator-norm cap K in Π_Γ
                                                                # (paper Algorithm 2 default)
INIT_NOISE        = 1.0                                        # match bench_makla
CHAIN_MULT        = int(os.environ.get("BENCH_CHAIN_MULT",  8)) # PER-SHARD chain count = CHAIN_MULT * d
N_SHARDS          = int(os.environ.get("BENCH_N_SHARDS",    14)) # number of independent CMAKLA groups
INDEPENDENT_SHARDS = bool(int(os.environ.get("BENCH_INDEPENDENT_SHARDS", 1)))
BOOTSTRAP_B       = int(os.environ.get("BENCH_BOOTSTRAP_B",    200))
BOOTSTRAP_SEED    = int(os.environ.get("BENCH_BOOTSTRAP_SEED", 0))

# Inner Hamiltonian-core integrator. Default `'bcss2'` (BCSS 2014 2-stage
# HMC ME). `BENCH_INTEGRATOR=verlet|bcss2|bcss3`. Per-step gradient cost:
# 1, 2, 3. The bench scales `ngradtot_per_chain` by the integrator's
# grads/step so g/ESS is apples-to-apples across integrators.
INTEGRATOR        = os.environ.get("BENCH_INTEGRATOR",             DEFAULT_INTEGRATOR)
if INTEGRATOR not in INTEGRATORS:
    raise ValueError(
        f"BENCH_INTEGRATOR={INTEGRATOR!r} unknown. Choices: {list(INTEGRATORS)}")
GRADS_PER_STEP    = INTEGRATORS[INTEGRATOR]['grads_per_step']

# h-adaptation: geometric ladder, matches bench_makla.adapt_h.
H_START           = float(os.environ.get("BENCH_H_START",          2.4))
H_DECREASE_FACTOR = float(os.environ.get("BENCH_H_DECREASE_FACTOR", 0.8))
H_LO              = float(os.environ.get("BENCH_H_LO",             0.001))   # safety floor
TARGET_FACTOR     = float(os.environ.get("BENCH_TARGET_FACTOR",   16.0))
# Fixed acceptance-rate target (e.g. 0.8 for the MAKLA fixed-acc variant
# in the 21-way orchestrator). When set, the h-search uses
# `acc >= BENCH_ACC_TARGET` instead of the decay form 1 - h/TARGET_FACTOR.
_FIXED_ACC_RAW    = os.environ.get("BENCH_ACC_TARGET")
FIXED_ACC         = float(_FIXED_ACC_RAW) if _FIXED_ACC_RAW is not None else None


def _acc_passes(h, acc):
    if FIXED_ACC is not None:
        return acc >= FIXED_ACC

    return acc >= 1.0 - h / TARGET_FACTOR


def _acc_target_show(h):
    return FIXED_ACC if FIXED_ACC is not None else (1.0 - h / TARGET_FACTOR)
TRIAL_BURNIN_TIME = 200   # diffusion-time budget for h-trial burnin
TRIAL_SAMPLE_TIME = 400   # diffusion-time budget for h-trial sampling
MAX_TRIES         = 30


def _steps_for_time(time_units, h):
    """Convert a diffusion-time budget into integer iter count: ceil(time/h)."""
    import math
    return max(1, int(math.ceil(time_units / h)))

# I/O and scoping
NPZ_PATH    = os.environ.get("BENCH_NPZ", "bench_coupled_makla.npz")
SKIP_ODE    = int(os.environ.get("BENCH_SKIP_ODE", 0))
ONLY_MODELS = os.environ.get("BENCH_ONLY", "")              # comma-separated subset
LIMIT       = int(os.environ.get("BENCH_LIMIT", 0))         # 0 = all, else first N

# 3-way comparison thresholds
MAKLA_NPZ   = "bench_makla.npz"
NUTS_NPZ    = "bench_nuts.npz"
Z_THRESHOLD = 5.0


_MESH = get_chain_mesh(min(N_SHARDS, len(jax.devices()))) if INDEPENDENT_SHARDS else None
_N_SHARDS_EFF = _MESH.devices.size if _MESH is not None else 1

print(f"[bench_coupled_makla] jax {jax.__version__}, devices={len(jax.devices())}, "
      f"INDEPENDENT_SHARDS={INDEPENDENT_SHARDS}, n_shards={_N_SHARDS_EFF}, "
      f"EPS={EPS_REG}, K_cov={COV_MAX_NORM}")


# -----------------------------------------------------------------------------
# Chain init: in RESCALED Y coords (Hessian-preconditioned). Under the
# Laplace approximation, the posterior is ~isotropic in Y; the in-sampler
# cov estimator captures the residual non-Gaussian structure.
# -----------------------------------------------------------------------------
def init_chains(y0, n_chains_total, key, init_noise=INIT_NOISE):
    """Initial chain positions in Y coords: y0 + N(0, I) * init_noise."""
    d = y0.shape[-1]
    noise = random.normal(key, shape=[n_chains_total, d]) * init_noise
    return y0.reshape([1, d]) + noise


# -----------------------------------------------------------------------------
# State reset for h-adaptation trials. We init the coupled MAKLA state once
# per model (so the JIT'd jit_jax_step is built once), then reuse the state's
# JIT functions across trials by mutating the chain coordinates / momenta /
# caches / h. This avoids paying JIT compilation per trial.
# -----------------------------------------------------------------------------
def reset_state(state, xstart, val_and_grad, key, h):
    """Return a new state with chains reset to xstart and a fresh h."""
    N = xstart.shape[0]
    n_per = N // 2
    beta1 = xstart[:n_per]
    beta2 = xstart[n_per:N]   # guard against odd N (shouldn't happen with 8d)
    k1, k2, k_next = random.split(key, 3)
    m1 = random.normal(k1, shape=beta1.shape)
    m2 = random.normal(k2, shape=beta2.shape)
    cv1, cg1 = val_and_grad(beta1)
    cv2, cg2 = val_and_grad(beta2)
    return {
        **state,
        'beta1': beta1, 'beta2': beta2,
        'beta':  jnp.concatenate([beta1, beta2], axis=0),
        'm1': m1, 'm2': m2,
        'cached_vals1': cv1, 'cached_vals2': cv2,
        'cached_grad1': cg1, 'cached_grad2': cg2,
        'rng_key': k_next, 'h': h,
    }


def adapt_h(state0, xstart, val_and_grad, key):
    """Geometric-ladder h-adaptation matching bench_makla.adapt_h.

    Strategy:
      h = H_START
      while acc(h) < 1 - h / TARGET_FACTOR:
          h *= H_DECREASE_FACTOR
      return h

    Each trial uses TRIAL_BURNIN_TIME diffusion-time of warm-up (cov needs to
    converge) followed by TRIAL_SAMPLE_TIME diffusion-time of accept-rate
    measurement.
    """
    keys_iter = iter(random.split(key, MAX_TRIES + 5))

    def trial(h):
        n_burn = _steps_for_time(TRIAL_BURNIN_TIME, h)
        n_samp = _steps_for_time(TRIAL_SAMPLE_TIME, h)
        s = reset_state(state0, xstart, val_and_grad, next(keys_iter), h)
        t0 = time.perf_counter()
        s, _, _, _ = coupled_makla_jaxrun(s, num_iters=n_burn)
        s, _, _, accept = coupled_makla_jaxrun(s, num_iters=n_samp)
        block(s['beta1'])
        return float(accept), time.perf_counter() - t0

    def show(h, acc, feasible):
        print(f"    h={h:.4f}  acc={acc:.3f}  target={_acc_target_show(h):.3f}  "
              f"({'ACCEPT' if feasible else 'too big'})")

    t_total, n_trials = 0.0, 0
    h = H_START
    last_acc = float('nan')
    while n_trials < MAX_TRIES and h >= H_LO:
        acc, dt = trial(h); t_total += dt; n_trials += 1
        feasible = _acc_passes(h, acc)
        show(h, acc, feasible)
        last_acc = acc
        if feasible:
            return h, n_trials, t_total, acc
        h *= H_DECREASE_FACTOR

    # Did not converge: return the last attempted (probably too-big) h.
    return h / H_DECREASE_FACTOR, n_trials, t_total, last_acc


# -----------------------------------------------------------------------------
# Per-model pipeline
# -----------------------------------------------------------------------------
def run_one(name):
    print(f"\n=== {name} ===", flush=True)
    fields = {}
    try:
        # --- model + MAP + Hessian (used for both coord rescaling and init) ---
        t0 = time.perf_counter()
        module, d, jit_nlp, grad_nlp, hess_nlp = load_model(name)
        x0, map_fun = pso_trust_ncg_map(d, jit_nlp, grad_nlp, hess_nlp)
        block(x0)
        fields["d"]       = d
        fields["t_map"]   = time.perf_counter() - t0
        fields["map_fun"] = map_fun

        # Hessian eigendecomp -> dim_tf (X = Y @ dim_tf) and inv_dim_tf
        # (Y = X @ inv_dim_tf). Chains run in Y coords.
        t0 = time.perf_counter()
        dim_tf, inv_dim_tf = hessian_precondition(x0, hess_nlp)
        block(dim_tf); block(inv_dim_tf)
        rescaled_nlp, _ = make_rescaled(jit_nlp, dim_tf, d)
        fields["t_hess"] = time.perf_counter() - t0

        # --- chain count ---
        # PER SHARD: CHAIN_MULT * d chains (the local cov is estimated from
        # CHAIN_MULT*d chains within each shard).
        # TOTAL: N_SHARDS_EFF * CHAIN_MULT * d, with the per-shard count
        # rounded up to an even number so the per-system split is exact.
        chains_per_shard_raw = CHAIN_MULT * d
        if chains_per_shard_raw % 2 == 1:
            chains_per_shard_raw += 1
        # Total must also be even (already guaranteed by even per-shard).
        n_chains_total = _N_SHARDS_EFF * chains_per_shard_raw
        n_per_system   = n_chains_total // 2
        n_per_system_per_shard = chains_per_shard_raw // 2
        fields["n_chains_total"]      = n_chains_total
        fields["n_per_system"]        = n_per_system
        fields["n_shards"]            = _N_SHARDS_EFF
        fields["n_per_system_shard"]  = n_per_system_per_shard

        # --- functions in RESCALED Y coords ---
        # rescaled_nlp(y) = jit_nlp(y @ dim_tf) is the NEGATIVE log-posterior
        # in Y-space. Flip sign for the log-density convention used by
        # coupled MAKLA's init_* functions.
        def logdensity_fn(y):
            return -rescaled_nlp(y)
        vlpost = jax.jit(jax.vmap(logdensity_fn))
        vgrad  = jax.jit(jax.vmap(jax.grad(logdensity_fn)))
        val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(logdensity_fn)))

        # --- test_fn: chain state Y -> flattened CONSTRAINED X --------------
        # Brings ESS into the same coord system as bench_makla / bench_nuts /
        # bench_3phase_atf so cross-sampler comparison is apples-to-apples.
        # Note: con_dim != d for models with simplex / positive_ordered etc.
        con_dim = constrained_dim(module)
        def test_fn_y(y):
            x_unc = (y.reshape([1, d]) @ dim_tf).reshape([d,])
            return flatten_constrained(module.constrain_params(x_unc))
        vectorized_test_fn = jax.jit(jax.vmap(test_fn_y))
        fields["constrained_dim"] = con_dim

        # --- chain init in Y coords, around y0 = x0 @ inv_dim_tf (≈ 0) ---
        y0 = (x0.reshape([1, d]) @ inv_dim_tf).reshape([d,])
        init_key = random.key(7919)
        adapt_key, run_key = random.split(init_key, 2)
        ystart = init_chains(y0, n_chains_total, init_key)

        # --- build the coupled MAKLA state ONCE (JIT compiles once) ---
        # Use H_START as the placeholder h; reset_state mutates h per trial.
        # When INDEPENDENT_SHARDS, each of N_SHARDS_EFF devices runs its OWN
        # CoupledMAKLA (own pair of ensembles, own local cov, own PRNG sub-key)
        # in parallel via shard_map -- no cross-shard collectives.
        # vectorized_test_fn is baked into the JIT'd kernel so running stats
        # are accumulated in CONSTRAINED-X coords (not raw Y coords).
        state0 = init_coupled_makla(
            init_key, vlpost, vgrad, ystart,
            h=H_START, lr_accept_ratio=0.75, alpha=GAM,
            leapfrog_steps=LEAPFROG_STEPS, e=EPS_REG,
            mesh=_MESH, independent_shards=INDEPENDENT_SHARDS,
            vectorized_val_and_grad=val_and_grad,
            vectorized_test_fn=vectorized_test_fn, test_dim=con_dim,
            integrator=INTEGRATOR,
            cov_max_norm=COV_MAX_NORM,
        )
        fields["integrator"]     = INTEGRATOR
        fields["grads_per_step"] = GRADS_PER_STEP

        # --- step-size adaptation ---
        h, n_tries, t_adapt, mean_acc_adapt = adapt_h(
            state0, ystart, val_and_grad, adapt_key)
        fields["chosen_h"]       = h
        fields["adapt_tries"]    = n_tries
        fields["t_adapt"]        = t_adapt
        fields["adapt_last_acc"] = mean_acc_adapt

        # --- final state at chosen h, fresh chains, JIT pre-warm ---
        state = reset_state(state0, ystart, val_and_grad, run_key, h)

        # 1-iter prewarm so JIT compile time isn't billed to t_burnin/t_sample.
        state, _, _, _ = coupled_makla_jaxrun(state, num_iters=1)
        block(state['beta1'])

        # Convert diffusion-time budgets to integer iter counts at the chosen h.
        n_burnin_iters = _steps_for_time(BURNIN_TIME, h)
        n_sample_iters = _steps_for_time(SAMPLE_TIME, h)
        fields["n_burnin_steps"] = n_burnin_iters
        fields["n_sample_steps"] = n_sample_iters

        # --- timed burnin ---
        t0 = time.perf_counter()
        state, _, _, _ = coupled_makla_jaxrun(state, num_iters=n_burnin_iters)
        block(state['beta1'])
        t_burnin = time.perf_counter() - t0
        fields["t_burnin"] = t_burnin

        # --- timed sample ---
        t0 = time.perf_counter()
        state, run_means, run_sq_means, run_accept = coupled_makla_jaxrun(
            state, num_iters=n_sample_iters)
        block(run_means); block(run_sq_means); block(run_accept)
        t_sample = time.perf_counter() - t0
        fields["t_sample"] = t_sample
        fields["mean_acc"] = float(jnp.asarray(run_accept))

        # Coupled MAKLA does GRADS_PER_STEP grad evals per system per iter,
        # so `2 * GRADS_PER_STEP * n_sample_iters` grads per pair. (Verlet:
        # 2; BCSS-2: 4; BCSS-3: 6.) running_means / running_sq_means are
        # accumulated PER CHAIN-PAIR (averaging both systems each iter), so
        # process_ess computes ESS per PAIR. We pass the true grad count so
        # g/ESS is apples-to-apples across integrator choices.
        ngradtot_per_chain = float(2 * GRADS_PER_STEP * n_sample_iters)
        fields["ngradtot_per_chain"] = ngradtot_per_chain

        # --- ESS + posterior mean / std in CONSTRAINED X coords -----------
        # run_means / run_sq_means are now (n_per_system, con_dim) in
        # CONSTRAINED-X coords because the kernel applied `vectorized_test_fn`
        # inside the loop. No post-hoc back-transform needed -- this matches
        # bench_makla / bench_nuts / bench_3phase_atf exactly.
        m_arr_X  = np.asarray(run_means)             # (n_per, con_dim)
        sm_arr_X = np.asarray(run_sq_means)          # (n_per, con_dim)
        ess, gpe = process_ess(m_arr_X, sm_arr_X, n_per_system,
                                ngradtot_per_chain)
        pooled_mean = m_arr_X.mean(axis=0)
        pooled_var  = sm_arr_X.mean(axis=0) - pooled_mean ** 2
        pooled_std  = np.sqrt(np.maximum(pooled_var, 0.0))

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

        # --- Classical Gelman-Rubin R-hat ----------------------------------
        # Each pair = 1 "chain" of length N = 2 * n_sample_iters (2 systems
        # times the number of integrator iterations). running_means /
        # running_squared_means are the running averages of `test_fn(X)`
        # over those samples, so we feed them straight into compute_rhat.
        rhat = compute_rhat(m_arr_X, sm_arr_X, 2 * n_sample_iters)
        fields["rhat"]     = rhat.astype(np.float64)
        fields["rhat_max"] = float(np.max(rhat))
        fields["rhat_min"] = float(np.min(rhat))

        # --- Bootstrap SE estimates for grad/ESS and ESS/sec ---
        boot = bootstrap_ess_grad_stats(
            m_arr_X, sm_arr_X, n_per_system, ngradtot_per_chain,
            t_sample=t_sample, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
        fields.update({f"boot_{k}": v for k, v in boot.items()})
        # TOTAL throughput across all pairs.
        ess_avg_per_sec_total    = boot['ess_avg_per_sec']    * n_per_system
        ess_avg_per_sec_total_sd = boot['ess_avg_per_sec_sd'] * n_per_system
        ess_min_per_sec_total    = boot['ess_min_per_sec']    * n_per_system
        ess_min_per_sec_total_sd = boot['ess_min_per_sec_sd'] * n_per_system
        fields["boot_ess_avg_per_sec_total"]    = ess_avg_per_sec_total
        fields["boot_ess_avg_per_sec_total_sd"] = ess_avg_per_sec_total_sd
        fields["boot_ess_min_per_sec_total"]    = ess_min_per_sec_total
        fields["boot_ess_min_per_sec_total_sd"] = ess_min_per_sec_total_sd

        print(f"  d={d}  N={n_chains_total} ({_N_SHARDS_EFF} shards × "
              f"{chains_per_shard_raw}/shard, {n_per_system_per_shard}/system/shard)  "
              f"t_map={fields['t_map']:.2f}  t_hess={fields['t_hess']:.2f}  "
              f"t_adapt={t_adapt:.2f}  t_burnin={t_burnin:.2f}  "
              f"t_sample={t_sample:.2f}")
        print(f"  h={h:.4f}  n_burn/n_samp={n_burnin_iters}/{n_sample_iters}  "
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


# -----------------------------------------------------------------------------
# 3-way comparison (MAKLA vs NUTS vs Coupled MAKLA)
# -----------------------------------------------------------------------------
def joint_se(std_a, ess_a, std_b, ess_b, eps=1e-30):
    """Joint MC SE for the difference of two posterior-mean estimators.

    Same as bench_run_compare.joint_se -- uses pooled posterior variance
    (mean of std_a^2, std_b^2) so a degenerate one doesn't dominate.
    """
    var_pooled = 0.5 * (std_a ** 2 + std_b ** 2)
    return np.sqrt(var_pooled / np.maximum(ess_a, 1.0)
                   + var_pooled / np.maximum(ess_b, 1.0) + eps)


def _safe_geomean(values):
    arr = np.asarray([v for v in values if v > 0 and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(np.exp(np.mean(np.log(arr))))


def compare_3way(makla, nuts, cmakla, z_thresh=Z_THRESHOLD):
    common = sorted(set(makla) & set(nuts) & set(cmakla))
    print(f"\n========== 3-way posterior-mean discrepancy "
          f"(threshold |z| > {z_thresh}) ==========")
    print(f"{'model':50s} {'d':>3s}  "
          f"{'|z|MK-NU':>9s} {'|z|MK-CM':>9s} {'|z|NU-CM':>9s}  "
          f"{'#flagged':>8s}")
    print("-" * 100)

    n_flag_mn = n_flag_mc = n_flag_nc = 0
    n_dim_total = 0
    n_models_compared = 0

    for name in common:
        m, n, c = makla[name], nuts[name], cmakla[name]
        if not all("mean" in r for r in (m, n, c)):
            continue
        if not (m["mean"].shape == n["mean"].shape == c["mean"].shape):
            print(f"{name:50s}  shape mismatch -- skipping")
            continue
        d = int(m["d"])
        n_dim_total += d
        n_models_compared += 1

        se_mn = joint_se(m["std"], m["ess"], n["std"], n["ess"])
        se_mc = joint_se(m["std"], m["ess"], c["std"], c["ess"])
        se_nc = joint_se(n["std"], n["ess"], c["std"], c["ess"])

        z_mn = (m["mean"] - n["mean"]) / np.maximum(se_mn, 1e-30)
        z_mc = (m["mean"] - c["mean"]) / np.maximum(se_mc, 1e-30)
        z_nc = (n["mean"] - c["mean"]) / np.maximum(se_nc, 1e-30)

        flag_mn = int(np.sum(np.abs(z_mn) > z_thresh))
        flag_mc = int(np.sum(np.abs(z_mc) > z_thresh))
        flag_nc = int(np.sum(np.abs(z_nc) > z_thresh))
        n_flag_mn += flag_mn; n_flag_mc += flag_mc; n_flag_nc += flag_nc

        marker = "  <--" if (flag_mn + flag_mc + flag_nc) > 0 else ""
        total_flag = flag_mn + flag_mc + flag_nc
        print(f"{name:50s} {d:3d}  "
              f"{float(np.max(np.abs(z_mn))):9.2f} "
              f"{float(np.max(np.abs(z_mc))):9.2f} "
              f"{float(np.max(np.abs(z_nc))):9.2f}  "
              f"{total_flag:8d}{marker}")

    print(f"\n  Total flagged (model,dim) pairs across {n_dim_total} dims "
          f"in {n_models_compared} models:")
    print(f"    MAKLA   vs NUTS    : {n_flag_mn:4d}")
    print(f"    MAKLA   vs CMAKLA  : {n_flag_mc:4d}")
    print(f"    NUTS    vs CMAKLA  : {n_flag_nc:4d}")

    # ---- efficiency comparison ----
    print(f"\n========== Efficiency comparison ==========")
    print(f"{'metric':30s} {'MAKLA':>12s} {'NUTS':>12s} {'CMAKLA':>12s}")
    print("-" * 70)

    metrics = {
        "ESS_min  (geomean)":      ("ess_min",          False),
        "grad/ESS_max  (geomean)": ("grad_per_ess_max", False),
        "t_sample / sec (geomean)":("t_sample",         False),
    }
    # Derived metrics computed from per-model values:
    #   ESS_min / sec   = ess_min / t_sample   (higher is better)
    derived = {}
    for label, (m, n, c) in [
        ("MAKLA", (makla, None, None)),
        ("NUTS",  (None, nuts, None)),
        ("CMAKLA",(None, None, cmakla)),
    ]:
        pass

    def collect(npz_dict, field):
        return [float(npz_dict[name][field]) for name in common
                if "mean" in npz_dict.get(name, {}) and field in npz_dict.get(name, {})]

    def collect_ratio(npz_dict, num_field, den_field):
        out = []
        for name in common:
            r = npz_dict.get(name, {})
            if "mean" in r and num_field in r and den_field in r:
                num = float(r[num_field]); den = float(r[den_field])
                if den > 0:
                    out.append(num / den)
        return out

    # ESS_min
    es_makla  = collect(makla,  "ess_min")
    es_nuts   = collect(nuts,   "ess_min")
    es_cmakla = collect(cmakla, "ess_min")
    print(f"{'ESS_min  (geomean)':30s} "
          f"{_safe_geomean(es_makla):>12.1f} "
          f"{_safe_geomean(es_nuts):>12.1f} "
          f"{_safe_geomean(es_cmakla):>12.1f}")

    # grad/ESS (lower is better -- fewer grad evals per ESS unit)
    gpe_makla  = collect(makla,  "grad_per_ess_max")
    gpe_nuts   = collect(nuts,   "grad_per_ess_max")
    gpe_cmakla = collect(cmakla, "grad_per_ess_max")
    print(f"{'grad/ESS_max  (geomean)':30s} "
          f"{_safe_geomean(gpe_makla):>12.2f} "
          f"{_safe_geomean(gpe_nuts):>12.2f} "
          f"{_safe_geomean(gpe_cmakla):>12.2f}")

    # ESS_min / sec (higher is better)
    es_per_sec_makla  = collect_ratio(makla,  "ess_min", "t_sample")
    es_per_sec_nuts   = collect_ratio(nuts,   "ess_min", "t_sample")
    es_per_sec_cmakla = collect_ratio(cmakla, "ess_min", "t_sample")
    print(f"{'ESS_min / sec  (geomean)':30s} "
          f"{_safe_geomean(es_per_sec_makla):>12.1f} "
          f"{_safe_geomean(es_per_sec_nuts):>12.1f} "
          f"{_safe_geomean(es_per_sec_cmakla):>12.1f}")

    # t_sample (lower is better)
    ts_makla  = collect(makla,  "t_sample")
    ts_nuts   = collect(nuts,   "t_sample")
    ts_cmakla = collect(cmakla, "t_sample")
    print(f"{'t_sample (sec)  (geomean)':30s} "
          f"{_safe_geomean(ts_makla):>12.2f} "
          f"{_safe_geomean(ts_nuts):>12.2f} "
          f"{_safe_geomean(ts_cmakla):>12.2f}")


# -----------------------------------------------------------------------------
def main():
    per_model = {}
    n_ok = 0
    names = get_model_names()
    if SKIP_ODE:
        before = len(names)
        names = [n for n in names
                 if "hudson" not in n and "one_comp" not in n]
        print(f"[bench_coupled_makla] SKIP_ODE=1 -> {before}->{len(names)} models")
    if ONLY_MODELS:
        wanted = [s.strip() for s in ONLY_MODELS.split(",") if s.strip()]
        names = [n for n in names if any(w in n for w in wanted)]
        print(f"[bench_coupled_makla] BENCH_ONLY -> running {len(names)} models")
    if LIMIT > 0:
        names = names[:LIMIT]
        print(f"[bench_coupled_makla] BENCH_LIMIT={LIMIT} -> first {len(names)} models")
    print(f"[bench_coupled_makla] running {len(names)} models -> {NPZ_PATH}")

    for name in names:
        per_model[name] = run_one(name)
        if "error" not in per_model[name]:
            n_ok += 1
        save_npz(NPZ_PATH, per_model)   # incremental persist

    print(f"\nDone. {n_ok}/{len(names)} succeeded. NPZ: {NPZ_PATH}")

    # 3-way comparison if MAKLA & NUTS results exist
    if os.path.exists(MAKLA_NPZ) and os.path.exists(NUTS_NPZ):
        try:
            compare_3way(load_npz(MAKLA_NPZ),
                         load_npz(NUTS_NPZ),
                         load_npz(NPZ_PATH))
        except Exception as e:
            print(f"\n3-way comparison failed: {repr(e)[:300]}")
    else:
        miss = [p for p in (MAKLA_NPZ, NUTS_NPZ) if not os.path.exists(p)]
        print(f"\nSkipping 3-way comparison: missing {', '.join(miss)}")


if __name__ == "__main__":
    main()
