"""Benchmark COUPLED MALA on all 45 models with phase-precise timing.

This file mirrors `bench_coupled_makla.py` for direct head-to-head
comparison between coupled MAKLA (kinetic Langevin, OU coupling) and
coupled MALA (overdamped Langevin). Same Hessian-preconditioned coords,
same h-adaptation, same diffusion-time semantics, same chain-count
strategy (CHAIN_MULT * d per shard), same independent-shards parallelism.

Pipeline per model:
  PSO + trust-ncg MAP ─► Hessian eigendecomp (rescaled coords) ─►
  step-size adaptation (h shrinks until acc >= 1 - h/16) ─►
  burnin (coupled_mala_jaxrun)  ─► sampling (coupled_mala_jaxrun)

Coupling: each iter propagates beta1 with chol(cov(beta2)+eI), then
beta2 with chol(cov(beta1_new)+eI). With `mesh` set, each shard runs
its own independent coupled MALA on its ensemble pair (no cross-shard
collectives — same independent-shards pattern as bench_coupled_makla).

Differences from bench_coupled_makla.py:
  * Uses `init_coupled_mala` / `coupled_mala_jaxrun`.
  * No OU friction (γ) -- MALA has no momentum.
  * No leapfrog steps -- one Langevin step per iter.
  * No 3-way comparison block at the end (saved as a separate post-run script).

OUTPUT: bench_coupled_mala.npz with the same field schema as
bench_coupled_makla.npz.
"""

import os
import time

# bench_common sets XLA_FLAGS before importing jax.
from bench_common import (
    fmt_metric, block, bootstrap_ess_grad_stats, compute_rhat, constrained_dim,
    flatten_constrained, get_chain_mesh, get_model_names, hessian_precondition,
    load_model, make_rescaled, process_ess, pso_trust_ncg_map,
    save_npz, time_call,
)

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax import random

from source.Samplers import init_coupled_mala, coupled_mala_jaxrun


# -- hyperparameters (aligned with bench_coupled_makla.py for direct comparability)
BURNIN_TIME       = float(os.environ.get("BENCH_BURNIN_TIME", 2000))
SAMPLE_TIME       = float(os.environ.get("BENCH_SAMPLE_TIME", 8000))
EPS_REG           = float(os.environ.get("BENCH_EPS", 1e-6))  # cov + eps*I regularisation
INIT_NOISE        = 1.0                                        # match bench_makla
CHAIN_MULT        = int(os.environ.get("BENCH_CHAIN_MULT",  8)) # PER-SHARD chain count = CHAIN_MULT * d
N_SHARDS          = int(os.environ.get("BENCH_N_SHARDS",    14)) # number of independent groups
INDEPENDENT_SHARDS = bool(int(os.environ.get("BENCH_INDEPENDENT_SHARDS", 1)))
BOOTSTRAP_B       = int(os.environ.get("BENCH_BOOTSTRAP_B",    200))
BOOTSTRAP_SEED    = int(os.environ.get("BENCH_BOOTSTRAP_SEED", 0))

# h-adaptation
H_START           = float(os.environ.get("BENCH_H_START",          0.6))
H_DECREASE_FACTOR = float(os.environ.get("BENCH_H_DECREASE_FACTOR", 0.8))
H_LO              = float(os.environ.get("BENCH_H_LO",             0.001))
TARGET_FACTOR     = float(os.environ.get("BENCH_TARGET_FACTOR",   16.0))
# Fixed acceptance-rate target (e.g. 0.574 for the MALA fixed-acc variant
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
TRIAL_BURNIN_TIME = 200
TRIAL_SAMPLE_TIME = 400
MAX_TRIES         = 30


def _steps_for_time(time_units, h):
    import math
    return max(1, int(math.ceil(time_units / h)))


# I/O and scoping
NPZ_PATH    = os.environ.get("BENCH_NPZ", "bench_coupled_mala.npz")
SKIP_ODE    = int(os.environ.get("BENCH_SKIP_ODE", 0))
ONLY_MODELS = os.environ.get("BENCH_ONLY", "")
LIMIT       = int(os.environ.get("BENCH_LIMIT", 0))


_MESH = get_chain_mesh(min(N_SHARDS, len(jax.devices()))) if INDEPENDENT_SHARDS else None
_N_SHARDS_EFF = _MESH.devices.size if _MESH is not None else 1

print(f"[bench_coupled_mala] jax {jax.__version__}, devices={len(jax.devices())}, "
      f"INDEPENDENT_SHARDS={INDEPENDENT_SHARDS}, n_shards={_N_SHARDS_EFF}")


def init_chains(y0, n_chains_total, key, init_noise=INIT_NOISE):
    """Initial chain positions in Y coords: y0 + N(0, I) * init_noise."""
    d = y0.shape[-1]
    noise = random.normal(key, shape=[n_chains_total, d]) * init_noise
    return y0.reshape([1, d]) + noise


def reset_state(state, xstart, val_and_grad, key, h):
    """Return a new state with chains reset to xstart and a fresh h.

    Mirrors bench_coupled_makla.reset_state but without `m1`/`m2`
    (MALA has no momentum) and without the `cached_kick` form (MALA
    caches raw `cached_grad`).
    """
    N = xstart.shape[0]
    n_per = N // 2
    beta1 = xstart[:n_per]
    beta2 = xstart[n_per:N]
    cv1, cg1 = val_and_grad(beta1)
    cv2, cg2 = val_and_grad(beta2)
    return {
        **state,
        'beta1': beta1, 'beta2': beta2,
        'beta':  jnp.concatenate([beta1, beta2], axis=0),
        'cached_vals1': cv1, 'cached_vals2': cv2,
        'cached_grad1': cg1, 'cached_grad2': cg2,
        'rng_key': key, 'h': h,
    }


def adapt_h(state0, xstart, val_and_grad, key):
    """Geometric-ladder h-adaptation matching bench_coupled_makla.adapt_h."""
    keys_iter = iter(random.split(key, MAX_TRIES + 5))

    def trial(h):
        n_burn = _steps_for_time(TRIAL_BURNIN_TIME, h)
        n_samp = _steps_for_time(TRIAL_SAMPLE_TIME, h)
        s = reset_state(state0, xstart, val_and_grad, next(keys_iter), h)
        t0 = time.perf_counter()
        s, _, _, _ = coupled_mala_jaxrun(s, num_iters=n_burn, is_burnin=True)
        s, _, _, accept = coupled_mala_jaxrun(s, num_iters=n_samp)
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

    return h / H_DECREASE_FACTOR, n_trials, t_total, last_acc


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
        rescaled_nlp, _ = make_rescaled(jit_nlp, dim_tf, d)
        fields["t_hess"] = time.perf_counter() - t0

        # --- chain count (PER SHARD: CHAIN_MULT * d, rounded up to even) ---
        chains_per_shard_raw = CHAIN_MULT * d
        if chains_per_shard_raw % 2 == 1:
            chains_per_shard_raw += 1
        n_chains_total = _N_SHARDS_EFF * chains_per_shard_raw
        n_per_system   = n_chains_total // 2
        n_per_system_per_shard = chains_per_shard_raw // 2
        fields["n_chains_total"]      = n_chains_total
        fields["n_per_system"]        = n_per_system
        fields["n_shards"]            = _N_SHARDS_EFF
        fields["n_per_system_shard"]  = n_per_system_per_shard

        # --- functions in RESCALED Y coords ---
        def logdensity_fn(y):
            return -rescaled_nlp(y)
        vlpost = jax.jit(jax.vmap(logdensity_fn))
        vgrad  = jax.jit(jax.vmap(jax.grad(logdensity_fn)))
        val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(logdensity_fn)))

        # --- test_fn: chain state Y -> flattened CONSTRAINED X --------------
        con_dim = constrained_dim(module)
        def test_fn_y(y):
            x_unc = (y.reshape([1, d]) @ dim_tf).reshape([d,])
            return flatten_constrained(module.constrain_params(x_unc))
        fields["constrained_dim"] = con_dim

        # --- chain init in Y coords ---
        y0 = (x0.reshape([1, d]) @ inv_dim_tf).reshape([d,])
        init_key = random.key(7919)
        adapt_key, run_key = random.split(init_key, 2)
        ystart = init_chains(y0, n_chains_total, init_key)

        # --- build the coupled MALA state ONCE ---
        # Each of N_SHARDS_EFF devices runs its OWN coupled MALA (own pair
        # of ensembles, own local cov, own per-shard PRNG key) via the
        # mesh-shard_map path. test_fn is baked into the JIT'd kernel so
        # running stats are accumulated in CONSTRAINED-X coords directly.
        state0 = init_coupled_mala(
            init_key, vlpost, vgrad, ystart,
            h=H_START, lr_accept_ratio=0.75,
            C_init=1.0, e=EPS_REG,
            mesh=_MESH,
            vectorized_val_and_grad=val_and_grad,
            test_fn=test_fn_y, test_dim=con_dim,
        )

        # --- step-size adaptation ---
        h, n_tries, t_adapt, mean_acc_adapt = adapt_h(
            state0, ystart, val_and_grad, adapt_key)
        fields["chosen_h"]       = h
        fields["adapt_tries"]    = n_tries
        fields["t_adapt"]        = t_adapt
        fields["adapt_last_acc"] = mean_acc_adapt

        # --- final state at chosen h, fresh chains, JIT pre-warm ---
        state = reset_state(state0, ystart, val_and_grad, run_key, h)
        state, _, _, _ = coupled_mala_jaxrun(state, num_iters=1, is_burnin=True)
        block(state['beta1'])

        n_burnin_iters = _steps_for_time(BURNIN_TIME, h)
        n_sample_iters = _steps_for_time(SAMPLE_TIME, h)
        fields["n_burnin_steps"] = n_burnin_iters
        fields["n_sample_steps"] = n_sample_iters

        # --- timed burnin ---
        t0 = time.perf_counter()
        state, _, _, _ = coupled_mala_jaxrun(state, num_iters=n_burnin_iters, is_burnin=True)
        block(state['beta1'])
        t_burnin = time.perf_counter() - t0
        fields["t_burnin"] = t_burnin

        # --- timed sample ---
        t0 = time.perf_counter()
        state, run_means, run_sq_means, run_accept = coupled_mala_jaxrun(
            state, num_iters=n_sample_iters)
        block(run_means); block(run_sq_means); block(run_accept)
        t_sample = time.perf_counter() - t0
        fields["t_sample"] = t_sample
        fields["mean_acc"] = float(jnp.asarray(run_accept))

        # --- ESS + posterior mean / std in CONSTRAINED X coords ---
        # Coupled MALA does 1 grad eval per system per iter -> 2 grads per
        # coupled-iter total. Match coupled_makla bookkeeping (per-pair).
        ngradtot_per_chain = float(2 * n_sample_iters)
        fields["ngradtot_per_chain"] = ngradtot_per_chain

        m_arr_X  = np.asarray(run_means)
        sm_arr_X = np.asarray(run_sq_means)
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

        rhat = compute_rhat(m_arr_X, sm_arr_X, 2 * n_sample_iters)
        fields["rhat"]     = rhat.astype(np.float64)
        fields["rhat_max"] = float(np.max(rhat))
        fields["rhat_min"] = float(np.min(rhat))

        boot = bootstrap_ess_grad_stats(
            m_arr_X, sm_arr_X, n_per_system, ngradtot_per_chain,
            t_sample=t_sample, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
        fields.update({f"boot_{k}": v for k, v in boot.items()})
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


def main():
    per_model = {}
    n_ok = 0
    names = get_model_names()
    if SKIP_ODE:
        before = len(names)
        names = [n for n in names if "hudson" not in n and "one_comp" not in n]
        print(f"[bench_coupled_mala] SKIP_ODE -> {before}->{len(names)} models")
    if ONLY_MODELS:
        wanted = [s.strip() for s in ONLY_MODELS.split(",") if s.strip()]
        names = [n for n in names if any(w in n for w in wanted)]
        print(f"[bench_coupled_mala] BENCH_ONLY filter -> {len(names)} models")
    if LIMIT > 0:
        names = names[:LIMIT]
        print(f"[bench_coupled_mala] BENCH_LIMIT={LIMIT} -> {len(names)} models")
    for name in names:
        per_model[name] = run_one(name)
        if "error" not in per_model[name]:
            n_ok += 1
        save_npz(NPZ_PATH, per_model)
    print(f"\nDone. {n_ok}/{len(names)} succeeded. NPZ: {NPZ_PATH}")


if __name__ == "__main__":
    main()
