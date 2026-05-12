"""Benchmark NUTS (latest variant: dual-averaging step-size only, identity
mass matrix, on Hessian-preconditioned coords) on all 45 models with
phase-precise timing.

Pipeline per model:
  PSO + trust-ncg MAP ─► Hessian eigendecomposition (rescaled coords) ─►
  dual-averaging step-size adaptation (identity inverse-mass)         ─►
  burnin (vmap NUTS scan)  ─►  sampling (vmap NUTS scan)

Each phase is timed separately with `time_call` (which `block_until_ready`s
on the output). Burnin and sample scans are pre-warmed with a 1-iter scan
to exclude JIT compile time from the reported phase timings.

All per-model results saved into a single `bench_nuts.npz`.
"""

import os
import time

# Import bench_common FIRST -- it sets XLA_FLAGS before jax import, which is
# required for multi-device CPU shard_map.
from bench_common import (
    block, compute_rhat, constrained_dim,
    flatten_constrained, fmt_metric, get_chain_mesh, get_model_names,
    hessian_precondition, bootstrap_ess_grad_stats, load_model, make_rescaled,
    process_ess, pso_trust_ncg_map, save_npz, shard_chain_axis, time_call,
)

import jax
# Precision is set by bench_common via `BENCH_USE_X64`; do not override here.

import jax.numpy as jnp
import numpy as np
from jax import random
from jax.experimental.shard_map import shard_map
from jax.sharding import PartitionSpec as P

import blackjax
from blackjax.adaptation.step_size import dual_averaging_adaptation


# -- hyperparameters (match the latest NUTS cell `nutsdastep` in the notebook).
# PAR_RUNS and skip-ODE can be overridden via env vars for ad-hoc tests.
PAR_RUNS         = int(os.environ.get("BENCH_PAR_RUNS", 140))
NUM_WARMUP       = int(os.environ.get("BENCH_NUM_WARMUP",     2000))
NUTS_BURNIN      = int(os.environ.get("BENCH_NUTS_BURNIN",    2000))
NUTS_NUM_SAMPS   = int(os.environ.get("BENCH_NUTS_NUM_SAMPS", 8000))
INIT_NOISE       = float(os.environ.get("BENCH_INIT_NOISE", 0.0))
BOOTSTRAP_B      = int(os.environ.get("BENCH_BOOTSTRAP_B",    200))
BOOTSTRAP_SEED   = int(os.environ.get("BENCH_BOOTSTRAP_SEED", 0))

# Optional chunking of the burn-in / sample fori_loops. With chunk_size = 0
# (the default) burn-in runs as a single fori_loop of NUTS_BURNIN iters and
# sample as a single fori_loop of NUTS_NUM_SAMPS iters. With a positive
# chunk size, each phase is split into chunks of that many iters; the chain
# state is threaded across chunks and the running stats (mean, sqmean, mean
# acceptance) are merged in Python by weighted average. This bounds peak
# device memory at the per-chunk fori_loop's footprint, which is essential
# at high d when XLA's allocator cannot recycle per-step NUTS trajectory
# buffers within a long loop. Set BENCH_FORILOOP_CHUNK_SIZE=1000 (or
# similar) on memory-tight cells.
FORILOOP_CHUNK_SIZE = int(os.environ.get("BENCH_FORILOOP_CHUNK_SIZE", 0))

# --- NUTS tree-size caps (CLI via env vars) ---
# BENCH_NUTS_MAX_DOUBLINGS    : cap on NUTS tree expansion. BlackJAX default 10
#                                allows up to 2^10 = 1024 leapfrog steps per iter.
#                                For poorly-preconditioned models (e.g. vanilla
#                                NUTS on high-d correlated posteriors) the early
#                                warmup iters can hit this cap repeatedly and
#                                stall warmup for many minutes. Lower cap (e.g.
#                                7 -> max 128 leapfrogs) bounds the worst case.
# BENCH_NUTS_DIVERG_THRESHOLD : energy-error threshold for divergence detection;
#                                trajectories with |delta_energy| > threshold
#                                stop expanding immediately. BlackJAX default 1000.
NUTS_MAX_DOUBLINGS    = int(  os.environ.get("BENCH_NUTS_MAX_DOUBLINGS",    10))
NUTS_DIVERG_THRESHOLD = float(os.environ.get("BENCH_NUTS_DIVERG_THRESHOLD", 1000.0))

# --- NUTS variant selection (CLI via env vars) ---
# BENCH_NUTS_PRECOND :  'hess'    -> run on Hessian-rescaled log posterior
#                                    (chain state in Y = X @ inv_dim_tf coords)
#                       'vanilla' -> run on the raw log posterior in original
#                                    unconstrained X coords (no Hessian rescaling)
# BENCH_NUTS_WARMUP  :  'da'           -> dual-averaging step-size only,
#                                          identity inverse mass matrix (current default)
#                       'window_diag'  -> BlackJAX window_adaptation with diagonal
#                                          mass matrix (Stan-style)
#                       'window_full'  -> window_adaptation with FULL (dense) mass matrix
NUTS_PRECOND = os.environ.get("BENCH_NUTS_PRECOND", "hess")
NUTS_WARMUP  = os.environ.get("BENCH_NUTS_WARMUP",  "da")
if NUTS_PRECOND not in ("hess", "vanilla"):
    raise ValueError(f"BENCH_NUTS_PRECOND must be 'hess' or 'vanilla', got {NUTS_PRECOND!r}")
if NUTS_WARMUP not in ("da", "window_diag", "window_full"):
    raise ValueError(f"BENCH_NUTS_WARMUP must be 'da' / 'window_diag' / 'window_full', got {NUTS_WARMUP!r}")
TARGET_ACC       = 0.8
INIT_STEP_SIZE_FN = lambda d: d ** (-1.0 / 4.0)
SKIP_ODE         = int(os.environ.get("BENCH_SKIP_ODE", 0))
LIMIT            = int(os.environ.get("BENCH_LIMIT", 0))
ONLY_MODELS      = os.environ.get("BENCH_ONLY", "")

NPZ_PATH = os.environ.get("BENCH_NPZ", "bench_nuts.npz")


# Chain-parallelism mesh. PAR_RUNS=140 / 14 devices = 10 chains per device.
_MESH = get_chain_mesh()
_N_SHARDS = _MESH.devices.size
if PAR_RUNS % _N_SHARDS != 0:
    divisors = [d for d in range(1, _N_SHARDS + 1) if PAR_RUNS % d == 0]
    _N_SHARDS = max(divisors)
    _MESH = get_chain_mesh(_N_SHARDS)
_PAR_PER_SHARD = PAR_RUNS // _N_SHARDS
print(f"[bench_nuts] n_devices={len(jax.devices())}  "
      f"shards={_N_SHARDS}  par_per_shard={_PAR_PER_SHARD}")


def tune_window_adaptation(logdensity, d, y0, warmup_key, is_diag):
    """BlackJAX `window_adaptation` (Stan-style 3-phase warmup).

    Adapts BOTH the step size (dual-averaging) AND the inverse mass matrix
    (diagonal if `is_diag=True`, full dense matrix otherwise) over `NUM_WARMUP`
    iterations.

    Returns (step_size, t_total, mean_acc, inv_mass, last_position) --
    same signature as `tune_step_size`. `last_position` is the chain
    state at the end of warmup; passing it forward as the sample-phase
    chain seed (instead of resetting to MAP) avoids the high-d failure
    mode where `(h, M)` were tuned to the typical set but MAP sits in a
    stiff region that diverges leapfrog at iter 1.
    """
    warmup = blackjax.window_adaptation(
        blackjax.nuts, logdensity,
        is_mass_matrix_diagonal=is_diag,
        target_acceptance_rate=TARGET_ACC,
        progress_bar=False,
        # `extra_parameters` are forwarded to the kernel-call -- so we can
        # cap `max_num_doublings` here. `divergence_threshold` is a
        # `build_kernel` arg and is NOT exposed via window_adaptation; it
        # stays at the BlackJAX default (1000) inside the warmup.
        max_num_doublings=NUTS_MAX_DOUBLINGS,
    )

    @jax.jit
    def _run(key, init_pos):
        return warmup.run(key, init_pos, num_steps=NUM_WARMUP)

    # Warm up JIT with a tiny call (1 step), so the timed run is steady-state.
    # window_adaptation re-traces per `num_steps`, so we just time the full call.
    t0 = time.perf_counter()
    (last_state, params), info = _run(warmup_key, y0)
    block(last_state.position)
    t = time.perf_counter() - t0

    step_size = float(params['step_size'])
    inv_mass  = jnp.asarray(params['inverse_mass_matrix'])
    # AdaptationInfo wraps the inner NUTSInfo as `.info`, which has
    # `acceptance_rate` of shape (num_steps,). Average over the run.
    mean_acc = float(jnp.mean(jnp.asarray(info.info.acceptance_rate)))
    return step_size, t, mean_acc, inv_mass, last_state.position


def tune_step_size(logdensity, d, y0, warmup_key):
    """Run dual-averaging step-size tuning with identity mass matrix.

    Returns (tuned_step_size, t_total, mean_acc_during_tuning, inv_mass,
             last_position). `last_position` is the chain state at the
             end of adaptation; see `tune_window_adaptation` for why we
             pass it forward instead of resetting to MAP.
    """
    inv_mass = jnp.ones(d)
    # `build_kernel` accepts only `integrator` and `divergence_threshold`;
    # `max_num_doublings` is a runtime kwarg of the kernel itself.
    nuts_kernel = blackjax.nuts.build_kernel(
        divergence_threshold=NUTS_DIVERG_THRESHOLD,
    )
    da_init, da_update, da_final = dual_averaging_adaptation(target=TARGET_ACC)

    state0 = blackjax.nuts.init(y0, logdensity)
    da0 = da_init(INIT_STEP_SIZE_FN(d))

    def _tune_step(carry, k):
        st, da = carry
        st, info = nuts_kernel(k, st, logdensity,
                               jnp.exp(da.log_step_size), inv_mass,
                               max_num_doublings=NUTS_MAX_DOUBLINGS)
        da = da_update(da, info.acceptance_rate)
        return (st, da), info.acceptance_rate

    @jax.jit
    def _run(state, da, keys):
        return jax.lax.scan(_tune_step, (state, da), keys)

    keys = random.split(warmup_key, NUM_WARMUP)
    # warm up JIT
    _ = _run(state0, da0, keys[:1]); block(_)
    # timed adaptation
    t0 = time.perf_counter()
    (state, da_state), accs = _run(state0, da0, keys)
    block(state.position)
    t = time.perf_counter() - t0
    return float(da_final(da_state)), t, float(jnp.mean(accs)), inv_mass, state.position


def make_nuts_runner(logdensity, step_size, inv_mass, par_runs, d, dim_tf,
                      mesh, par_per_shard, *, test_fn, test_dim):
    """Build NUTS runners that run under shard_map.

    `test_fn(y)` maps the chain state (rescaled coords) to the
    `test_dim`-vector of statistics whose ESS we want to track. By default
    callers should pass:
        test_fn = lambda y: flatten_constrained(module.constrain_params(y @ dim_tf))
    so that ESS is computed in CONSTRAINED parameter space (matching what
    Stan/CmdStan write to their CSV columns).
    """
    nuts = blackjax.nuts(
        logdensity, step_size=step_size, inverse_mass_matrix=inv_mass,
        max_num_doublings=NUTS_MAX_DOUBLINGS,
        divergence_threshold=NUTS_DIVERG_THRESHOLD,
    )
    vmap_step = jax.vmap(jax.jit(nuts.step))
    vmap_test = jax.vmap(test_fn)

    # Single body function used for BOTH burnin and sampling. Always
    # accumulates the running first/second moments of the test function and
    # the running acceptance probability; the burnin caller discards these
    # outputs. Using one compiled function for both phases avoids holding
    # two JIT cache entries in memory simultaneously, which previously
    # caused a transient peak at the burnin->sample handoff that triggered
    # OOM on the larger cells (e.g. nuts_van_wnd_full × Mth at d=394).
    def _step_body(i, carry):
        state, ng, key, mean_acc, sqmean_acc, acc_run = carry
        key, step_key = random.split(key)
        keys = random.split(step_key, par_per_shard)
        state, info = vmap_step(keys, state)
        ng = ng + info.num_integration_steps
        x = vmap_test(state.position)
        mean_acc = mean_acc + x
        sqmean_acc = sqmean_acc + x ** 2
        # `info.acceptance_rate` is the slice acceptance probability of the
        # selected NUTS proposal (per chain, per iter). Same statistic as
        # Stan's `accept_stat__`.
        acc_run = acc_run + info.acceptance_rate
        return (state, ng, key, mean_acc, sqmean_acc, acc_run)

    def _run_inner(initial_state, n_iters, key):
        key = key[0]
        ng0 = jnp.zeros(par_per_shard)
        m0  = jnp.zeros((par_per_shard, test_dim))
        sm0 = jnp.zeros((par_per_shard, test_dim))
        a0  = jnp.zeros(par_per_shard)
        (state, ng, key, mean_acc, sqmean_acc, acc_run) = jax.lax.fori_loop(
            0, n_iters, _step_body,
            (initial_state, ng0, key, m0, sm0, a0),
        )
        n = jnp.maximum(n_iters, 1)
        return state, ng, key[None], mean_acc / n, sqmean_acc / n, acc_run / n

    # Shard specs: NUTS state is a pytree whose leaves are chain-batched;
    # n_iters is a broadcast scalar; keys are sharded (one key per shard).
    state_spec = jax.tree_util.tree_map(lambda _: P('chain'), nuts.init(
        jnp.zeros(d), ))
    in_specs  = (state_spec, P(), P('chain'))
    out_specs = (state_spec, P('chain'), P('chain'),
                 P('chain'), P('chain'), P('chain'))

    run_inner = jax.jit(shard_map(
        _run_inner, mesh=mesh,
        in_specs=in_specs, out_specs=out_specs, check_rep=False,
    ))

    # Backward-compatible: `run_one` calls run_burnin and run_sample. Both
    # now point at the same compiled function, so the second invocation
    # is a JIT cache hit (no recompile, no transient memory spike).
    return nuts, run_inner, run_inner


def _chunked_run(run_fn, initial_state, total_iters, keys, chunk_size):
    """Run `run_fn` (the unified inner kernel) over `total_iters` iterations.

    With chunk_size <= 0 or chunk_size >= total_iters, dispatches a single
    fori_loop of `total_iters` iters (the legacy behaviour, lowest dispatch
    overhead, highest peak memory).

    With a positive chunk_size smaller than total_iters, the call is split
    into ceil(total_iters / chunk_size) chunks. State and PRNG keys are
    threaded across chunks. Running stats (`mean_acc`, `sqmean_acc`,
    `acc_run`) returned by each chunk are per-chunk averages over that
    chunk's iters; we merge them in Python by weighting each chunk by its
    iter count and dividing by the grand total. The per-chain cumulative
    grad-eval counter `ng` is summed across chunks. After each chunk we
    `block` on the new state to force device sync, which releases the
    chunk's transient device buffers before the next chunk starts -- the
    whole point of chunking.

    Returns a 6-tuple in the same shape as a single big call:
      (state, ng, keys, mean_acc, sqmean_acc, acc_run).
    """
    if chunk_size <= 0 or chunk_size >= total_iters:
        return run_fn(initial_state, total_iters, keys)

    state = initial_state
    keys_now = keys
    total_ng = None
    weighted_mean = weighted_sqmean = weighted_acc = None
    n_done = 0
    while n_done < total_iters:
        n = min(chunk_size, total_iters - n_done)
        out = run_fn(state, n, keys_now)
        state, ng, keys_now, mean_chunk, sqmean_chunk, acc_chunk = out
        block(state)   # force device sync; releases this chunk's transient buffers
        if total_ng is None:
            total_ng       = ng
            weighted_mean  = mean_chunk * n
            weighted_sqmean = sqmean_chunk * n
            weighted_acc   = acc_chunk * n
        else:
            total_ng        = total_ng + ng
            weighted_mean   = weighted_mean   + mean_chunk * n
            weighted_sqmean = weighted_sqmean + sqmean_chunk * n
            weighted_acc    = weighted_acc    + acc_chunk * n
        n_done += n

    return (state, total_ng, keys_now,
            weighted_mean   / total_iters,
            weighted_sqmean / total_iters,
            weighted_acc    / total_iters)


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

        # --- Hessian preconditioning (only for NUTS_PRECOND='hess') ---
        # 'hess'    : chain runs in Y = X @ inv_dim_tf coords; logdensity = -nlp(y @ dim_tf)
        # 'vanilla' : chain runs in X coords directly; logdensity = -nlp(x)
        t0 = time.perf_counter()
        if NUTS_PRECOND == "hess":
            dim_tf, inv_dim_tf = hessian_precondition(x0, hess_nlp)
            block(dim_tf); block(inv_dim_tf)
            rescaled_nlp, _ = make_rescaled(jit_nlp, dim_tf, d)
            logdensity = lambda y: -rescaled_nlp(y)
            chain_init = (x0.reshape([1, d]) @ inv_dim_tf).reshape([d,])
        else:  # vanilla
            dim_tf = jnp.eye(d)
            inv_dim_tf = jnp.eye(d)
            logdensity = lambda x: -jit_nlp(x)
            chain_init = x0
        fields["t_hess"] = time.perf_counter() - t0
        fields["nuts_precond"] = NUTS_PRECOND
        fields["nuts_warmup"]  = NUTS_WARMUP

        key = random.key(int(os.environ.get("BENCH_SEED", 347889)))
        warmup_key, init_key, burnin_key, sample_key = random.split(key, 4)
        y0 = chain_init   # name kept for downstream consistency

        # --- Warmup / adaptation (4 selectable variants) ---
        if NUTS_WARMUP == "da":
            step_size, t_adapt, adapt_acc, inv_mass, warmup_last = tune_step_size(
                logdensity, d, y0, warmup_key)
        elif NUTS_WARMUP == "window_diag":
            step_size, t_adapt, adapt_acc, inv_mass, warmup_last = tune_window_adaptation(
                logdensity, d, y0, warmup_key, is_diag=True)
        else:  # window_full
            step_size, t_adapt, adapt_acc, inv_mass, warmup_last = tune_window_adaptation(
                logdensity, d, y0, warmup_key, is_diag=False)
        fields["tuned_step_size"] = step_size
        fields["t_adapt"]         = t_adapt
        fields["adapt_last_acc"]  = adapt_acc
        fields["inv_mass_shape"]  = str(jnp.asarray(inv_mass).shape)
        print(f"  [warmup] mode={NUTS_WARMUP}  t_adapt={t_adapt:.1f}s  "
              f"step_size={step_size:.4f}  acc={adapt_acc:.3f}  "
              f"inv_mass_shape={fields['inv_mass_shape']}", flush=True)

        # --- build the NUTS sampler at the tuned step size ---
        # test_fn maps the chain state to flattened CONSTRAINED X coords.
        # In 'hess' mode, chain state is Y -> x_unc = y @ dim_tf -> constrain.
        # In 'vanilla' mode, chain state is x_unc directly -> constrain.
        con_dim = constrained_dim(module)
        def _test_fn(state):
            x_unc = (state.reshape([1, d]) @ dim_tf).reshape([d,])
            return flatten_constrained(module.constrain_params(x_unc))
        fields["constrained_dim"] = con_dim
        nuts, run_burnin, run_sample = make_nuts_runner(
            logdensity, step_size, inv_mass, PAR_RUNS, d, dim_tf,
            _MESH, _PAR_PER_SHARD,
            test_fn=_test_fn, test_dim=con_dim)

        # Chain init: WARMUP-FINAL position + INIT_NOISE * unit-Gaussian
        # noise scaled by the ADAPTED posterior stdev (sqrt of inv_mass
        # diag). Seeding the 140 sample chains at the warmup-final state
        # (rather than discarding it and resetting to MAP) avoids the
        # high-d failure mode where (h, M) tuned to the typical set
        # diverge the leapfrog at iter 1 from MAP -- previously this
        # caused every NUTS proposal to be rejected at tree depth 0 on
        # 2pl_irt (d=531) for vanilla, hess+window-diag, and
        # hess+window-full. INIT_NOISE * sqrt(inv_mass diag) adds a
        # ~1-stdev cloud around that seed (essentially a no-op when
        # INIT_NOISE=0, which is the default to match CmdStan).
        if jnp.asarray(inv_mass).ndim == 1:
            init_scale = jnp.sqrt(jnp.asarray(inv_mass))            # (d,) diag
        else:
            init_scale = jnp.sqrt(jnp.diag(jnp.asarray(inv_mass)))  # (d,) from full
        ystart = (jnp.ones([PAR_RUNS, 1]) @ warmup_last.reshape([1, d])
                  + random.normal(init_key, shape=[PAR_RUNS, d])
                    * INIT_NOISE * init_scale[None, :])
        initial_states = jax.vmap(nuts.init)(ystart)
        # Shard state leaves across devices.
        initial_states = jax.tree_util.tree_map(
            lambda a: shard_chain_axis(a, _MESH), initial_states)
        # Per-shard keys (one per shard) so each shard has independent randomness.
        burnin_shard_keys = shard_chain_axis(
            random.split(burnin_key, _N_SHARDS), _MESH)
        sample_shard_keys = shard_chain_axis(
            random.split(sample_key, _N_SHARDS), _MESH)

        # --- pre-warm the unified kernel with a 1-iter dummy call. Burnin
        # and sample now share a single compiled function (see make_nuts_runner)
        # so a single warm-up suffices and we hold only one JIT cache entry.
        _ = run_burnin(initial_states, 1, burnin_shard_keys); block(_)

        # --- timed burnin (unified kernel returns 6 values; discard the
        # running-stat outputs from the burnin call). Optionally chunked
        # via FORILOOP_CHUNK_SIZE to bound peak device memory; see
        # `_chunked_run` for semantics. ---
        if FORILOOP_CHUNK_SIZE > 0 and FORILOOP_CHUNK_SIZE < NUTS_BURNIN:
            print(f"  [burnin] chunked: {NUTS_BURNIN} iters in chunks of {FORILOOP_CHUNK_SIZE}", flush=True)
        (state_post_burnin, _, _, _, _, _), t_burnin = time_call(
            _chunked_run, run_burnin, initial_states, NUTS_BURNIN,
            burnin_shard_keys, FORILOOP_CHUNK_SIZE)
        fields["t_burnin"] = t_burnin
        print(f"  [burnin] t_burnin={t_burnin:.1f}s  ({NUTS_BURNIN} NUTS iters)", flush=True)

        # --- timed sample (also optionally chunked) ---
        if FORILOOP_CHUNK_SIZE > 0 and FORILOOP_CHUNK_SIZE < NUTS_NUM_SAMPS:
            print(f"  [sample] chunked: {NUTS_NUM_SAMPS} iters in chunks of {FORILOOP_CHUNK_SIZE}", flush=True)
        (state_post_sample, no_grads, _, mean_acc, sqmean_acc, sample_acc_run), t_sample = time_call(
            _chunked_run, run_sample, state_post_burnin, NUTS_NUM_SAMPS,
            sample_shard_keys, FORILOOP_CHUNK_SIZE)
        fields["t_sample"] = t_sample
        ngradtot_per_chain = float(jnp.mean(no_grads))
        fields["ngradtot_per_chain"] = ngradtot_per_chain
        fields["grads_per_iter"]     = ngradtot_per_chain / NUTS_NUM_SAMPS
        # Sampling-phase mean acceptance probability (slice acceptance of
        # the selected NUTS proposal). Same statistic as Stan's
        # `accept_stat__`. `sample_acc_run` is per-chain mean over the
        # NUTS_NUM_SAMPS sampling iterations.
        # `mean_acc_min` / `mean_acc_max` give the per-chain spread, useful
        # for detecting heterogeneous behaviour across the 140 chains
        # (e.g. some chains stuck near their mode at ~0 acceptance while
        # others mix at the warmup target).
        sample_acc_per_chain   = np.asarray(sample_acc_run, dtype=np.float64)
        fields["mean_acc"]     = float(np.mean(sample_acc_per_chain))
        fields["mean_acc_min"] = float(np.min(sample_acc_per_chain))
        fields["mean_acc_max"] = float(np.max(sample_acc_per_chain))
        print(f"  [sample] t_sample={t_sample:.1f}s  ({NUTS_NUM_SAMPS} NUTS iters, "
              f"~{fields['grads_per_iter']:.1f} grads/iter, "
              f"mean_acc={fields['mean_acc']:.3f})", flush=True)

        # --- ESS + posterior mean/std + classical R-hat ---
        # No sample storage / no Vehtari R-hat — just running accumulators.
        # The running accumulators are already in the original unconstrained
        # coords (back-transform done inside the sample body), so no further
        # transform is needed.
        means   = np.asarray(mean_acc)
        sqmeans = np.asarray(sqmean_acc)
        ess, gpe = process_ess(means, sqmeans, PAR_RUNS, ngradtot_per_chain)
        pooled_mean = means.mean(axis=0)
        pooled_var  = sqmeans.mean(axis=0) - pooled_mean ** 2
        pooled_std  = np.sqrt(np.maximum(pooled_var, 0.0))
        rhat = compute_rhat(means, sqmeans, NUTS_NUM_SAMPS)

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
        # TOTAL throughput across all chains.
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
        print(f"  variant: precond={NUTS_PRECOND}  warmup={NUTS_WARMUP}  "
              f"inv_mass_shape={fields['inv_mass_shape']}  "
              f"max_doublings={NUTS_MAX_DOUBLINGS}  div_thr={NUTS_DIVERG_THRESHOLD:.0f}")
        print(f"  step={step_size:.4f}  grads/iter={fields['grads_per_iter']:.2f}  "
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
        print(f"[bench_nuts] SKIP_ODE=1 -> {before}->{len(names)} models")
    if ONLY_MODELS:
        wanted = [s.strip() for s in ONLY_MODELS.split(",") if s.strip()]
        names = [n for n in names if any(w in n for w in wanted)]
        print(f"[bench_nuts] BENCH_ONLY filter -> {len(names)} models")
    if LIMIT > 0:
        names = names[:LIMIT]
        print(f"[bench_nuts] BENCH_LIMIT={LIMIT} -> {len(names)} models")
    for name in names:
        per_model[name] = run_one(name)
        if "error" not in per_model[name]:
            n_ok += 1
        save_npz(NPZ_PATH, per_model)
    print(f"\nDone. {n_ok}/{len(names)} succeeded. NPZ: {NPZ_PATH}")


if __name__ == "__main__":
    main()
