"""Adaptive MAKLA sampler (OBABO splitting + grad + lpost caching).

Wraps the JAX kernel in `.JaxCodes.adaptive_makla_jax.make_step`. Supports
both 1-system and 2-system variants via `num_systems`.

Two-phase variant `adaptive_then_fixed_makla_run`:
  * Phase 1 (adaptation, single device): run adaptive MAKLA to build a
    running ensemble-cov estimate. Cholesky is computed every iter — under
    shard_map on CPU, collectives would dominate, so adaptation runs on a
    single device.
  * Phase 2 (sampling, optionally sharded): freeze the cov estimate, form
    chol(C_final + e*I) once, and hand it to `MAKLA.init_makla` as a FIXED
    preconditioner. Sampling uses the most efficient sharded MAKLA path
    (no per-iter collectives), ideal for long sampling runs.

For 2-system adaptation, the two running cov estimates are averaged
(`C_final = 0.5 * (C1 + C2)`) — each captures the same quantity (ensemble
cov ≈ posterior cov) using independent chain sets, so averaging halves
their variance.
"""

import jax

# BaseSampler removed -- this module provides only the JIT *_jaxrun API.
from .JaxCodes.adaptive_makla_jax import make_step
from .JaxCodes._bab_core import INTEGRATORS, DEFAULT_INTEGRATOR


def _get_beta(state):
    return jax.numpy.concatenate(list(state['beta_dict'].values()), axis=0)


def init_adaptive_makla(rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
                        h=1e-3, lr_accept_ratio=0.75, min_h=0.0,
                        min_accept_prob=0.5, alpha=0.1, leapfrog_steps=1, e=1e-4,
                        C_init=1.0, num_systems=2, reset_cache=100, stop_reset_cache=0.5,
                        partial_reset_rate=0.0,
                        cov_max_norm=10000.0,
                        vectorized_val_and_grad=None, logdensity_fn=None,
                        integrator=DEFAULT_INTEGRATOR,
                        precond_method='cholesky', K_sqrt=None):
    """Initialise adaptive MAKLA state.

    `beta` is split into `num_systems` equal slices. Each slice becomes one
    ensemble with its own running cov estimate `C_i` (shape d×d, init I).

    `logdensity_fn` (scalar) is the recommended way to enable fused
    value_and_grad: if provided we build `jit(vmap(value_and_grad(logdensity_fn)))`
    automatically. `vectorized_val_and_grad` overrides everything when set.

    `integrator` (default `'bcss2'`) selects the inner Hamiltonian core.
    Choices: `'verlet'` (1 grad/step), `'bcss2'` (2), `'bcss3'` (3). Baked
    into the JIT graph at construction time, so no per-step branching.

    `precond_method` (default `'cholesky'`) selects the factorization of the
    running covariance C used by the integrator. `'cholesky'` uses the
    lower-triangular Cholesky factor; `'sym_sqrt'` uses the symmetric matrix
    square root (eigh-based). The two factorizations are statistically
    equivalent for MAKLA's integrator -- the choice is purely computational
    (Cholesky is ~30× cheaper to decompose at d=237). See the
    `make_step` docstring in `adaptive_makla_jax.py` for the equivalence
    derivation (orthogonal-rotation argument).

    `K_sqrt` (default `None` -> auto-compute) controls the lazy-refresh
    interval for the preconditioner factorization. The running cov C
    updates every iteration via Robbins-Monro; the factor (sqrt_C) is
    refreshed only every `K_sqrt` iterations, with the cached factor
    reused in between. Default (`None`) is `ceil(d / N_chains_adapt)`
    where `N_chains_adapt = len(beta)` is the TOTAL number of parallel
    chains for adaptation across all systems -- matching the rate at
    which the running cov gathers new rank.
    Set `K_sqrt=1` to force eager refresh every step (matches the previous
    no-lazy behavior).
    """
    if integrator not in INTEGRATORS:
        raise ValueError(
            f"Unknown integrator {integrator!r}. Choices: {list(INTEGRATORS)}")
    if precond_method not in ('sym_sqrt', 'cholesky'):
        raise ValueError(
            f"Unknown precond_method {precond_method!r}. Choices: "
            "'sym_sqrt', 'cholesky'.")
    grads_per_step = INTEGRATORS[integrator]['grads_per_step']
    rng_key, _ = jax.random.split(rng_key)
    dim = beta.shape[-1]
    eye = jax.numpy.eye(dim)
    N_chains_adapt = len(beta)              # total number of adaptation chains
    N = N_chains_adapt // num_systems        # chains per system (used to slice beta below)
    # Auto-compute K_sqrt = ceil(d / N_chains_adapt) if not specified.
    # Uses the TOTAL number of adaptation chains across all systems, since the
    # cumulative new rank added to the running cov per step is the total chain
    # count (regardless of how the chains are partitioned into 1 or 2 systems).
    if K_sqrt is None:
        import math
        K_sqrt = max(1, math.ceil(dim / max(N_chains_adapt, 1)))
    elif not (isinstance(K_sqrt, int) and K_sqrt >= 1):
        raise ValueError(f"K_sqrt must be a positive int or None, got {K_sqrt!r}")

    beta_dict = {i: beta[i * N: (i + 1) * N] for i in range(num_systems)}
    C_dict = {i: C_init * eye for i in range(num_systems)}

    # Build fused val_and_grad if not supplied
    if vectorized_val_and_grad is None:
        if logdensity_fn is not None:
            vectorized_val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(logdensity_fn)))
        else:
            @jax.jit
            def vectorized_val_and_grad(X):
                return vectorized_logdensity_fn(X), vectorized_d_dx(X)

    # Per-system momenta + (lpost, grad) caches
    m_dict  = {}
    cv_dict = {}
    cg_dict = {}
    for i in range(num_systems):
        rng_key, subkey = jax.random.split(rng_key)
        m_dict[i] = jax.random.normal(subkey, shape=beta_dict[i].shape)
        cv, cg = vectorized_val_and_grad(beta_dict[i])
        cv_dict[i] = cv
        cg_dict[i] = cg

    step_fn, jax_steps_fn, jax_steps_with_samples_fn = make_step(
        vectorized_logdensity_fn, vectorized_d_dx, num_systems=num_systems,
        vectorized_val_and_grad=vectorized_val_and_grad,
        integrator=integrator,
        precond_method=precond_method, K_sqrt=K_sqrt)
    jit_step = jax.jit(step_fn)
    jit_jax_step = jax.jit(jax_steps_fn)
    # JIT cache key includes the static shape of `samples_buf`, so the
    # first call with a given (n_thin, n_chains_total, d) compiles and
    # subsequent calls with the same shape reuse it. The Python `thin`
    # value flows through as a traced int (used only inside `jnp.where`
    # masks, no shape impact).
    jit_jax_step_with_samples = jax.jit(jax_steps_with_samples_fn)

    state = {
        'rng_key': rng_key,
        'beta_dict': beta_dict,
        'C_dict': C_dict,
        'm_dict': m_dict,
        'cv_dict': cv_dict,
        'cg_dict': cg_dict,
        'h': h,
        'lr_accept_ratio': lr_accept_ratio,
        'min_h': min_h,
        'min_accept_prob': min_accept_prob,
        'alpha': alpha,
        'leapfrog_steps': leapfrog_steps,
        'dim': dim,
        'e': e,
        'eye': eye,
        'C_init': C_init,
        'num_systems': num_systems,
        'iter': 1,
        'reset_cache': reset_cache,
        'stop_reset_cache': stop_reset_cache,
        'partial_reset_rate': partial_reset_rate,
        'cov_max_norm': cov_max_norm,
        'integrator': integrator,
        'grads_per_step': grads_per_step,
        'precond_method': precond_method,
        'K_sqrt': K_sqrt,
        'jit_step': jit_step,
        'jit_jax_step': jit_jax_step,
        'jit_jax_step_with_samples': jit_jax_step_with_samples,
        'vectorized_log_pos': vectorized_logdensity_fn,
        'vectorized_val_and_grad': vectorized_val_and_grad,
    }
    state['beta'] = _get_beta(state)
    return state


def adaptive_makla_jaxrun(state, num_iters, is_burnin=False):
    prr = state.get('partial_reset_rate', 0.0)
    cmn = state.get('cov_max_norm', float('inf'))
    if state['num_systems'] == 1:
        out_vals = state['jit_jax_step'](
            state['rng_key'], state['h'], state['alpha'], state['leapfrog_steps'],
            state['lr_accept_ratio'], num_iters, state['e'], state['eye'],
            state['iter'], is_burnin, state['reset_cache'], state['stop_reset_cache'],
            state['C_dict'][0], state['beta_dict'][0], state['m_dict'][0],
            state['cv_dict'][0], state['cg_dict'][0], prr, cmn)

        (rng_key, _, _, _, _, _, _, _,
         iteration, _, _, _, _, _,
         _,                                # sqrt_C_cached (idx 14, discard)
         C0, beta0, m0, cv0, cg0,
         running_means, running_squared_means, running_accept_prob) = out_vals

        new_beta_dict = {0: beta0}
        new_C_dict    = {0: C0}
        new_m_dict    = {0: m0}
        new_cv_dict   = {0: cv0}
        new_cg_dict   = {0: cg0}
    else:
        out_vals = state['jit_jax_step'](
            state['rng_key'], state['h'], state['alpha'], state['leapfrog_steps'],
            state['lr_accept_ratio'], num_iters, state['e'], state['eye'],
            state['iter'], is_burnin, state['reset_cache'], state['stop_reset_cache'],
            state['C_dict'][0], state['C_dict'][1],
            state['beta_dict'][0], state['beta_dict'][1],
            state['m_dict'][0], state['m_dict'][1],
            state['cv_dict'][0], state['cv_dict'][1],
            state['cg_dict'][0], state['cg_dict'][1],
            prr, cmn)

        (rng_key, _, _, _, _, _, _, _,
         iteration, _, _, _, _, _,
         _, _,                              # sqrt_C1_cached, sqrt_C2_cached (idx 14, 15)
         C0, C1, beta0, beta1, m0, m1, cv0, cv1, cg0, cg1,
         running_means, running_squared_means, running_accept_prob) = out_vals

        new_beta_dict = {0: beta0, 1: beta1}
        new_C_dict    = {0: C0,    1: C1}
        new_m_dict    = {0: m0,    1: m1}
        new_cv_dict   = {0: cv0,   1: cv1}
        new_cg_dict   = {0: cg0,   1: cg1}

    new_state = {**state,
                 'rng_key': rng_key,
                 'beta_dict': new_beta_dict,
                 'm_dict':    new_m_dict,
                 'C_dict':    new_C_dict,
                 'cv_dict':   new_cv_dict,
                 'cg_dict':   new_cg_dict,
                 'iter': iteration}
    new_state['beta'] = _get_beta(new_state)
    return new_state, running_means, running_squared_means, running_accept_prob


def adaptive_makla_jaxrun_with_samples(state, num_iters, thin=1, is_burnin=False):
    """Run `num_iters` adaptive MAKLA iterations and additionally return
    thinned chain positions.

    The `samples` buffer has shape `(n_thin, n_chains_total, d)` where
    `n_thin = num_iters // thin`. Sample `k` (0-indexed) is the chain
    state immediately after iteration `(k+1) * thin` -- i.e. samples are
    taken at iterations `thin, 2*thin, ..., n_thin*thin`. Iterations past
    `n_thin*thin` (if `num_iters % thin != 0`) are still executed but
    their endpoint is not saved as a sample.

    For 1-system adaptive MAKLA `n_chains_total = N` (the single
    ensemble's chain count). For 2-system, `n_chains_total = N1 + N2` and
    chains are concatenated subsystem-0 then subsystem-1, matching the
    layout of `state['beta']`.

    Parameters
    ----------
    state : dict
        State produced by `init_adaptive_makla`.
    num_iters : int
        Total adaptive MAKLA iterations to run.
    thin : int, default 1
        Sub-sampling interval. `thin=1` returns every sample; `thin=k`
        returns every k-th sample.
    is_burnin : bool, default False
        Forwarded to the JIT'd kernel. Same semantics as
        `adaptive_makla_jaxrun`.

    Returns
    -------
    new_state : dict
        Final sampler state (same shape as `adaptive_makla_jaxrun`).
    samples : jnp.ndarray of shape `(n_thin, n_chains_total, d)`
        Raw chain positions in the kernel's coordinate system. Apply
        `test_fn` if you need test-statistic samples.
    running_means, running_squared_means, running_accept_prob :
        Running statistics aggregated over all `num_iters` iterations,
        identical in shape and meaning to `adaptive_makla_jaxrun`'s
        outputs.

    Notes
    -----
    Memory: `samples` occupies `n_thin * n_chains_total * d * 8` bytes.
    For radon-scale runs (d=777, N=20, num_iters=5000, thin=10) this is
    ~6 MB; pick `thin` accordingly when scaling up.

    Implementation: the sample-saving loop is fully JIT-compiled in JAX
    (a single `lax.fori_loop` over `num_iters` with conditional in-buffer
    writes). The first call with a given `(n_thin, n_chains_total, d)`
    triggers a JIT compile; subsequent calls with the same shape reuse
    the compiled graph.
    """
    if not (isinstance(num_iters, int) and num_iters > 0):
        raise ValueError(f"num_iters must be a positive int, got {num_iters!r}")
    if not (isinstance(thin, int) and thin > 0):
        raise ValueError(f"thin must be a positive int, got {thin!r}")
    n_thin = num_iters // thin
    if n_thin == 0:
        raise ValueError(
            f"thin={thin} > num_iters={num_iters}; cannot save any samples")

    n_chains_total = state['beta'].shape[0]
    d = state['beta'].shape[-1]
    samples_buf = jax.numpy.zeros(
        (n_thin, n_chains_total, d), dtype=state['beta'].dtype)

    prr = state.get('partial_reset_rate', 0.0)
    cmn = state.get('cov_max_norm', float('inf'))
    if state['num_systems'] == 1:
        out_vals = state['jit_jax_step_with_samples'](
            state['rng_key'], state['h'], state['alpha'], state['leapfrog_steps'],
            state['lr_accept_ratio'], num_iters, thin, samples_buf,
            state['e'], state['eye'],
            state['iter'], is_burnin, state['reset_cache'], state['stop_reset_cache'],
            state['C_dict'][0], state['beta_dict'][0], state['m_dict'][0],
            state['cv_dict'][0], state['cg_dict'][0], prr, cmn)

        (rng_key, _, _, _, _, _, _, _,
         iteration, _, _, _, _, _,
         _,                                # sqrt_C_cached (idx 14, discard)
         C0, beta0, m0, cv0, cg0,
         running_means, running_squared_means, running_accept_prob,
         samples) = out_vals

        new_beta_dict = {0: beta0}
        new_C_dict    = {0: C0}
        new_m_dict    = {0: m0}
        new_cv_dict   = {0: cv0}
        new_cg_dict   = {0: cg0}
    else:  # 2-sys
        out_vals = state['jit_jax_step_with_samples'](
            state['rng_key'], state['h'], state['alpha'], state['leapfrog_steps'],
            state['lr_accept_ratio'], num_iters, thin, samples_buf,
            state['e'], state['eye'],
            state['iter'], is_burnin, state['reset_cache'], state['stop_reset_cache'],
            state['C_dict'][0], state['C_dict'][1],
            state['beta_dict'][0], state['beta_dict'][1],
            state['m_dict'][0], state['m_dict'][1],
            state['cv_dict'][0], state['cv_dict'][1],
            state['cg_dict'][0], state['cg_dict'][1],
            prr, cmn)

        (rng_key, _, _, _, _, _, _, _,
         iteration, _, _, _, _, _,
         _, _,                              # sqrt_C1_cached, sqrt_C2_cached
         C0, C1, beta0, beta1, m0, m1, cv0, cv1, cg0, cg1,
         running_means, running_squared_means, running_accept_prob,
         samples) = out_vals

        new_beta_dict = {0: beta0, 1: beta1}
        new_C_dict    = {0: C0,    1: C1}
        new_m_dict    = {0: m0,    1: m1}
        new_cv_dict   = {0: cv0,   1: cv1}
        new_cg_dict   = {0: cg0,   1: cg1}

    new_state = {**state,
                 'rng_key': rng_key,
                 'beta_dict': new_beta_dict,
                 'm_dict':    new_m_dict,
                 'C_dict':    new_C_dict,
                 'cv_dict':   new_cv_dict,
                 'cg_dict':   new_cg_dict,
                 'iter': iteration}
    new_state['beta'] = _get_beta(new_state)
    return (new_state, samples, running_means, running_squared_means,
            running_accept_prob)


# =============================================================================
# Adaptive-then-fixed orchestration
# =============================================================================

def finalize_preconditioner(adapt_state):
    """Extract the final preconditioner from an adaptive MAKLA state.

    For 1-sys: returns chol(C_0 + e*I).
    For 2-sys: returns chol(0.5*(C_0 + C_1) + e*I) — averaging halves the
      variance of the cov estimate relative to either ensemble alone.

    The returned square-root factor `chol_C` is a valid `C` argument for
    `MAKLA.init_makla(..., C=chol_C)`.
    """
    e = adapt_state['e']
    eye = adapt_state['eye']
    if adapt_state['num_systems'] == 1:
        C_final = adapt_state['C_dict'][0]
    else:
        C_final = 0.5 * (adapt_state['C_dict'][0] + adapt_state['C_dict'][1])
    chol_C = jax.numpy.linalg.cholesky(C_final + e * eye, upper=False)
    return chol_C, C_final



def init_adaptive_then_fixed_makla(
    rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
    h_adapt=1.0, h_sample=None,
    alpha=0.1, leapfrog_steps=1, e=1e-4,
    num_systems=2, C_init=1.0,
    lr_accept_ratio=0.75, min_h=0.0,
    reset_cache=100, stop_reset_cache=0.5,
    mesh=None,
    vectorized_val_and_grad=None,
    logdensity_fn=None,
    integrator=DEFAULT_INTEGRATOR,
):
    """Build the two-phase MAKLA state and JIT-compile BOTH kernels.

    The base-MAKLA sampling kernel is pre-built here with a placeholder
    identity preconditioner. Because `C` is a TRACED argument (not static),
    it will be replaced by the adaptation's output in `..._finalize` without
    triggering a JIT recompile.

    This split-init pattern is the efficient way to run multiple adaptive-
    then-fixed trials (e.g. during h-search): build state once, then for
    each trial call the phase functions, reusing the same JIT kernels.

    Returns a state dict with:
      * `adapt_state`  : full adaptive-MAKLA state
      * `sample_state` : full base-MAKLA state (JIT kernels built, C=I
                          placeholder)
      * `chol_C`, `C_final` : initially None; filled by `..._finalize`
      * `num_systems`, `h_sample` : metadata used by `..._finalize`
    """
    from .MAKLA import init_makla   # local import to avoid cycles

    # Build the fused val_and_grad ONCE and share it between both phases.
    # This is what prevents redundant JIT compilation of the model-eval path.
    if vectorized_val_and_grad is None:
        if logdensity_fn is not None:
            vectorized_val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(logdensity_fn)))
        else:
            @jax.jit
            def vectorized_val_and_grad(X):
                return vectorized_logdensity_fn(X), vectorized_d_dx(X)

    # ---- Phase 1: adaptive MAKLA state (single device) --------------------
    adapt_state = init_adaptive_makla(
        rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
        h=h_adapt, lr_accept_ratio=lr_accept_ratio, min_h=min_h,
        alpha=alpha, leapfrog_steps=leapfrog_steps, e=e,
        C_init=C_init, num_systems=num_systems,
        reset_cache=reset_cache, stop_reset_cache=stop_reset_cache,
        vectorized_val_and_grad=vectorized_val_and_grad,
        logdensity_fn=logdensity_fn,
        integrator=integrator,
    )

    # ---- Phase 2: base MAKLA state (placeholder C = I) --------------------
    # JIT compiles here. Later `..._finalize` replaces `C`, `beta`, `m`,
    # caches without recompiling (they're all traced inputs).
    h_smp = h_adapt if h_sample is None else h_sample
    dim = beta.shape[-1]
    placeholder_C = jax.numpy.eye(dim)
    sample_state = init_makla(
        adapt_state['rng_key'],
        vectorized_logdensity_fn, vectorized_d_dx, adapt_state['beta'],
        h=h_smp, lr_accept_ratio=lr_accept_ratio, min_h=min_h,
        alpha=alpha, leapfrog_steps=leapfrog_steps, e=e,
        C=placeholder_C, mesh=mesh,
        vectorized_val_and_grad=vectorized_val_and_grad,
        logdensity_fn=logdensity_fn,
        integrator=integrator,
    )

    return {
        'adapt_state':  adapt_state,
        'sample_state': sample_state,
        'chol_C':       None,
        'C_final':      None,
        'num_systems':  num_systems,
        'h_sample':     h_smp,
        'mesh':         mesh,    # used by `..._finalize` to place arrays
    }


def adaptive_then_fixed_run_adapt(state, num_iters):
    """Run the adaptation phase. Reuses adapt-state's pre-built JIT kernel."""
    new_adapt_state, means, sqmeans, accept = adaptive_makla_jaxrun(
        state['adapt_state'], num_iters, is_burnin=True)
    return ({**state, 'adapt_state': new_adapt_state},
            means, sqmeans, accept)


def adaptive_then_fixed_finalize(state):
    """Freeze the preconditioner and transfer chain state into the sample state.

    Computes chol_C from the adaptation-phase cov estimate, replaces the
    placeholder `C` in `sample_state`, copies over the final chain positions
    / momenta / caches. If the sample phase was initialised with a mesh,
    the chain-batched arrays are placed on the mesh here so the sharded
    JIT kernel doesn't have to redistribute on each call. Reuses the JIT
    kernels already compiled at init (no recompile).
    """
    chol_C, C_final = finalize_preconditioner(state['adapt_state'])

    num_systems = state['num_systems']
    adapt_state = state['adapt_state']
    if num_systems == 1:
        m_all  = adapt_state['m_dict'][0]
        cv_all = adapt_state['cv_dict'][0]
        cg_all = adapt_state['cg_dict'][0]
    else:
        m_all  = jax.numpy.concatenate(
            [adapt_state['m_dict'][i]  for i in range(num_systems)], axis=0)
        cv_all = jax.numpy.concatenate(
            [adapt_state['cv_dict'][i] for i in range(num_systems)], axis=0)
        cg_all = jax.numpy.concatenate(
            [adapt_state['cg_dict'][i] for i in range(num_systems)], axis=0)

    beta_all = adapt_state['beta']      # already concat of beta_dict

    # Convert raw grad → kick form (= grad @ chol_C) for the base-MAKLA kernel,
    # which expects the cache as `cached_kick` (skips per-step matmul).
    ck_all = cg_all @ chol_C

    # Place chain-batched arrays on the mesh (if any) to match the sharded
    # sample JIT. Without this the JIT would auto-redistribute each call,
    # which works but adds overhead.
    mesh = state.get('mesh')
    if mesh is not None:
        from jax.sharding import NamedSharding, PartitionSpec as P
        spec = NamedSharding(mesh, P('chain'))
        beta_all = jax.device_put(beta_all, spec)
        m_all    = jax.device_put(m_all,    spec)
        cv_all   = jax.device_put(cv_all,   spec)
        ck_all   = jax.device_put(ck_all,   spec)

    new_sample_state = {
        **state['sample_state'],
        'beta':         beta_all,
        'm':            m_all,
        'cached_vals':  cv_all,
        'cached_kick':  ck_all,
        'C':            chol_C,
        'h':            state['h_sample'],
        'rng_key':      adapt_state['rng_key'],
    }
    return {**state,
            'sample_state': new_sample_state,
            'chol_C':       chol_C,
            'C_final':      C_final}


def adaptive_then_fixed_run_sample(state, num_iters):
    """Run the sampling phase with the finalized preconditioner.

    Must be called AFTER `..._finalize`. Reuses the pre-built base-MAKLA
    JIT kernel (compiled at init time) — no recompile on each call.
    """
    from .MAKLA import makla_jaxrun   # local import to avoid cycles
    new_sample_state, means, sqmeans, accept = makla_jaxrun(
        state['sample_state'], num_iters)
    return ({**state, 'sample_state': new_sample_state},
            means, sqmeans, accept)


def adaptive_then_fixed_makla_run(
    rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
    num_adapt_iters, num_sample_iters,
    h_adapt=1.0, h_sample=None,
    alpha=0.1, leapfrog_steps=1, e=1e-4,
    num_systems=2, C_init=1.0,
    lr_accept_ratio=0.75, min_h=0.0,
    num_burnin_iters=0,
    reset_cache=100, stop_reset_cache=0.5,
    mesh=None,
    vectorized_val_and_grad=None,
    logdensity_fn=None,
    integrator=DEFAULT_INTEGRATOR,
):
    """One-shot convenience: init -> adapt -> finalize -> (burnin) -> sample.

    For applications that need to re-run the protocol many times (e.g.
    h-adaptation trials on the same model), use the split API directly:
        state = init_adaptive_then_fixed_makla(...)
        state, _, _, _ = adaptive_then_fixed_run_adapt(state, N_adapt)
        state = adaptive_then_fixed_finalize(state)
        state, _, _, _ = adaptive_then_fixed_run_sample(state, N_burnin)   # optional
        state, m, sm, acc = adaptive_then_fixed_run_sample(state, N_sample)
    This reuses the JIT-compiled kernels across calls. Calling
    `adaptive_then_fixed_makla_run` in a loop rebuilds them each time.

    Returns a dict with keys: state, running_means, running_squared_means,
    running_accept_prob, C_final, chol_C.
    """
    state = init_adaptive_then_fixed_makla(
        rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
        h_adapt=h_adapt, h_sample=h_sample,
        alpha=alpha, leapfrog_steps=leapfrog_steps, e=e,
        num_systems=num_systems, C_init=C_init,
        lr_accept_ratio=lr_accept_ratio, min_h=min_h,
        reset_cache=reset_cache, stop_reset_cache=stop_reset_cache,
        mesh=mesh,
        vectorized_val_and_grad=vectorized_val_and_grad,
        logdensity_fn=logdensity_fn,
        integrator=integrator,
    )
    state, _, _, _ = adaptive_then_fixed_run_adapt(state, num_adapt_iters)
    state = adaptive_then_fixed_finalize(state)
    if num_burnin_iters > 0:
        state, _, _, _ = adaptive_then_fixed_run_sample(state, num_burnin_iters)
    state, means, sqmeans, accept = adaptive_then_fixed_run_sample(state, num_sample_iters)
    return {
        'state': state,
        'running_means': means,
        'running_squared_means': sqmeans,
        'running_accept_prob': accept,
        'C_final': state['C_final'],
        'chol_C':  state['chol_C'],
    }
