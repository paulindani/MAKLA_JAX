import jax

# BaseSampler removed -- this module provides only the JIT *_jaxrun API.
from .JaxCodes.coupled_makla_jax import make_step
from .JaxCodes._bab_core import INTEGRATORS, DEFAULT_INTEGRATOR


def init_coupled_makla(rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
                       h=1e-3, lr_accept_ratio=0.75, min_h=0.0,
                       min_accept_prob=0.5, alpha=0.1, leapfrog_steps=1, e=1e-6,
                       mesh=None, vectorized_val_and_grad=None,
                       logdensity_fn=None, independent_shards=False,
                       vectorized_test_fn=None, test_dim=None,
                       integrator=DEFAULT_INTEGRATOR,
                       cov_max_norm=1e4):
    """Initialise coupled MAKLA state.

    `logdensity_fn` (scalar) is the recommended way to enable true
    `value_and_grad` fusion: when provided we build
    `jit(vmap(value_and_grad(logdensity_fn)))` automatically. Otherwise we
    fall back to bundling the existing `vectorized_logdensity_fn` and
    `vectorized_d_dx` into a single tuple-returning call (XLA's CSE makes
    this typically equivalent in wall-clock).

    `vectorized_val_and_grad` overrides everything if explicitly passed.

    `mesh` defaults to None (single-device vmap), which is the recommended
    setting for CPU when running a SINGLE coupled-MAKLA group. Empirically on
    M-series CPU, `shard_map` collectives (psum) are thread-barrier bound at
    ~50-80us each; even with the Option A fused-psum path (2 collectives/iter),
    the shard_map overhead dominates the local-device work for the d <= ~26
    models in the bench suite -- the single-device path is ~10-15x faster.

    `independent_shards=True` (only valid with `mesh` set) selects a different
    sharded mode: each shard runs an INDEPENDENT coupled-MAKLA (its own pair
    of ensembles, its own local cov estimate, its own PRNG sub-key) with NO
    cross-shard collectives. This gives the parallelism benefit of multi-
    device runs without paying the psum overhead, and is the preferred mode
    on CPU when you want N independent coupled-MAKLA groups (e.g. 14 on a
    14-device CPU).

    `vectorized_test_fn` (vmap'd over chains) and `test_dim` are optional.
    When supplied, the kernel accumulates `running_means` and
    `running_squared_means` for `test_fn(X)` instead of `X`. Use this to
    track stats in a transformed coord system (e.g. flattened constrained
    X for a benchmark whose ESS is reported in the original parameter
    space). Both must be passed together.

    `integrator` (default `'bcss2'`) selects the inner Hamiltonian core.
    Choices: `'verlet'`, `'bcss2'`, `'bcss3'`. Baked into the JIT graph at
    construction time, so no per-step branching.
    """
    if integrator not in INTEGRATORS:
        raise ValueError(
            f"Unknown integrator {integrator!r}. Choices: {list(INTEGRATORS)}")
    grads_per_step = INTEGRATORS[integrator]['grads_per_step']
    rng_key, subkey = jax.random.split(rng_key)
    N = len(beta) // 2
    dim = beta.shape[-1]
    eye = jax.numpy.eye(dim)

    beta1 = beta[:N].copy()
    beta2 = beta[N:].copy()

    rng_key, subkey1 = jax.random.split(rng_key)
    rng_key, subkey2 = jax.random.split(rng_key)
    m1 = jax.random.normal(subkey1, shape=beta1.shape)
    m2 = jax.random.normal(subkey2, shape=beta2.shape)

    if mesh is not None:
        # Place chain-batched arrays on the mesh's 'chain' axis so the
        # shard_map'd kernel can use local-only data on each shard.
        from jax.sharding import NamedSharding, PartitionSpec as P
        spec = NamedSharding(mesh, P('chain'))
        beta1 = jax.device_put(beta1, spec)
        beta2 = jax.device_put(beta2, spec)
        m1 = jax.device_put(m1, spec)
        m2 = jax.device_put(m2, spec)

    # ---- (lpost, grad) fusion: by default ON ---------------------------------
    # 1) explicit user override wins
    # 2) else if a scalar `logdensity_fn` was provided, build true fused fn
    # 3) else bundle the existing vectorized lpost + d_dx into a single call
    if vectorized_val_and_grad is None:
        if logdensity_fn is not None:
            vectorized_val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(logdensity_fn)))
        else:
            @jax.jit
            def vectorized_val_and_grad(X):
                return vectorized_logdensity_fn(X), vectorized_d_dx(X)

    step_fn, jax_steps_fn, jax_steps_with_samples_fn = make_step(
        vectorized_logdensity_fn, vectorized_d_dx, mesh=mesh,
        vectorized_val_and_grad=vectorized_val_and_grad,
        independent_shards=independent_shards,
        vectorized_test_fn=vectorized_test_fn,
        test_dim=test_dim,
        integrator=integrator,
        cov_max_norm=cov_max_norm)
    jit_step = jax.jit(step_fn)
    jit_jax_step = jax.jit(jax_steps_fn)
    jit_jax_step_with_samples = jax.jit(jax_steps_with_samples_fn)

    # Initialise per-system caches: lpost AND grad at the chain's current
    # position. `vectorized_val_and_grad` is now always non-None (set above).
    cached_vals1, cached_grad1 = vectorized_val_and_grad(beta1)
    cached_vals2, cached_grad2 = vectorized_val_and_grad(beta2)
    if mesh is not None:
        from jax.sharding import NamedSharding, PartitionSpec as P
        spec = NamedSharding(mesh, P('chain'))
        cached_vals1 = jax.device_put(cached_vals1, spec)
        cached_vals2 = jax.device_put(cached_vals2, spec)
        cached_grad1 = jax.device_put(cached_grad1, spec)
        cached_grad2 = jax.device_put(cached_grad2, spec)

    return {
        'rng_key': rng_key,
        'beta1': beta1,
        'beta2': beta2,
        'beta': jax.numpy.concatenate([beta1, beta2], axis=0),
        'm1': m1,
        'm2': m2,
        'cached_vals1': cached_vals1,
        'cached_vals2': cached_vals2,
        'cached_grad1': cached_grad1,
        'cached_grad2': cached_grad2,
        'h': h,
        'lr_accept_ratio': lr_accept_ratio,
        'min_h': min_h,
        'min_accept_prob': min_accept_prob,
        'alpha': alpha,
        'leapfrog_steps': leapfrog_steps,
        'dim': dim,
        'e': e,
        'eye': eye,
        'integrator': integrator,
        'grads_per_step': grads_per_step,
        'jit_step': jit_step,
        'jit_jax_step': jit_jax_step,
        'jit_jax_step_with_samples': jit_jax_step_with_samples,
        'vectorized_log_pos': vectorized_logdensity_fn,
        '_independent_shards': bool(independent_shards),
        '_mesh': mesh,
    }


def coupled_makla_jaxrun(state, num_iters, is_burnin=False):
    out_vals = state['jit_jax_step'](
        state['rng_key'], state['h'], state['alpha'], state['leapfrog_steps'],
        state['lr_accept_ratio'], num_iters, state['e'], state['eye'],
        state['beta1'], state['beta2'], state['m1'], state['m2'],
        state['cached_vals1'], state['cached_vals2'],
        state['cached_grad1'], state['cached_grad2'])

    (rng_key, _, _, _, _, _, _, _,
     beta1, beta2, m1, m2,
     cached_vals1, cached_vals2, cached_grad1, cached_grad2,
     running_means, running_squared_means, running_accept_prob) = out_vals

    new_state = {**state,
                 'rng_key': rng_key,
                 'beta1': beta1,
                 'beta2': beta2,
                 'm1': m1,
                 'm2': m2,
                 'cached_vals1': cached_vals1,
                 'cached_vals2': cached_vals2,
                 'cached_grad1': cached_grad1,
                 'cached_grad2': cached_grad2,
                 'beta': jax.numpy.concatenate([beta1, beta2], axis=0)}
    return new_state, running_means, running_squared_means, running_accept_prob


def coupled_makla_jaxrun_with_samples(state, num_iters, thin=1, is_burnin=False):
    """Run `num_iters` coupled MAKLA iterations and additionally return
    thinned chain positions.

    The `samples` buffer has shape `(n_thin, n_chains_total, d)` where
    `n_thin = num_iters // thin` and `n_chains_total = beta1.shape[0] +
    beta2.shape[0] = state['beta'].shape[0]`. Sample `k` (0-indexed) is
    the chain state immediately after iteration `(k+1) * thin` -- i.e.
    samples are taken at iterations `thin, 2*thin, ..., n_thin*thin`.
    Iterations past `n_thin*thin` are still executed but their endpoint
    is not saved as a sample.

    Chain layout in `samples` (along axis 1):
      * `independent_shards=False` (single-device or sharded-with-psum):
        `[X1_global, X2_global]` -- matches `state['beta']`'s ordering.
      * `independent_shards=True`: `[shard0_X1, shard0_X2, shard1_X1,
        shard1_X2, ...]` -- per-shard interleaved (does NOT match
        `state['beta']`'s ordering, which is `[shard0_X1, shard1_X1, ...,
        shard0_X2, shard1_X2, ...]`).

    Parameters
    ----------
    state : dict
        State produced by `init_coupled_makla`.
    num_iters : int
        Total coupled MAKLA iterations to run.
    thin : int, default 1
        Sub-sampling interval. `thin=1` returns every sample; `thin=k`
        returns every k-th sample.
    is_burnin : bool, default False
        Forwarded for API symmetry; coupled MAKLA's sample kernel ignores it.

    Returns
    -------
    new_state : dict
        Final sampler state (same shape as `coupled_makla_jaxrun`).
    samples : jnp.ndarray of shape `(n_thin, n_chains_total, d)`
        Raw chain positions. See chain-layout note above.
    running_means, running_squared_means, running_accept_prob :
        Running statistics aggregated over all `num_iters` iterations,
        identical in shape and meaning to `coupled_makla_jaxrun`'s
        outputs.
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
    mesh = state.get('_mesh')
    if mesh is not None:
        from jax.sharding import NamedSharding, PartitionSpec as P
        # Shard axis 1 (chain axis) across the 'chain' mesh axis.
        samples_buf = jax.device_put(
            samples_buf, NamedSharding(mesh, P(None, 'chain', None)))

    out_vals = state['jit_jax_step_with_samples'](
        state['rng_key'], samples_buf, thin,
        state['h'], state['alpha'], state['leapfrog_steps'],
        state['lr_accept_ratio'], num_iters, state['e'], state['eye'],
        state['beta1'], state['beta2'], state['m1'], state['m2'],
        state['cached_vals1'], state['cached_vals2'],
        state['cached_grad1'], state['cached_grad2'])

    (rng_key, _, _, _, _, _, _, _,
     beta1, beta2, m1, m2,
     cached_vals1, cached_vals2, cached_grad1, cached_grad2,
     running_means, running_squared_means, running_accept_prob,
     samples) = out_vals

    new_state = {**state,
                 'rng_key': rng_key,
                 'beta1': beta1,
                 'beta2': beta2,
                 'm1': m1,
                 'm2': m2,
                 'cached_vals1': cached_vals1,
                 'cached_vals2': cached_vals2,
                 'cached_grad1': cached_grad1,
                 'cached_grad2': cached_grad2,
                 'beta': jax.numpy.concatenate([beta1, beta2], axis=0)}
    return (new_state, samples, running_means, running_squared_means,
            running_accept_prob)




