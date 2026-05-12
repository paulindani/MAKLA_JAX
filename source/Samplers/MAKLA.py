"""Base MAKLA sampler — thin ensemble wrapper over the single-chain
OBABO+cache kernel in `JaxCodes/makla_jax.py`.

The inner Hamiltonian core is selected via the `integrator` argument
(default `'bcss2'`). All variants share the OBABO outer wrapper, the
Metropolis ΔH on the inner BAB segment, and the per-chain (lpost, kick)
caching — only the inner core differs:

  * `'verlet'` — 1 grad/step  (B-A-B)
  * `'bcss2'`  — 2 grads/step  (B-A-B-A-B, Blanes-Casas-Sanz-Serna 2014)
  * `'bcss3'`  — 3 grads/step  (B-A-B-A-B-A-B)

The state dict carries an `'integrator'` and `'grads_per_step'` field so
benches can scale `ngradtot_per_chain` correctly when computing g/ESS.

Sign convention:
  * `logdensity_fn` (scalar) is the LOG DENSITY (log p).
  * Internally we pass `lpost = -logdensity_fn` to JaxCodes/makla_jax.py,
    whose burnin/sample kernels expect energy (nlp = -log p).
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import random
from jax.experimental.shard_map import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from .JaxCodes.makla_jax import makla_burnin, makla_sample, makla_sample_with_samples
from .JaxCodes._bab_core import INTEGRATORS, DEFAULT_INTEGRATOR


# ------------------------------------------------------------------------- #
# Helpers to build sharded vmap'd burnin + sample from a scalar lpost
# ------------------------------------------------------------------------- #

def _build_sharded_runners(lpost, grad_lpost, val_and_grad, test_fn, test_dim,
                            integrator, mesh=None):
    """Return (run_burnin, run_sample, run_sample_with_samples) as
    jit+shard_map'd functions."""
    vmap_burnin = jax.vmap(
        lambda burnin, gam, h, C, x0, key: makla_burnin(
            burnin, gam, h, lpost, grad_lpost, x0, key, val_and_grad, C,
            integrator=integrator),
        in_axes=(None, None, None, None, 0, 0),
    )

    vmap_sample = jax.vmap(
        lambda niter, gam, h, C, state: makla_sample(
            niter, gam, h, lpost, grad_lpost, test_fn, test_dim, state,
            val_and_grad, C, True,           # track_cov=True for sum_outer
            integrator=integrator),
        in_axes=(None, None, None, None, (0, 0, 0, 0, 0)),
    )

    # vmap'd sample-with-samples kernel. samples_buf is per-chain (axis 0
    # = chain), so its in_axes entry is 0; everything else matches
    # vmap_sample.
    vmap_sample_with_samples = jax.vmap(
        lambda niter, thin, samples_buf, gam, h, C, state: makla_sample_with_samples(
            niter, thin, samples_buf, gam, h, lpost, grad_lpost,
            test_fn, test_dim, state,
            val_and_grad, C, integrator=integrator),
        in_axes=(None, None, 0, None, None, None, (0, 0, 0, 0, 0)),
    )

    if mesh is None:
        return (jax.jit(vmap_burnin),
                jax.jit(vmap_sample),
                jax.jit(vmap_sample_with_samples))

    burnin_in_specs  = (P(), P(), P(), P(),
                         P('chain'), P('chain'))
    burnin_out_specs = (P('chain'), P('chain'), P('chain'), P('chain'), P('chain'))

    sample_in_specs  = (P(), P(), P(), P(),
                         (P('chain'), P('chain'), P('chain'), P('chain'), P('chain')))
    sample_out_specs = (P('chain'), P('chain'), P('chain'),
                         P(),
                         P('chain'),
                         (P('chain'), P('chain'), P('chain'), P('chain'), P('chain')))

    # Same as sample_in_specs but with extra (thin: scalar, samples_buf:
    # chain-sharded) before gam. Output adds samples (chain-sharded) before
    # the final state tuple.
    sample_with_samples_in_specs  = (P(), P(), P('chain'), P(), P(), P(),
                                      (P('chain'), P('chain'), P('chain'),
                                       P('chain'), P('chain')))
    sample_with_samples_out_specs = (P('chain'), P('chain'), P('chain'),
                                      P(),
                                      P('chain'),
                                      (P('chain'), P('chain'), P('chain'),
                                       P('chain'), P('chain')))

    sharded_burnin = jax.jit(shard_map(
        vmap_burnin, mesh=mesh,
        in_specs=burnin_in_specs, out_specs=burnin_out_specs, check_rep=False))

    sharded_sample = jax.jit(shard_map(
        vmap_sample, mesh=mesh,
        in_specs=sample_in_specs, out_specs=sample_out_specs, check_rep=False))

    sharded_sample_with_samples = jax.jit(shard_map(
        vmap_sample_with_samples, mesh=mesh,
        in_specs=sample_with_samples_in_specs,
        out_specs=sample_with_samples_out_specs, check_rep=False))

    return sharded_burnin, sharded_sample, sharded_sample_with_samples


# ------------------------------------------------------------------------- #
# Ensemble-level init / jaxrun
# ------------------------------------------------------------------------- #

def init_makla(rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
               h=1e-3, lr_accept_ratio=0.75, min_h=0.0,
               min_accept_prob=0.5, C=None, C_init=1.0, alpha=0.1,
               e=1e-4,
               mesh=None, vectorized_val_and_grad=None,
               logdensity_fn=None,
               test_fn=None, test_dim=None,
               integrator=DEFAULT_INTEGRATOR):
    """Initialise base MAKLA state.

    Parameters
    ----------
    integrator : str, default `'bcss2'`
        Inner Hamiltonian-core integrator. One of `'verlet'`, `'bcss2'`,
        `'bcss3'`. Selected ONCE at init time so the JIT graph contains
        no per-step branching. Per-step gradient cost: 1, 2, 3 respectively.
    logdensity_fn : callable
        Scalar log p(x). REQUIRED — we derive the per-chain lpost / grad /
        value_and_grad from it.

    Other args mirror the previous API. The returned state dict includes
    `'integrator'` and `'grads_per_step'` for the bench's grad-cost
    bookkeeping.
    """
    if logdensity_fn is None:
        raise ValueError(
            "source/Samplers/MAKLA.py::init_makla requires a scalar "
            "`logdensity_fn=...` argument (log density, = log p(x))."
        )
    if integrator not in INTEGRATORS:
        raise ValueError(
            f"Unknown integrator {integrator!r}. Choices: {list(INTEGRATORS)}")
    grads_per_step = INTEGRATORS[integrator]['grads_per_step']

    rng_key, subkey = random.split(rng_key)
    dim = beta.shape[-1]

    # JaxCodes/makla_jax expects lpost = energy (nlp). Flip sign:
    lpost      = lambda x: -logdensity_fn(x)
    grad_lpost = jax.grad(lpost)
    val_and_grad_nlp = jax.value_and_grad(lpost)
    if test_fn is None:
        test_fn = lambda x: x
        test_dim_eff = dim
    else:
        if test_dim is None:
            raise ValueError(
                "init_makla: `test_dim` must be provided when `test_fn` is given."
            )
        test_dim_eff = int(test_dim)

    if C is None:
        C = C_init * jnp.eye(dim)
    # If user passed C as a 1-D vector, it's a DIAGONAL preconditioner —
    # leave as-is. If 2-D, leave as-is. The kernel `_make_step_bound`
    # dispatches on `C.ndim` at build time and uses elementwise multiplication
    # for the 1-D case (O(d) per stage instead of O(d²)).

    beta = beta.copy()
    m = random.normal(subkey, shape=beta.shape)
    if mesh is not None:
        spec = NamedSharding(mesh, P('chain'))
        beta = jax.device_put(beta, spec)
        m = jax.device_put(m, spec)

    run_burnin, run_sample, run_sample_with_samples = _build_sharded_runners(
        lpost, grad_lpost, val_and_grad_nlp, test_fn, test_dim_eff,
        integrator=integrator, mesh=mesh)

    if vectorized_val_and_grad is not None:
        cv_logp, cg_logp = vectorized_val_and_grad(beta)
    else:
        cv_logp = vectorized_logdensity_fn(beta) if vectorized_logdensity_fn is not None \
                  else jax.vmap(logdensity_fn)(beta)
        cg_logp = vectorized_d_dx(beta) if vectorized_d_dx is not None \
                  else jax.vmap(jax.grad(logdensity_fn))(beta)

    cached_vals = -cv_logp
    # cached_kick = grad(lpost) preconditioned by C. For dense C (2-D),
    # this is `(-cg_logp) @ C`. For diagonal C (1-D vector), it's
    # elementwise: `(-cg_logp) * C`.
    if jnp.ndim(C) == 1:
        cached_kick = (-cg_logp) * C
    else:
        cached_kick = (-cg_logp) @ C

    if mesh is not None:
        spec = NamedSharding(mesh, P('chain'))
        cached_vals = jax.device_put(cached_vals, spec)
        cached_kick = jax.device_put(cached_kick, spec)

    return {
        'rng_key': rng_key,
        'beta': beta,
        'm': m,
        'cached_vals': cached_vals,
        'cached_kick': cached_kick,
        'h': h,
        'lr_accept_ratio': lr_accept_ratio,
        'min_h': min_h,
        'min_accept_prob': min_accept_prob,
        'alpha': alpha,
        'C': C,
        'dim': dim,
        'e': e,
        'C_init': C_init,
        'integrator': integrator,
        'grads_per_step': grads_per_step,
        '_run_burnin': run_burnin,
        '_run_sample': run_sample,
        '_run_sample_with_samples': run_sample_with_samples,
        'vectorized_log_pos': vectorized_logdensity_fn,
        'vectorized_val_and_grad': vectorized_val_and_grad,
        '_logdensity_fn': logdensity_fn,
        '_mesh': mesh,
        'test_dim': test_dim_eff,
        'running_sum_outer_X': jnp.zeros((test_dim_eff, test_dim_eff)),
        'last_num_iters': 0,
    }


def makla_jaxrun(state, num_iters, is_burnin=False):
    """Run `num_iters` sampling iters. Returns
    `(new_state, running_means, running_squared_means, running_accept_prob)`."""
    rng_key = state['rng_key']
    chain_keys = random.split(rng_key, state['beta'].shape[0] + 1)
    new_rng_key = chain_keys[0]
    per_chain_keys = chain_keys[1:]

    cv_in = state['cached_vals']
    if cv_in.ndim == 1:
        cv_in = cv_in.reshape(-1, 1)
    state_tuple = (state['beta'], state['m'],
                    cv_in, state['cached_kick'],
                    per_chain_keys)

    means, sqmeans, mean_acc, _, sum_outer_per_chain, final_state = state['_run_sample'](
        num_iters, state['alpha'], state['h'], state['C'], state_tuple)

    sum_outer_X = sum_outer_per_chain.sum(axis=0)

    beta_new, m_new, cv_new, ck_new, _keys_new = final_state
    if cv_new.ndim == 2 and cv_new.shape[-1] == 1:
        cv_new = cv_new.reshape(-1)

    new_state = {**state,
                 'rng_key': new_rng_key,
                 'beta': beta_new,
                 'm': m_new,
                 'cached_vals': cv_new,
                 'cached_kick': ck_new,
                 'running_sum_outer_X': sum_outer_X,
                 'last_num_iters': num_iters}

    mean_acc_scalar = mean_acc.mean()
    return new_state, means, sqmeans, mean_acc_scalar


def makla_jaxrun_with_samples(state, num_iters, thin=1, is_burnin=False):
    """Run `num_iters` MAKLA iterations and additionally return thinned
    chain positions.

    The `samples` buffer has shape `(n_thin, n_chains, d)` where
    `n_thin = num_iters // thin`. Sample `k` (0-indexed) is the chain
    state immediately after iteration `(k+1) * thin` -- i.e. samples are
    taken at iterations `thin, 2*thin, ..., n_thin*thin`. Iterations past
    `n_thin*thin` (if `num_iters % thin != 0`) are still executed but
    their endpoint is not saved as a sample.

    Parameters
    ----------
    state : dict
        State produced by `init_makla` (or a previous `makla_jaxrun*` call).
    num_iters : int
        Total number of MAKLA iterations to run.
    thin : int, default 1
        Sub-sampling interval. `thin=1` returns every sample; `thin=k`
        returns every k-th sample.
    is_burnin : bool, default False
        Forwarded to the kernel. (Kept for API symmetry with
        `makla_jaxrun`; base MAKLA's sample kernel ignores it.)

    Returns
    -------
    new_state : dict
        Final sampler state (same shape as `makla_jaxrun`).
    samples : jnp.ndarray of shape `(n_thin, n_chains, d)`
        Raw chain positions in the kernel's coordinate system (typically
        the Hessian-rescaled Y/Z-coords used by the bench's sample
        phase). Apply `test_fn` if you need test-statistic samples.
    running_means, running_squared_means, running_accept_prob :
        Running statistics aggregated over all `num_iters` iterations,
        identical in shape and meaning to `makla_jaxrun`'s outputs.

    Notes
    -----
    Memory: `samples` occupies `n_thin * n_chains * d * 8` bytes. For
    radon-scale runs (d=777, n_chains=140, num_iters=10000, thin=10) this
    is ~87 MB; pick `thin` accordingly.

    Implementation: the sample-saving loop is fully JIT-compiled in JAX
    (a single `lax.fori_loop` over `num_iters` with conditional in-buffer
    writes). The first call with a given `(n_thin, n_chains, d)` triggers
    a JIT compile; subsequent calls with the same shape reuse it.
    """
    if not (isinstance(num_iters, int) and num_iters > 0):
        raise ValueError(f"num_iters must be a positive int, got {num_iters!r}")
    if not (isinstance(thin, int) and thin > 0):
        raise ValueError(f"thin must be a positive int, got {thin!r}")
    n_thin = num_iters // thin
    if n_thin == 0:
        raise ValueError(
            f"thin={thin} > num_iters={num_iters}; cannot save any samples")

    rng_key = state['rng_key']
    n_chains = state['beta'].shape[0]
    d = state['beta'].shape[-1]
    chain_keys = random.split(rng_key, n_chains + 1)
    new_rng_key = chain_keys[0]
    per_chain_keys = chain_keys[1:]

    cv_in = state['cached_vals']
    if cv_in.ndim == 1:
        cv_in = cv_in.reshape(-1, 1)
    state_tuple = (state['beta'], state['m'],
                    cv_in, state['cached_kick'],
                    per_chain_keys)

    # Per-chain samples buffer: shape (n_chains, n_thin, d). The kernel's
    # per-chain function writes into a (n_thin, d) slice; vmap stacks
    # across the chain axis.
    samples_buf = jnp.zeros((n_chains, n_thin, d), dtype=state['beta'].dtype)
    if state.get('_mesh') is not None:
        samples_buf = jax.device_put(
            samples_buf, NamedSharding(state['_mesh'], P('chain')))

    means, sqmeans, mean_acc, _, samples_per_chain, final_state = \
        state['_run_sample_with_samples'](
            num_iters, thin, samples_buf,
            state['alpha'], state['h'], state['C'], state_tuple)

    # samples_per_chain has shape (n_chains, n_thin, d). Transpose to
    # the conventional (n_thin, n_chains, d) so axis 0 is "iteration".
    samples = jnp.transpose(samples_per_chain, (1, 0, 2))

    beta_new, m_new, cv_new, ck_new, _keys_new = final_state
    if cv_new.ndim == 2 and cv_new.shape[-1] == 1:
        cv_new = cv_new.reshape(-1)

    new_state = {**state,
                 'rng_key': new_rng_key,
                 'beta': beta_new,
                 'm': m_new,
                 'cached_vals': cv_new,
                 'cached_kick': ck_new,
                 'last_num_iters': num_iters}

    return new_state, samples, means, sqmeans, mean_acc.mean()


def sample_cov_from_state(state, running_means):
    """Compute the pooled sample covariance from the last makla_jaxrun output."""
    n_chains = running_means.shape[0]
    num_iters = int(state['last_num_iters'])
    N_total = n_chains * num_iters
    pooled_mean = running_means.mean(axis=0)
    pooled_2nd_mom = state['running_sum_outer_X'] / N_total
    cov = pooled_2nd_mom - jnp.outer(pooled_mean, pooled_mean)
    return cov
