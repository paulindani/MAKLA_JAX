"""Adaptive MALA sampler — Polyak-averaged ensemble cov + cached lpost +
cached grad. Wraps `.JaxCodes.adaptive_mala_jax.make_step` (a single file
that handles BOTH 1-system and 2-system variants via `num_systems`).

Per-iter cost: 1 (lpost, grad) call per ensemble (1 for 1-sys, 2 for
2-sys), fused via `vectorized_val_and_grad` if provided. Caches hold
(lpost, grad) at each system's CURRENT position; rolled forward on
accept, unchanged on reject. This brings adaptive MALA in line with the
adaptive-MAKLA caching pattern (`adaptive_makla_jax.py`).

State layout (mirrors AdaptiveMAKLA):

    beta_dict[i]  : ensemble i's current positions, shape (N, d)
    C_dict[i]     : ensemble i's Polyak-averaged cov estimate (d, d)
    cv_dict[i]    : lpost(beta_dict[i]) at the current positions, (N,)
    cg_dict[i]    : grad lpost(beta_dict[i])                   , (N, d)

Optional `mesh` enables `shard_map` parallelism with independent-shards
semantics: each shard runs its own self-referential adaptive MALA on its
ensemble chunk, with its own local cov estimate. No cross-shard
collectives.

Optional `test_fn`/`test_dim` lets running stats accumulate in a
transformed coord system (e.g. constrained X for ESS in the original
parameter space). Mirrors MAKLA's API.

The `partial_reset_rate` semantics from the 2026-04 adaptive-MAKLA cleanup
are honoured here as well.
"""

import jax
import jax.numpy as jnp
from jax.experimental.shard_map import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

# BaseSampler removed -- this module provides only the JIT *_jaxrun API.
from .JaxCodes.adaptive_mala_jax import make_step


def _get_beta(state):
    return jnp.concatenate(list(state['beta_dict'].values()), axis=0)


def _build_runner_1sys(jax_steps_fn, mesh):
    """JIT or shard_map'd 1-sys jax_steps.

    Sharded path: each shard runs its own self-referential adaptive MALA
    on its chain chunk, with its own LOCAL cov estimate. C1 is input as
    a single replicated start matrix (`P()`); the per-shard updated
    C1 is gathered as `P('chain')` by adding a leading shard axis inside
    `_shard_body`. Outside, `adaptive_mala_jaxrun` averages the per-shard
    covs to produce a single global estimate.
    """
    if mesh is None:
        return jax.jit(jax_steps_fn)

    def _shard_body(per_shard_keys, h, lr, e, eye,
                    counter, is_burnin, reset_cache, stop_reset_cache,
                    C1, beta1, cv1, cg1, num_iters, prr, cmn, dtr):
        key = per_shard_keys[0]
        out = jax_steps_fn(key, h, lr, e, eye,
                           counter, is_burnin, reset_cache, stop_reset_cache,
                           C1, beta1, cv1, cg1, num_iters, prr, cmn, dtr)
        (rng_key, h_o, lr_o, e_o, eye_o, cmn_o, dtr_o,
         counter_o, ib_o, rc_o, src_o, prr_o,
         C1_o, beta1_o, cv1_o, cg1_o,
         rm, rsm, rap, ni) = out
        # Add leading shard axis to rng_key and C1 so P('chain') gather
        # produces (n_shards, ...) outside.
        rng_key_w = jax.numpy.expand_dims(rng_key, 0)
        C1_w = jax.numpy.expand_dims(C1_o, 0)
        return (rng_key_w, h_o, lr_o, e_o, eye_o, cmn_o, dtr_o,
                counter_o, ib_o, rc_o, src_o, prr_o,
                C1_w, beta1_o, cv1_o, cg1_o,
                rm, rsm, rap, ni)

    in_specs = (P('chain'),                          # rng_key (per shard)
                P(), P(), P(), P(),                   # h, lr, e, eye
                P(), P(), P(), P(),                   # counter, is_burnin, reset_cache, stop
                P(),                                   # C1 (replicated start)
                P('chain'), P('chain'), P('chain'),    # beta1, cv1, cg1
                P(), P(), P(), P())                    # num_iters, prr, cov_max_norm, drift_trunc
    out_specs = (P('chain'),                          # rng_key
                 P(), P(), P(), P(), P(), P(),         # h, lr, e, eye, cov_max_norm, drift_trunc
                 P(), P(), P(), P(), P(),              # counter, is_burnin, reset, stop, prr
                 P('chain'),                           # C1 (per-shard, leading axis = shard idx)
                 P('chain'), P('chain'), P('chain'),    # beta1, cv1, cg1
                 P('chain'), P('chain'), P('chain'),    # rm, rsm, rap
                 P())                                   # num_iters

    sharded = shard_map(_shard_body, mesh=mesh,
                        in_specs=in_specs, out_specs=out_specs, check_rep=False)
    return jax.jit(sharded)


def _build_runner_2sys(jax_steps_fn, mesh):
    """JIT or shard_map'd 2-sys jax_steps. See `_build_runner_1sys` for the
    per-shard local-cov gather convention (extended to C1, C2 here)."""
    if mesh is None:
        return jax.jit(jax_steps_fn)

    def _shard_body(per_shard_keys, h, lr, e, eye,
                    counter, is_burnin, reset_cache, stop_reset_cache,
                    C1, C2, beta1, beta2, cv1, cv2, cg1, cg2,
                    num_iters, prr, cmn, dtr):
        key = per_shard_keys[0]
        out = jax_steps_fn(key, h, lr, e, eye,
                           counter, is_burnin, reset_cache, stop_reset_cache,
                           C1, C2, beta1, beta2, cv1, cv2, cg1, cg2,
                           num_iters, prr, cmn, dtr)
        (rng_key, h_o, lr_o, e_o, eye_o, cmn_o, dtr_o,
         counter_o, ib_o, rc_o, src_o, prr_o,
         C1_o, C2_o, beta1_o, beta2_o, cv1_o, cv2_o, cg1_o, cg2_o,
         rm, rsm, rap, ni) = out
        rng_key_w = jax.numpy.expand_dims(rng_key, 0)
        C1_w = jax.numpy.expand_dims(C1_o, 0)
        C2_w = jax.numpy.expand_dims(C2_o, 0)
        return (rng_key_w, h_o, lr_o, e_o, eye_o, cmn_o, dtr_o,
                counter_o, ib_o, rc_o, src_o, prr_o,
                C1_w, C2_w, beta1_o, beta2_o, cv1_o, cv2_o, cg1_o, cg2_o,
                rm, rsm, rap, ni)

    in_specs = (P('chain'),
                P(), P(), P(), P(),
                P(), P(), P(), P(),
                P(), P(),                              # C1, C2 (replicated start)
                P('chain'), P('chain'),                # beta1, beta2
                P('chain'), P('chain'),                # cv1, cv2
                P('chain'), P('chain'),                # cg1, cg2
                P(), P(), P(), P())                    # num_iters, prr, cov_max_norm, drift_trunc
    out_specs = (P('chain'),
                 P(), P(), P(), P(), P(), P(),         # h, lr, e, eye, cov_max_norm, drift_trunc
                 P(), P(), P(), P(), P(),
                 P('chain'), P('chain'),                # C1, C2 per-shard local
                 P('chain'), P('chain'),
                 P('chain'), P('chain'),
                 P('chain'), P('chain'),
                 P('chain'), P('chain'), P('chain'),
                 P())

    sharded = shard_map(_shard_body, mesh=mesh,
                        in_specs=in_specs, out_specs=out_specs, check_rep=False)
    return jax.jit(sharded)


def init_adaptive_mala(rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
                       h=1e-3, lr_accept_ratio=0.75, min_h=0.0,
                       min_accept_prob=0.5, C_init=1.0, e=1e-4,
                       num_systems=2, reset_cache=100, stop_reset_cache=0.5,
                       partial_reset_rate=0.0,
                       cov_max_norm=10000.0,
                       drift_trunc=10000.0,
                       vectorized_val_and_grad=None, logdensity_fn=None,
                       test_fn=None, test_dim=None, mesh=None):
    """Initialise adaptive MALA state."""
    rng_key, _ = jax.random.split(rng_key)
    dim = beta.shape[-1]
    eye = jnp.eye(dim)
    N = len(beta) // num_systems

    beta_dict = {i: beta[i * N: (i + 1) * N] for i in range(num_systems)}
    C_dict = {i: C_init * eye for i in range(num_systems)}

    if vectorized_val_and_grad is None:
        if logdensity_fn is not None:
            vectorized_val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(logdensity_fn)))
        else:
            @jax.jit
            def vectorized_val_and_grad(X):
                return vectorized_logdensity_fn(X), vectorized_d_dx(X)

    if test_fn is None:
        vectorized_test_fn = None
        test_dim_eff = dim
    else:
        if test_dim is None:
            raise ValueError("init_adaptive_mala: `test_dim` must be provided when `test_fn` is given.")
        vectorized_test_fn = jax.jit(jax.vmap(test_fn))
        test_dim_eff = int(test_dim)

    cv_dict = {}
    cg_dict = {}
    for i in range(num_systems):
        cv, cg = vectorized_val_and_grad(beta_dict[i])
        cv_dict[i] = cv
        cg_dict[i] = cg

    step_fn, jax_steps_fn = make_step(
        vectorized_logdensity_fn, vectorized_d_dx, num_systems=num_systems,
        vectorized_val_and_grad=vectorized_val_and_grad,
        vectorized_test_fn=vectorized_test_fn,
        test_dim=test_dim_eff if vectorized_test_fn is not None else None)
    jit_step = jax.jit(step_fn)
    if num_systems == 1:
        jit_jax_step = _build_runner_1sys(jax_steps_fn, mesh)
    else:
        jit_jax_step = _build_runner_2sys(jax_steps_fn, mesh)

    # Mesh-place chain-batched arrays.
    if mesh is not None:
        spec = NamedSharding(mesh, P('chain'))
        for i in range(num_systems):
            beta_dict[i] = jax.device_put(beta_dict[i], spec)
            cv_dict[i]   = jax.device_put(cv_dict[i],   spec)
            cg_dict[i]   = jax.device_put(cg_dict[i],   spec)

    state = {
        'rng_key': rng_key,
        'beta_dict': beta_dict,
        'C_dict': C_dict,
        'cv_dict': cv_dict,
        'cg_dict': cg_dict,
        'h': h,
        'lr_accept_ratio': lr_accept_ratio,
        'min_h': min_h,
        'min_accept_prob': min_accept_prob,
        'dim': dim,
        'test_dim': test_dim_eff,
        'e': e,
        'eye': eye,
        'C_init': C_init,
        'num_systems': num_systems,
        'iter': 1,
        'reset_cache': reset_cache,
        'stop_reset_cache': stop_reset_cache,
        'partial_reset_rate': partial_reset_rate,
        'cov_max_norm': cov_max_norm,
        'drift_trunc': drift_trunc,
        'jit_step': jit_step,
        'jit_jax_step': jit_jax_step,
        'vectorized_log_pos': vectorized_logdensity_fn,
        'vectorized_val_and_grad': vectorized_val_and_grad,
        '_mesh': mesh,
    }
    state['beta'] = _get_beta(state)
    return state


def adaptive_mala_jaxrun(state, num_iters, is_burnin=False):
    prr = state.get('partial_reset_rate', 0.0)
    cmn = state.get('cov_max_norm', float('inf'))
    dtr = state.get('drift_trunc',  float('inf'))
    rng_key_in = state['rng_key']
    mesh = state.get('_mesh')
    if mesh is not None:
        n_shards = mesh.devices.size
        all_keys = jax.random.split(rng_key_in, n_shards + 1)
        new_rng_key = all_keys[0]
        keys_in = all_keys[1:]
    else:
        new_rng_key = jax.random.split(rng_key_in)[0]
        keys_in = rng_key_in

    if state['num_systems'] == 1:
        out_vals = state['jit_jax_step'](
            keys_in, state['h'], state['lr_accept_ratio'],
            state['e'], state['eye'],
            state['iter'], is_burnin, state['reset_cache'], state['stop_reset_cache'],
            state['C_dict'][0], state['beta_dict'][0],
            state['cv_dict'][0], state['cg_dict'][0],
            num_iters, prr, cmn, dtr)
        (_, _, _, _, _, _, _,
         iteration, _, _, _, _,
         C0, beta0, cv0, cg0,
         running_means, running_squared_means, running_accept_prob, _) = out_vals

        # If sharded, C0 is per-shard (n_shards, d, d). Average to get a
        # single global cov (matches MAKLA's averaging in finalize_*).
        if mesh is not None and C0.ndim == 3:
            C0 = jnp.mean(C0, axis=0)

        new_beta_dict = {0: beta0}
        new_C_dict    = {0: C0}
        new_cv_dict   = {0: cv0}
        new_cg_dict   = {0: cg0}
    else:
        out_vals = state['jit_jax_step'](
            keys_in, state['h'], state['lr_accept_ratio'],
            state['e'], state['eye'],
            state['iter'], is_burnin, state['reset_cache'], state['stop_reset_cache'],
            state['C_dict'][0], state['C_dict'][1],
            state['beta_dict'][0], state['beta_dict'][1],
            state['cv_dict'][0], state['cv_dict'][1],
            state['cg_dict'][0], state['cg_dict'][1],
            num_iters, prr, cmn, dtr)
        (_, _, _, _, _, _, _,
         iteration, _, _, _, _,
         C0, C1, beta0, beta1, cv0, cv1, cg0, cg1,
         running_means, running_squared_means, running_accept_prob, _) = out_vals

        if mesh is not None and C0.ndim == 3:
            C0 = jnp.mean(C0, axis=0)
            C1 = jnp.mean(C1, axis=0)

        new_beta_dict = {0: beta0, 1: beta1}
        new_C_dict    = {0: C0,    1: C1}
        new_cv_dict   = {0: cv0,   1: cv1}
        new_cg_dict   = {0: cg0,   1: cg1}

    mean_acc_scalar = jnp.mean(running_accept_prob)

    new_state = {**state,
                 'rng_key': new_rng_key,
                 'beta_dict': new_beta_dict,
                 'C_dict':    new_C_dict,
                 'cv_dict':   new_cv_dict,
                 'cg_dict':   new_cg_dict,
                 'iter':      iteration}
    new_state['beta'] = _get_beta(new_state)
    return new_state, running_means, running_squared_means, mean_acc_scalar
