"""Coupled MALA sampler — two ensembles, each propagated using the OTHER
ensemble's instantaneous covariance, with cached lpost + grad. Wraps
`.JaxCodes.coupled_mala_jax.make_step`.

Per-iter cost: 2 (lpost, grad) calls (one per system, fused via
`vectorized_val_and_grad`) + 2 covariance + 2 Cholesky factorisations.
Caches are threaded through the same way as in `MALA.py` /
`JaxCodes/makla_jax.py`.

Optional `mesh` parameter enables `shard_map` parallelism with
`independent_shards` semantics (each shard runs an independent coupled
MALA on its own ensemble pair, with its own local cov, no cross-shard
collectives). For CPU with small models this is much faster than a
global-cov path with psum collectives.
"""

import jax
import jax.numpy as jnp
from jax.experimental.shard_map import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

# BaseSampler removed -- this module provides only the JIT *_jaxrun API.
from .JaxCodes.coupled_mala_jax import make_step


def _build_runner(jax_steps_fn, mesh):
    """JIT-shard_map wrap (or just jit if mesh is None)."""
    if mesh is None:
        return jax.jit(jax_steps_fn)

    def _shard_body(per_shard_keys, h, lr, e, eye,
                    beta1, beta2, cv1, cv2, cg1, cg2, num_iters):
        key = per_shard_keys[0]
        out = jax_steps_fn(key, h, lr, e, eye,
                             beta1, beta2, cv1, cv2, cg1, cg2, num_iters)
        (rk_o, h_o, lr_o, e_o, eye_o,
         b1_o, b2_o, cv1_o, cv2_o, cg1_o, cg2_o,
         rm, rsm, rap, ni) = out
        rk_o = jax.numpy.expand_dims(rk_o, 0)
        return (rk_o, h_o, lr_o, e_o, eye_o,
                b1_o, b2_o, cv1_o, cv2_o, cg1_o, cg2_o,
                rm, rsm, rap, ni)

    in_specs = (P('chain'),                          # per-shard rng_key
                P(), P(),                             # h, lr_accept_ratio
                P(), P(),                             # e, eye
                P('chain'), P('chain'),               # beta1, beta2
                P('chain'), P('chain'),               # cv1, cv2
                P('chain'), P('chain'),               # cg1, cg2
                P())                                  # num_iters
    out_specs = (P('chain'),                          # rng_key
                 P(), P(),                             # h, lr
                 P(), P(),                             # e, eye
                 P('chain'), P('chain'),               # beta1, beta2
                 P('chain'), P('chain'),               # cv1, cv2
                 P('chain'), P('chain'),               # cg1, cg2
                 P('chain'), P('chain'), P('chain'),   # rm, rsm, rap
                 P())                                  # num_iters

    sharded = shard_map(
        _shard_body, mesh=mesh,
        in_specs=in_specs, out_specs=out_specs, check_rep=False)
    return jax.jit(sharded)


def init_coupled_mala(rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
                      h=1e-3, lr_accept_ratio=0.75, min_h=0.0,
                      min_accept_prob=0.5, C_init=1.0, e=1e-4,
                      vectorized_val_and_grad=None, logdensity_fn=None,
                      test_fn=None, test_dim=None, mesh=None):
    """Initialise coupled MALA state (two equal-sized ensembles).

    `beta` is split into `beta1 = beta[:N]` and `beta2 = beta[N:]` where
    `N = len(beta) // 2`. Each ensemble keeps its own (lpost, grad) caches.

    See `init_mala` for the `mesh`, `test_fn`/`test_dim`, and
    `logdensity_fn` / `vectorized_val_and_grad` auto-build conventions.
    """
    rng_key, _ = jax.random.split(rng_key)
    N = len(beta) // 2
    dim = beta.shape[-1]
    eye = jnp.eye(dim)

    beta1 = beta[:N].copy()
    beta2 = beta[N:].copy()

    # Build fused val_and_grad if not supplied.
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
            raise ValueError("init_coupled_mala: `test_dim` must be provided when `test_fn` is given.")
        vectorized_test_fn = jax.jit(jax.vmap(test_fn))
        test_dim_eff = int(test_dim)

    # Per-system caches at start positions.
    cached_vals1, cached_grad1 = vectorized_val_and_grad(beta1)
    cached_vals2, cached_grad2 = vectorized_val_and_grad(beta2)

    step_fn, jax_steps_fn = make_step(
        vectorized_logdensity_fn, vectorized_d_dx,
        vectorized_val_and_grad=vectorized_val_and_grad,
        vectorized_test_fn=vectorized_test_fn,
        test_dim=test_dim_eff if vectorized_test_fn is not None else None)
    jit_step = jax.jit(step_fn)
    jit_jax_step = _build_runner(jax_steps_fn, mesh)

    # Mesh-place chain arrays.
    if mesh is not None:
        spec = NamedSharding(mesh, P('chain'))
        beta1 = jax.device_put(beta1, spec)
        beta2 = jax.device_put(beta2, spec)
        cached_vals1 = jax.device_put(cached_vals1, spec)
        cached_vals2 = jax.device_put(cached_vals2, spec)
        cached_grad1 = jax.device_put(cached_grad1, spec)
        cached_grad2 = jax.device_put(cached_grad2, spec)

    return {
        'rng_key': rng_key,
        'beta1': beta1,
        'beta2': beta2,
        'beta': jnp.concatenate([beta1, beta2], axis=0),
        'cached_vals1': cached_vals1,
        'cached_vals2': cached_vals2,
        'cached_grad1': cached_grad1,
        'cached_grad2': cached_grad2,
        'h': h,
        'lr_accept_ratio': lr_accept_ratio,
        'min_h': min_h,
        'min_accept_prob': min_accept_prob,
        'C': C_init * eye,
        'sqrt_C': jnp.sqrt(C_init) * eye,
        'dim': dim,
        'test_dim': test_dim_eff,
        'e': e,
        'eye': eye,
        'C_init': C_init,
        'jit_step': jit_step,
        'jit_jax_step': jit_jax_step,
        'vectorized_log_pos': vectorized_logdensity_fn,
        'vectorized_val_and_grad': vectorized_val_and_grad,
        '_mesh': mesh,
    }


def coupled_mala_jaxrun(state, num_iters, is_burnin=False):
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

    out_vals = state['jit_jax_step'](
        keys_in, state['h'], state['lr_accept_ratio'],
        state['e'], state['eye'],
        state['beta1'], state['beta2'],
        state['cached_vals1'], state['cached_vals2'],
        state['cached_grad1'], state['cached_grad2'], num_iters)
    (rng_key_out, _, _, _, _,
     beta1, beta2, cached_vals1, cached_vals2, cached_grad1, cached_grad2,
     running_means, running_squared_means, running_accept_prob, _) = out_vals

    mean_acc_scalar = jnp.mean(running_accept_prob)

    new_state = {**state,
                 'rng_key': new_rng_key,
                 'beta1': beta1,
                 'beta2': beta2,
                 'beta': jnp.concatenate([beta1, beta2], axis=0),
                 'cached_vals1': cached_vals1,
                 'cached_vals2': cached_vals2,
                 'cached_grad1': cached_grad1,
                 'cached_grad2': cached_grad2}
    return new_state, running_means, running_squared_means, mean_acc_scalar
