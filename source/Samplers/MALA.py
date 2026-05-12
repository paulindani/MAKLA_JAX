"""Basic MALA sampler — ensemble Metropolis-Adjusted Langevin with cached
lpost + grad. Wraps `.JaxCodes.mala_jax.make_step`.

Per-iter cost: 1 (lpost, grad) call (fused via `vectorized_val_and_grad` if
provided). Caches `cached_vals` (lpost) and `cached_grad` (raw grad) at the
chain's CURRENT position; rolled forward on accept, unchanged on reject.
This matches the MAKLA-family caching pattern in
`source/Samplers/JaxCodes/makla_jax.py`.

Optional `mesh` parameter enables `shard_map` parallelism across the
'chain' axis: chain-batched arrays (beta, caches, per-shard rng_key,
running stats) are partitioned across devices, replicated arrays
(h, lr_accept_ratio, C, sqrt_C, num_iters) broadcast.

Optional `test_fn` (single-chain, scalar input → test_dim-vector output)
maps the chain coords to the space in which running stats are accumulated
(e.g. for ESS in constrained X coords given chains running in
Hessian-rescaled Y coords). Mirrors MAKLA's `test_fn`/`test_dim` API.
"""

import jax
import jax.numpy as jnp
from jax.experimental.shard_map import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

# BaseSampler removed -- this module provides only the JIT *_jaxrun API.
from .JaxCodes.mala_jax import make_step


def _build_runner(jax_steps_fn, mesh):
    """Wrap `jax_steps_fn` in a JIT'd shard_map across the 'chain' axis (if
    mesh given), else just JIT it directly.

    Sharded path: rng_key is pre-split into n_shards keys before each call
    (handled in `mala_jaxrun`); shard_map distributes one key per shard.
    Chain-batched arrays are sharded; scalars / matrices are replicated.
    """
    if mesh is None:
        return jax.jit(jax_steps_fn)

    n_shards = mesh.devices.size

    def _shard_body(per_shard_keys, h, lr, C, sqrt_C, beta, cv, cg, num_iters):
        # `per_shard_keys` shape (1, key_dim) due to P('chain') sharding of
        # the (n_shards, key_dim) input. Extract the scalar key (key_dim,).
        key = per_shard_keys[0]
        out = jax_steps_fn(key, h, lr, C, sqrt_C, beta, cv, cg, num_iters)
        # Add a leading axis to the returned rng_key so the P('chain')
        # output spec gathers it back to (n_shards, key_dim).
        (rk_o, h_o, lr_o, C_o, sqrt_C_o, beta_o, cv_o, cg_o,
         rm, rsm, rap, ni) = out
        rk_o = jax.numpy.expand_dims(rk_o, 0)
        return (rk_o, h_o, lr_o, C_o, sqrt_C_o, beta_o, cv_o, cg_o,
                rm, rsm, rap, ni)

    in_specs = (P('chain'),                # rng_key (per shard)
                P(), P(),                   # h, lr_accept_ratio
                P(), P(),                   # C, sqrt_C
                P('chain'), P('chain'), P('chain'),  # beta, cached_vals, cached_grad
                P())                        # num_iters
    # Output mirror of jax_steps return: jax_inner_loop's val tuple.
    out_specs = (P('chain'),                # rng_key
                 P(), P(),                   # h, lr_accept_ratio
                 P(), P(),                   # C, sqrt_C
                 P('chain'), P('chain'), P('chain'),  # beta, cv, cg
                 P('chain'), P('chain'), P('chain'),  # rm, rsm, rap (per-chain)
                 P())                        # num_iters

    sharded = shard_map(
        _shard_body, mesh=mesh,
        in_specs=in_specs, out_specs=out_specs, check_rep=False)
    return jax.jit(sharded)


def init_mala(rng_key, vectorized_logdensity_fn, vectorized_d_dx, beta,
              h=1e-3, lr_accept_ratio=0.75, min_h=0.0,
              min_accept_prob=0.5, C_init=1.0, e=1e-4,
              vectorized_val_and_grad=None, logdensity_fn=None,
              test_fn=None, test_dim=None, mesh=None):
    """Initialise basic MALA state.

    See module docstring for `mesh` / `test_fn` semantics.

    `logdensity_fn` (scalar) is the recommended way to enable fused
    `value_and_grad`: when provided we build
    `jit(vmap(value_and_grad(logdensity_fn)))` automatically.
    """
    rng_key, _ = jax.random.split(rng_key)
    dim = beta.shape[-1]
    eye = jnp.eye(dim)

    # Build fused val_and_grad if not supplied.
    if vectorized_val_and_grad is None:
        if logdensity_fn is not None:
            vectorized_val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(logdensity_fn)))
        else:
            @jax.jit
            def vectorized_val_and_grad(X):
                return vectorized_logdensity_fn(X), vectorized_d_dx(X)

    # Optional test_fn: build vmap'd version once.
    if test_fn is None:
        vectorized_test_fn = None
        test_dim_eff = dim
    else:
        if test_dim is None:
            raise ValueError("init_mala: `test_dim` must be provided when `test_fn` is given.")
        vectorized_test_fn = jax.jit(jax.vmap(test_fn))
        test_dim_eff = int(test_dim)

    # Initial caches at the start positions.
    cached_vals, cached_grad = vectorized_val_and_grad(beta)

    step_fn, jax_steps_fn = make_step(
        vectorized_logdensity_fn, vectorized_d_dx,
        vectorized_val_and_grad=vectorized_val_and_grad,
        vectorized_test_fn=vectorized_test_fn,
        test_dim=test_dim_eff if vectorized_test_fn is not None else None)
    jit_step = jax.jit(step_fn)
    jit_jax_step = _build_runner(jax_steps_fn, mesh)

    # Place chain-batched arrays on the mesh (if any) so the sharded JIT
    # sees zero-copy local slices on each device.
    if mesh is not None:
        spec = NamedSharding(mesh, P('chain'))
        beta = jax.device_put(beta, spec)
        cached_vals = jax.device_put(cached_vals, spec)
        cached_grad = jax.device_put(cached_grad, spec)

    return {
        'rng_key': rng_key,
        'beta': beta,
        'cached_vals': cached_vals,
        'cached_grad': cached_grad,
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


def mala_jaxrun(state, num_iters, is_burnin=False):
    rng_key_in = state['rng_key']
    mesh = state.get('_mesh')

    # Sharded path expects a (n_shards, key_dim) keys array; non-sharded
    # path expects a single key.
    if mesh is not None:
        n_shards = mesh.devices.size
        all_keys = jax.random.split(rng_key_in, n_shards + 1)
        new_rng_key_master = all_keys[0]
        per_shard_keys = all_keys[1:]                # (n_shards, key_dim)
        keys_in = per_shard_keys
    else:
        keys_in = rng_key_in

    out_vals = state['jit_jax_step'](
        keys_in, state['h'], state['lr_accept_ratio'],
        state['C'], state['sqrt_C'], state['beta'],
        state['cached_vals'], state['cached_grad'], num_iters)
    (rng_key_out, _, _, _, _, beta,
     cached_vals, cached_grad,
     running_means, running_squared_means, running_accept_prob, _) = out_vals

    # If we sharded, fold the per-shard return keys back into a single
    # master key. Non-sharded path returns a single key directly.
    if mesh is not None:
        new_rng_key = new_rng_key_master
    else:
        new_rng_key = rng_key_out

    # `running_accept_prob` is per-chain (shape (n_chains,)). Take .mean()
    # over chains for the headline scalar.
    mean_acc_scalar = jnp.mean(running_accept_prob)

    new_state = {**state,
                 'rng_key': new_rng_key,
                 'beta': beta,
                 'cached_vals': cached_vals,
                 'cached_grad': cached_grad}
    return new_state, running_means, running_squared_means, mean_acc_scalar
