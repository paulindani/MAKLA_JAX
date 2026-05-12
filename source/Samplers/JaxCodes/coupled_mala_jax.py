"""Coupled MALA inner kernel — two ensembles, each propagated using the
OTHER ensemble's instantaneous covariance, with cached lpost + grad.

Per-iter cost: 2 (lpost, grad) calls (one per system, fused) + 2
covariance computations + 2 Cholesky factorisations. Caches hold (lpost,
grad) at each system's CURRENT position; rolled forward on accept,
unchanged on reject. This matches the MAKLA-family caching pattern in
`source/Samplers/JaxCodes/makla_jax.py`.

Coupling pattern:
  * propagate beta1 with metric M2 = cov(beta2) + e*I
  * propagate beta2 with metric M1 = cov(beta1_new) + e*I
This breaks the self-referential bias of using a system's own cov to
propagate itself. (The instantaneous-cov coupling here differs from the
Polyak-averaged coupling in `adaptive_mala_jax.py`'s 2-sys variant.)

Ensemble-style: user provides batched
`vectorized_logdensity_fn`/`vectorized_d_dx` (or fused
`vectorized_val_and_grad`); kernel operates on (n_chains_per_sys, d).
"""

import jax

from source.utils import covariance


def make_step(vectorized_logdensity_fn, vectorized_d_dx,
              vectorized_val_and_grad=None,
              vectorized_test_fn=None, test_dim=None):
    """Build (step, jax_steps) for cached coupled MALA.

    `vectorized_test_fn` / `test_dim`: optional running-stat coord transform
    (see mala_jax.py::make_step). Default: identity.
    """
    use_fused = vectorized_val_and_grad is not None
    use_test = vectorized_test_fn is not None
    if use_test and test_dim is None:
        raise ValueError(
            "make_step: `test_dim` must be supplied when `vectorized_test_fn` is given.")

    def _val_and_grad(beta):
        if use_fused:
            return vectorized_val_and_grad(beta)
        return vectorized_logdensity_fn(beta), vectorized_d_dx(beta)

    def _track_value(beta):
        return vectorized_test_fn(beta) if use_test else beta

    def langevin_step(rng_key, h, C, sqrt_C, beta, cached_vals, cached_grad):
        """One MALA step using the supplied metric C and chol factor sqrt_C.

        See `mala_jax.py::langevin_step` for the derivation. C may differ
        between iters (it's the OTHER ensemble's instantaneous cov here).
        """
        cached_kick = cached_grad @ C

        rng_key, k_n, k_u = jax.random.split(rng_key, num=3)
        normal = jax.random.normal(k_n, shape=beta.shape)

        new_beta = beta + h * cached_kick \
                 + jax.numpy.sqrt(2 * h) * normal @ sqrt_C.T

        new_vals, new_grad = _val_and_grad(new_beta)
        new_kick = new_grad @ C

        d = new_beta - beta
        log_q_new_given_old = 0.5 * jax.numpy.einsum('ni,ni->n', d, cached_grad) \
                            - 0.25 * h * jax.numpy.einsum('ni,ni->n', cached_grad, cached_kick)
        log_q_old_given_new = -0.5 * jax.numpy.einsum('ni,ni->n', d, new_grad) \
                            - 0.25 * h * jax.numpy.einsum('ni,ni->n', new_grad, new_kick)
        delta = (new_vals - cached_vals) + (log_q_old_given_new - log_q_new_given_old)

        alphas = jax.random.uniform(k_u, shape=delta.shape)
        accept = jax.numpy.log(alphas) < delta
        accept = accept & (~jax.numpy.isnan(new_beta).any(axis=-1))

        beta_out = jax.numpy.where(accept[:, None], new_beta, beta)
        cv_out   = jax.numpy.where(accept,         new_vals, cached_vals)
        cg_out   = jax.numpy.where(accept[:, None], new_grad, cached_grad)

        # Per-chain accept (see mala_jax.py for rationale).
        return rng_key, accept.astype(jax.numpy.float64), beta_out, cv_out, cg_out

    def step(rng_key, h, e, eye,
             beta1, beta2, cached_vals1, cached_vals2, cached_grad1, cached_grad2):
        """One coupled iter: propagate beta1 with chol(cov(beta2)+eI), then
        propagate beta2 with chol(cov(beta1_new)+eI)."""
        # System 1 sees system 2's cov.
        C2 = covariance(beta2) + e * eye
        sqrt_C2 = jax.numpy.linalg.cholesky(C2, upper=False)
        rng_key, acc1, beta1, cached_vals1, cached_grad1 = langevin_step(
            rng_key, h, C2, sqrt_C2, beta1, cached_vals1, cached_grad1)

        # System 2 sees system 1's cov (post-step).
        C1 = covariance(beta1) + e * eye
        sqrt_C1 = jax.numpy.linalg.cholesky(C1, upper=False)
        rng_key, acc2, beta2, cached_vals2, cached_grad2 = langevin_step(
            rng_key, h, C1, sqrt_C1, beta2, cached_vals2, cached_grad2)

        return (rng_key, (acc1 + acc2) / 2,
                beta1, beta2, cached_vals1, cached_vals2, cached_grad1, cached_grad2)

    def _h_jitter(rng_key, h, lr_accept_ratio):
        """Per-step h jitter -- matches `JaxCodes/makla_jax.py::_h_jitter` form."""
        rng_key, k = jax.random.split(rng_key)
        xis = jax.random.uniform(k, [2])
        h_eff = h * jax.numpy.where(
            xis[0] < lr_accept_ratio,
            1.0,
            1.0 - xis[1] ** (1.0 / 3.0))
        return rng_key, h_eff

    def jax_inner_loop(ii, val):
        (rng_key, h, lr_accept_ratio, e, eye,
         beta1, beta2, cached_vals1, cached_vals2, cached_grad1, cached_grad2,
         running_means, running_squared_means, running_accept_prob, num_iters) = val

        rng_key, h_eff = _h_jitter(rng_key, h, lr_accept_ratio)

        (rng_key, accept_prob,
         beta1, beta2, cached_vals1, cached_vals2,
         cached_grad1, cached_grad2) = step(
            rng_key, h_eff, e, eye,
            beta1, beta2, cached_vals1, cached_vals2, cached_grad1, cached_grad2)

        # Pool both ensembles' positions in (optionally) test_fn coords.
        track = (_track_value(beta1) + _track_value(beta2)) / 2
        running_means = running_means + track / num_iters
        running_squared_means = running_squared_means + ((_track_value(beta1) ** 2 + _track_value(beta2) ** 2) / (2 * num_iters))
        running_accept_prob = running_accept_prob + accept_prob / num_iters

        return (rng_key, h, lr_accept_ratio, e, eye,
                beta1, beta2, cached_vals1, cached_vals2, cached_grad1, cached_grad2,
                running_means, running_squared_means, running_accept_prob, num_iters)

    def jax_steps(rng_key, h, lr_accept_ratio, e, eye,
                   beta1, beta2, cached_vals1, cached_vals2,
                   cached_grad1, cached_grad2, num_iters):
        # Force float64 for accumulators (see mala_jax.py for rationale).
        # `running_accept_prob` is per-chain (shape (n_per_system,)) so
        # `shard_map` with `P('chain')` gathers it cleanly across shards.
        n = beta1.shape[0]
        td = test_dim if use_test else beta1.shape[-1]
        running_means = jax.numpy.zeros((n, td), dtype=jax.numpy.float64)
        running_squared_means = jax.numpy.zeros((n, td), dtype=jax.numpy.float64)
        running_accept_prob = jax.numpy.zeros(n, dtype=jax.numpy.float64)

        val = (rng_key, h, lr_accept_ratio, e, eye,
               beta1, beta2, cached_vals1, cached_vals2, cached_grad1, cached_grad2,
               running_means, running_squared_means, running_accept_prob, num_iters)

        val = jax.lax.fori_loop(0, num_iters, jax_inner_loop, val)
        return val

    return step, jax_steps
