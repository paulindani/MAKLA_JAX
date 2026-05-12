"""Basic MALA inner kernel — Metropolis-Adjusted Langevin with cached
lpost + cached gradient at the chain's CURRENT position.

Per-iter cost: 1 (lpost, grad) call at the proposed position. Caches
hold (lpost, grad) at the CURRENT chain state; rolled forward on accept,
kept unchanged on reject. This matches the MAKLA-family caching pattern
in `source/Samplers/JaxCodes/makla_jax.py` and brings MALA's per-step model-
eval cost down from 2× to 1× (the previous implementation called lpost
and grad at BOTH x and x' every step).

This is the ENSEMBLE-style kernel: the user provides batched
`vectorized_logdensity_fn` / `vectorized_d_dx` (or a fused
`vectorized_val_and_grad`), and the kernel operates on the
(n_chains, d) state directly. No internal vmap over chains.

Convention (matches the previous MALA): `C` is the metric M (positive-
definite, symmetric), and `sqrt_C` is its Cholesky factor (lower-tri,
sqrt_C @ sqrt_C.T = M). The proposal is

    x'  =  x + h * grad@M  +  sqrt(2h) * z @ chol(M).T,    z ~ N(0, I).

In the MH log-ratio the symmetric (x'-x)^T M^{-1} (x'-x) term cancels,
so the ratio is computable from grad alone (no M^{-1} needed):

    log α = log p(x') - log p(x)
            + log q(x|x')  - log q(x'|x)
    log q(x'|x) = const  + 0.5 * (x' - x) · grad_x  - 0.25 * h * grad_x^T M grad_x.

`grad_x^T M grad_x = grad_x · (grad_x @ M)`, and we materialize that
preconditioned form (`kick = grad @ C`) once per step for both the drift
and the MH ratio.

Per-step h jitter (matches `source/Samplers/JaxCodes/makla_jax.py`):

    with prob `lr_accept_ratio` (default 0.75):  h_eff = h
    otherwise:                                   h_eff = h * (1 - z^(1/3)),  z ~ U(0,1)

E[h_eff] = lr_accept_ratio * h + (1 - lr_accept_ratio) * 0.25 * h.
Default 0.75 gives E[h_eff] = 0.8125 * h.
"""

import jax


def make_step(vectorized_logdensity_fn, vectorized_d_dx,
              vectorized_val_and_grad=None,
              vectorized_test_fn=None, test_dim=None):
    """Build (langevin_step, jax_steps) for cached MALA.

    `vectorized_val_and_grad` (vmap'd `value_and_grad(lpost)`): when supplied,
    the per-step model eval is a single fused call. Otherwise we fall back
    to separate `vectorized_logdensity_fn(beta)` and `vectorized_d_dx(beta)`
    (XLA's CSE typically catches the duplicate forward pass, but the fused
    path is unambiguous and ~20% faster on cold compiles).

    `vectorized_test_fn` (optional, vmap'd): applied to chain positions
    before accumulating running means / sqmeans, so the bench can track
    stats in a transformed coord system (e.g. constrained X for ESS in
    the original parameter space). `test_dim` is the output dim per chain.
    Both must be passed together. Default: identity (means/sqmeans
    accumulated in the kernel's chain coords).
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
        """One cached MALA step.

        Inputs at the chain's current position:
          cached_vals[i]  =  log p(beta[i])
          cached_grad[i]  =  grad log p(beta[i])

        Returns (rng_key, accept_prob_mean, beta_out, cv_out, cg_out)
        where cv_out / cg_out are caches at the new chain positions
        (rolled forward on accept, unchanged on reject).
        """
        # `cached_kick = grad@C = grad@M` (since C is symmetric metric).
        # Recomputed each step because C may change iter-to-iter (adaptive
        # variants). For fixed-C basic MALA the cost is one O(d^2) matmul.
        cached_kick = cached_grad @ C

        rng_key, k_n, k_u = jax.random.split(rng_key, num=3)
        normal = jax.random.normal(k_n, shape=beta.shape)

        # Proposal: x' = x + h * grad@M + sqrt(2h) * z @ chol(M).T
        new_beta = beta + h * cached_kick \
                 + jax.numpy.sqrt(2 * h) * normal @ sqrt_C.T

        # Single fused (lpost, grad) call at the proposed position.
        new_vals, new_grad = _val_and_grad(new_beta)
        new_kick = new_grad @ C

        # MH log α = log p(x') - log p(x) + log q(x|x') - log q(x'|x)
        # log q(new|old) = 0.5 * (new - old) · cached_grad - 0.25*h*cached_grad·cached_kick
        # log q(old|new) = -0.5 * (new - old) · new_grad   - 0.25*h*new_grad   ·new_kick
        d = new_beta - beta
        log_q_new_given_old = 0.5 * jax.numpy.einsum('ni,ni->n', d, cached_grad) \
                            - 0.25 * h * jax.numpy.einsum('ni,ni->n', cached_grad, cached_kick)
        log_q_old_given_new = -0.5 * jax.numpy.einsum('ni,ni->n', d, new_grad) \
                            - 0.25 * h * jax.numpy.einsum('ni,ni->n', new_grad, new_kick)
        delta = (new_vals - cached_vals) + (log_q_old_given_new - log_q_new_given_old)

        alphas = jax.random.uniform(k_u, shape=delta.shape)
        accept = jax.numpy.log(alphas) < delta
        accept = accept & (~jax.numpy.isnan(new_beta).any(axis=-1))

        # Branch-free select (no nan_to_num arithmetic needed; jnp.where
        # drops the rejected branch cleanly).
        beta_out = jax.numpy.where(accept[:, None], new_beta, beta)
        cv_out   = jax.numpy.where(accept,         new_vals, cached_vals)
        cg_out   = jax.numpy.where(accept[:, None], new_grad, cached_grad)

        # Return PER-CHAIN accept (float). Caller accumulates per-chain
        # then takes .mean() over chains -- this lets `shard_map` gather
        # accept rates with `P('chain')` rather than needing a psum.
        return rng_key, accept.astype(jax.numpy.float64), beta_out, cv_out, cg_out

    def _h_jitter(rng_key, h, lr_accept_ratio):
        """Per-step h jitter — matches `JaxCodes/makla_jax.py::_h_jitter` form."""
        rng_key, k = jax.random.split(rng_key)
        xis = jax.random.uniform(k, [2])
        h_eff = h * jax.numpy.where(
            xis[0] < lr_accept_ratio,
            1.0,
            1.0 - xis[1] ** (1.0 / 3.0))
        return rng_key, h_eff

    def jax_inner_loop(ii, val):
        (rng_key, h, lr_accept_ratio, C, sqrt_C, beta,
         cached_vals, cached_grad,
         running_means, running_squared_means, running_accept_prob, num_iters) = val

        rng_key, h_eff = _h_jitter(rng_key, h, lr_accept_ratio)

        rng_key, accept_prob, beta, cached_vals, cached_grad = langevin_step(
            rng_key, h_eff, C, sqrt_C, beta, cached_vals, cached_grad)

        # Apply optional per-chain test transform before accumulating.
        track = _track_value(beta)
        running_means = running_means + track / num_iters
        running_squared_means = running_squared_means + (track ** 2) / num_iters
        running_accept_prob = running_accept_prob + accept_prob / num_iters

        return (rng_key, h, lr_accept_ratio, C, sqrt_C, beta,
                cached_vals, cached_grad,
                running_means, running_squared_means, running_accept_prob, num_iters)

    def jax_steps(rng_key, h, lr_accept_ratio, C, sqrt_C, beta,
                   cached_vals, cached_grad, num_iters):
        # Force float64 for the running accumulators -- accept_mask.mean()
        # returns float32 (JAX bool-to-float promotion), which over O(10^5)+
        # iters can push running_accept_prob slightly above 1.
        # `running_accept_prob` is per-chain (shape (n,)) so `shard_map`
        # with `P('chain')` gathers it cleanly across shards.
        n = beta.shape[0]
        td = test_dim if use_test else beta.shape[-1]
        running_means = jax.numpy.zeros((n, td), dtype=jax.numpy.float64)
        running_squared_means = jax.numpy.zeros((n, td), dtype=jax.numpy.float64)
        running_accept_prob = jax.numpy.zeros(n, dtype=jax.numpy.float64)

        val = (rng_key, h, lr_accept_ratio, C, sqrt_C, beta,
               cached_vals, cached_grad,
               running_means, running_squared_means, running_accept_prob, num_iters)

        val = jax.lax.fori_loop(0, num_iters, jax_inner_loop, val)
        return val

    return langevin_step, jax_steps
