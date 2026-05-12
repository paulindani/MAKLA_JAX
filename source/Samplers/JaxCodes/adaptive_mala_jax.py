"""Adaptive MALA inner kernel — Polyak-averaged ensemble cov + cached
lpost + cached grad.

Per-iter cost: 1 (lpost, grad) call per ensemble (1 for 1-sys, 2 for
2-sys), fused via `vectorized_val_and_grad` if provided. Plus 1
covariance + 1 Cholesky factorisation per ensemble.

Maintains a RUNNING covariance estimate via Polyak/Robbins-Monro:

    γ_t       = 1 / (counter + 1)
    C_{t+1}   = (1 - γ_t) * C_t + γ_t * cov(X_t)

The metric used to propagate at iter t is `chol(C_t + e*I)` -- the
PREVIOUS iter's estimate (standard Robbins-Monro ordering).

Two variants in one file (mirrors `adaptive_makla_jax.py`):

* **1-sys**: single ensemble X1, propagated with chol(C1 + e*I) where
  C1 is the Polyak-averaged cov of X1 itself. Self-referential but
  cheap and surprisingly effective.
* **2-sys** (coupled, Polyak): two independent ensembles X1, X2.
  Propagate X1 with chol(C2 + e*I) and X2 with chol(C1 + e*I) -- each
  system uses the OTHER system's running cov, breaking the self-
  reference. Polyak averaging gives a much smoother metric than the
  instantaneous-cov coupling in `coupled_mala_jax.py`.

Both variants support the partial-counter-reset semantics from the
adaptive-MAKLA cleanup (2026-04): a reset multiplies `counter` by
`partial_reset_rate` (0 = full reset, 0.5 = halve, 1 = no-op). The cov
estimate C is left UNCHANGED on reset -- only the Robbins-Monro learning
rate is bumped. This avoids the bias-toward-zero that the previous
"reset C as well" semantics produced on stiff posteriors.

Per-step h jitter is identical to `mala_jax.py::_h_jitter` and matches
`JaxCodes/makla_jax.py::_h_jitter`.
"""

import jax

from source.utils import covariance


# Operator-norm truncation: see adaptive_makla_jax.py for the rationale and
# cost analysis. Same helpers, kept local here to avoid a cross-module
# dependency.
def _lambda_max_power(C, n_iter=20):
    d = C.shape[-1]
    v0 = jax.numpy.ones(d) / jax.numpy.sqrt(d)

    def body(_, v):
        v_new = C @ v
        return v_new / (jax.numpy.linalg.norm(v_new) + 1e-30)

    v_final = jax.lax.fori_loop(0, n_iter, body, v0)
    return jax.numpy.dot(v_final, C @ v_final)


def _truncate_cov_op_norm(C, cov_max_norm):
    lambda_max = _lambda_max_power(C)
    alpha = jax.numpy.minimum(
        1.0, cov_max_norm / jax.numpy.maximum(lambda_max, 1e-30))
    return alpha * C


# Drift truncation D(x) = (delta / max(delta, ||grad||)) * grad, applied per
# chain. When drift_trunc = inf the function is the identity (no truncation).
# Vectorised over the leading chain axis: `grad` has shape (N, d), the L2
# norm is computed along axis=-1.
def _truncate_drift(grad, drift_trunc):
    norm = jax.numpy.linalg.norm(grad, axis=-1, keepdims=True)  # (N, 1)
    alpha = jax.numpy.minimum(
        1.0, drift_trunc / jax.numpy.maximum(norm, 1e-30))
    return alpha * grad


def make_step(vectorized_logdensity_fn, vectorized_d_dx, num_systems=2,
              vectorized_val_and_grad=None,
              vectorized_test_fn=None, test_dim=None):
    """Build (step, jax_steps) for adaptive MALA.

    Parameters
    ----------
    num_systems : {1, 2}
        1 -> single-ensemble adaptive MALA with self-referential cov.
        2 -> coupled (two-ensemble) adaptive MALA using other system's cov.
    vectorized_val_and_grad : callable, optional
        Pre-built `vmap(value_and_grad(lpost))`. When provided, model evals
        per step are fused into a single forward+backward pass per ensemble.
    vectorized_test_fn / test_dim : optional running-stat coord transform
        See mala_jax.py::make_step. Default: identity.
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

    # ---------- Shared MALA proposal + MH (with cached lpost + grad) -----------

    def langevin_step(rng_key, h, C, sqrt_C, drift_trunc, beta, cached_vals, cached_grad):
        """One MALA step using metric C, chol factor sqrt_C, and the truncated
        drift D(x) = (drift_trunc / max(drift_trunc, ||grad||)) * grad of
        Algorithm 3. The truncated drift enters BOTH the proposal mean and
        the proposal-density log-ratio; the log-density delta in the MH
        acceptance still uses the actual log rho. With drift_trunc = inf the
        truncation is the identity and this reduces to the standard MALA
        step (cf. `mala_jax.py::langevin_step` for the un-truncated form)."""
        # Truncate the cached gradient -> use as drift D(beta).
        cached_drift = _truncate_drift(cached_grad, drift_trunc)
        cached_kick = cached_drift @ C

        rng_key, k_n, k_u = jax.random.split(rng_key, num=3)
        normal = jax.random.normal(k_n, shape=beta.shape)

        new_beta = beta + h * cached_kick \
                 + jax.numpy.sqrt(2 * h) * normal @ sqrt_C.T

        new_vals, new_grad = _val_and_grad(new_beta)
        new_drift = _truncate_drift(new_grad, drift_trunc)  # D(new_beta)
        new_kick = new_drift @ C

        d = new_beta - beta
        log_q_new_given_old = 0.5 * jax.numpy.einsum('ni,ni->n', d, cached_drift) \
                            - 0.25 * h * jax.numpy.einsum('ni,ni->n', cached_drift, cached_kick)
        log_q_old_given_new = -0.5 * jax.numpy.einsum('ni,ni->n', d, new_drift) \
                            - 0.25 * h * jax.numpy.einsum('ni,ni->n', new_drift, new_kick)
        delta = (new_vals - cached_vals) + (log_q_old_given_new - log_q_new_given_old)

        alphas = jax.random.uniform(k_u, shape=delta.shape)
        accept = jax.numpy.log(alphas) < delta
        accept = accept & (~jax.numpy.isnan(new_beta).any(axis=-1))

        beta_out = jax.numpy.where(accept[:, None], new_beta, beta)
        cv_out   = jax.numpy.where(accept,         new_vals, cached_vals)
        cg_out   = jax.numpy.where(accept[:, None], new_grad, cached_grad)

        # Per-chain accept (see mala_jax.py for rationale).
        return rng_key, accept.astype(jax.numpy.float64), beta_out, cv_out, cg_out

    def _h_jitter(rng_key, h, lr_accept_ratio):
        """Per-step h jitter -- matches `JaxCodes/makla_jax.py::_h_jitter`."""
        rng_key, k = jax.random.split(rng_key)
        xis = jax.random.uniform(k, [2])
        h_eff = h * jax.numpy.where(
            xis[0] < lr_accept_ratio,
            1.0,
            1.0 - xis[1] ** (1.0 / 3.0))
        return rng_key, h_eff

    # =========================================================================
    # 1-SYSTEM variant
    # =========================================================================

    def one_sys_step(rng_key, h, e, eye, cov_max_norm, drift_trunc,
                      adaptation_counter,
                      C1, beta1, cached_vals1, cached_grad1):
        """One iter: propagate beta1 with chol(C1 + eI), then update C1."""
        C1_temp = C1 + e * eye
        sqrt_C1 = jax.numpy.linalg.cholesky(C1_temp, upper=False)

        rng_key, accept_prob, beta1, cached_vals1, cached_grad1 = langevin_step(
            rng_key, h, C1_temp, sqrt_C1, drift_trunc,
            beta1, cached_vals1, cached_grad1)

        # Truncate-before-Polyak (Algorithm 3): clip the empirical sample
        # cov, not the running estimate.
        gamma = 1.0 / (adaptation_counter + 1)
        emp_C1 = _truncate_cov_op_norm(covariance(beta1), cov_max_norm)
        new_C1 = (1 - gamma) * C1 + gamma * emp_C1

        return rng_key, accept_prob, new_C1, beta1, cached_vals1, cached_grad1

    def jax_one_sys_inner_loop(ii, val):
        (rng_key, h, lr_accept_ratio, e, eye, cov_max_norm, drift_trunc,
         counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
         C1, beta1, cached_vals1, cached_grad1,
         running_means, running_squared_means, running_accept_prob, num_iters) = val

        rng_key, h_eff = _h_jitter(rng_key, h, lr_accept_ratio)

        (rng_key, accept_prob, new_C1, beta1, cached_vals1, cached_grad1) = one_sys_step(
            rng_key, h_eff, e, eye, cov_max_norm, drift_trunc, counter,
            C1, beta1, cached_vals1, cached_grad1)

        track1 = _track_value(beta1)
        running_means = running_means + track1 / num_iters
        running_squared_means = running_squared_means + (track1 ** 2) / num_iters
        running_accept_prob = running_accept_prob + accept_prob / num_iters

        # Partial counter reset semantics (matches adaptive_makla_jax.py).
        # `ii > 0` skips the trivial reset at ii=0. C is NOT touched on reset
        # -- only the Robbins-Monro counter, so future updates can be more
        # aggressive (γ = 1/(counter+1) doubles when counter halves).
        do_reset = is_burnin * (ii > 0) * (ii / num_iters < stop_reset_cache) * (ii % reset_cache == 0)
        counter = (1 - do_reset) * (counter + 1) + do_reset * partial_reset_rate * counter

        return (rng_key, h, lr_accept_ratio, e, eye, cov_max_norm, drift_trunc,
                counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
                new_C1, beta1, cached_vals1, cached_grad1,
                running_means, running_squared_means, running_accept_prob, num_iters)

    def jax_one_sys_steps(rng_key, h, lr_accept_ratio, e, eye,
                           counter, is_burnin, reset_cache, stop_reset_cache,
                           C1, beta1, cached_vals1, cached_grad1,
                           num_iters, partial_reset_rate=0.0,
                           cov_max_norm=jax.numpy.inf,
                           drift_trunc=10000.0):
        # Force float64 accumulators (see mala_jax.py / adaptive_makla_jax.py).
        # `running_accept_prob` is per-chain so `shard_map` with `P('chain')`
        # can gather it.
        n = beta1.shape[0]
        td = test_dim if use_test else beta1.shape[-1]
        running_means = jax.numpy.zeros((n, td), dtype=jax.numpy.float64)
        running_squared_means = jax.numpy.zeros((n, td), dtype=jax.numpy.float64)
        running_accept_prob = jax.numpy.zeros(n, dtype=jax.numpy.float64)

        val = (rng_key, h, lr_accept_ratio, e, eye, cov_max_norm, drift_trunc,
               counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
               C1, beta1, cached_vals1, cached_grad1,
               running_means, running_squared_means, running_accept_prob, num_iters)
        val = jax.lax.fori_loop(0, num_iters, jax_one_sys_inner_loop, val)
        return val

    # =========================================================================
    # 2-SYSTEM (coupled, Polyak-averaged) variant
    # =========================================================================

    def two_sys_step(rng_key, h, e, eye, cov_max_norm, drift_trunc,
                      adaptation_counter,
                      C1, C2,
                      beta1, beta2, cached_vals1, cached_vals2,
                      cached_grad1, cached_grad2):
        """One iter: propagate beta1 with chol(C2 + eI), propagate beta2 with
        chol(C1 + eI), then update both C1, C2 via Polyak on their OWN
        ensembles (cross-coupling is via the chols)."""
        C1_temp = C1 + e * eye
        C2_temp = C2 + e * eye
        sqrt_C2 = jax.numpy.linalg.cholesky(C2_temp, upper=False)
        sqrt_C1 = jax.numpy.linalg.cholesky(C1_temp, upper=False)

        rng_key, acc1, beta1, cached_vals1, cached_grad1 = langevin_step(
            rng_key, h, C2_temp, sqrt_C2, drift_trunc,
            beta1, cached_vals1, cached_grad1)
        rng_key, acc2, beta2, cached_vals2, cached_grad2 = langevin_step(
            rng_key, h, C1_temp, sqrt_C1, drift_trunc,
            beta2, cached_vals2, cached_grad2)

        accept_prob = (acc1 + acc2) / 2

        # Truncate-before-Polyak (Algorithm 3): clip the empirical sample
        # cov, not the running estimate.
        gamma = 1.0 / (adaptation_counter + 1)
        emp_C1 = _truncate_cov_op_norm(covariance(beta1), cov_max_norm)
        emp_C2 = _truncate_cov_op_norm(covariance(beta2), cov_max_norm)
        new_C1 = (1 - gamma) * C1 + gamma * emp_C1
        new_C2 = (1 - gamma) * C2 + gamma * emp_C2

        return (rng_key, accept_prob, new_C1, new_C2,
                beta1, beta2, cached_vals1, cached_vals2,
                cached_grad1, cached_grad2)

    def jax_two_sys_inner_loop(ii, val):
        (rng_key, h, lr_accept_ratio, e, eye, cov_max_norm, drift_trunc,
         counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
         C1, C2, beta1, beta2, cached_vals1, cached_vals2, cached_grad1, cached_grad2,
         running_means, running_squared_means, running_accept_prob, num_iters) = val

        rng_key, h_eff = _h_jitter(rng_key, h, lr_accept_ratio)

        (rng_key, accept_prob, new_C1, new_C2,
         beta1, beta2, cached_vals1, cached_vals2,
         cached_grad1, cached_grad2) = two_sys_step(
            rng_key, h_eff, e, eye, cov_max_norm, drift_trunc, counter,
            C1, C2, beta1, beta2, cached_vals1, cached_vals2,
            cached_grad1, cached_grad2)

        # Pool running stats over BOTH ensembles (2N samples per iter), in
        # (optional) test_fn coords.
        track1 = _track_value(beta1)
        track2 = _track_value(beta2)
        running_means = running_means + (track1 + track2) / (2 * num_iters)
        running_squared_means = running_squared_means + (track1 ** 2 + track2 ** 2) / (2 * num_iters)
        running_accept_prob = running_accept_prob + accept_prob / num_iters

        do_reset = is_burnin * (ii > 0) * (ii / num_iters < stop_reset_cache) * (ii % reset_cache == 0)
        counter = (1 - do_reset) * (counter + 1) + do_reset * partial_reset_rate * counter

        return (rng_key, h, lr_accept_ratio, e, eye, cov_max_norm, drift_trunc,
                counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
                new_C1, new_C2, beta1, beta2,
                cached_vals1, cached_vals2, cached_grad1, cached_grad2,
                running_means, running_squared_means, running_accept_prob, num_iters)

    def jax_two_sys_steps(rng_key, h, lr_accept_ratio, e, eye,
                           counter, is_burnin, reset_cache, stop_reset_cache,
                           C1, C2, beta1, beta2,
                           cached_vals1, cached_vals2, cached_grad1, cached_grad2,
                           num_iters, partial_reset_rate=0.0,
                           cov_max_norm=jax.numpy.inf,
                           drift_trunc=10000.0):
        # Per-chain `running_accept_prob` (see 1-sys variant comment).
        n = beta1.shape[0]
        td = test_dim if use_test else beta1.shape[-1]
        running_means = jax.numpy.zeros((n, td), dtype=jax.numpy.float64)
        running_squared_means = jax.numpy.zeros((n, td), dtype=jax.numpy.float64)
        running_accept_prob = jax.numpy.zeros(n, dtype=jax.numpy.float64)

        val = (rng_key, h, lr_accept_ratio, e, eye, cov_max_norm, drift_trunc,
               counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
               C1, C2, beta1, beta2,
               cached_vals1, cached_vals2, cached_grad1, cached_grad2,
               running_means, running_squared_means, running_accept_prob, num_iters)
        val = jax.lax.fori_loop(0, num_iters, jax_two_sys_inner_loop, val)
        return val

    if num_systems == 1:
        return one_sys_step, jax_one_sys_steps
    elif num_systems == 2:
        return two_sys_step, jax_two_sys_steps
    raise ValueError('num_systems must be 1 or 2')
