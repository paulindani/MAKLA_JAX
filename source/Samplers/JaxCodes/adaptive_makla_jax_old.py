"""Adaptive MAKLA inner kernel — OBABO splitting + grad cache + lpost cache,
with a parameterised inner Hamiltonian core.

The integrator is selected ONCE via the `integrator` argument to
`make_step` (default `'bcss2'`); the per-step cost (grads/step) and stage
coefficients are baked into the JIT graph at trace time. No per-step
branching.

Maintains a RUNNING covariance estimate updated every iter via
Polyak/Robbins-Monro averaging. Both 1-system and 2-system variants
provided. Reset / restart semantics unchanged from the previous Verlet-
core version.
"""

import jax
import jax.numpy as jnp

from source.utils import covariance
from ._bab_core import get_coefs, INTEGRATORS, DEFAULT_INTEGRATOR


# ---------------------------------------------------------------------------
# Operator-norm truncation of the running covariance
# ---------------------------------------------------------------------------
# Algorithms 3 and 4 of the paper specify a covariance-truncation step
#     C ← (K / max(K, ‖C‖_op)) · C,
# where ‖C‖_op = λ_max(C) (operator / spectral norm of the symmetric PSD C).
# The scaling shrinks every eigenvalue by the same factor when λ_max > K and
# is the identity otherwise; eigenvectors and eigenvalue ratios are preserved.
#
# We compute λ_max via a fixed-iteration power method on a deterministic
# init vector. Each iteration is a single matrix-vector product (O(d²)). With
# n_power_iter=20 the cost is 20·d² floating-point operations -- about 10×
# cheaper than `eigvalsh` (which is O(d³) at LAPACK constant) and
# JIT-friendly via `lax.fori_loop`. The Rayleigh quotient v^T C v on the
# converged top eigenvector recovers λ_max to ~(λ_2/λ_1)^n_iter relative
# error, which is below 1e-10 for typical sample covariances of well-
# conditioned posteriors. If the top eigenvalue is degenerate the bound
# is overestimated by at most a constant factor, which only triggers
# spurious truncation safely (it never under-truncates).
def _lambda_max_power(C, n_iter=20):
    """Estimate λ_max(C) for symmetric PSD C via power iteration."""
    d = C.shape[-1]
    v0 = jnp.ones(d) / jnp.sqrt(d)

    def body(_, v):
        v_new = C @ v
        return v_new / (jnp.linalg.norm(v_new) + 1e-30)

    v_final = jax.lax.fori_loop(0, n_iter, body, v0)
    return jnp.dot(v_final, C @ v_final)  # Rayleigh quotient


def _truncate_cov_op_norm(C, cov_max_norm):
    """C ← (K / max(K, λ_max(C))) · C with K = cov_max_norm.

    No new Cholesky is computed: this happens before the per-step Cholesky
    in `*_sys_step`, so the existing Cholesky simply operates on the
    (possibly scaled) cov.
    """
    lambda_max = _lambda_max_power(C)
    alpha = jnp.minimum(1.0, cov_max_norm / jnp.maximum(lambda_max, 1e-30))
    return alpha * C


def make_step(vectorized_logdensity_fn, vectorized_d_dx, num_systems=2,
              vectorized_val_and_grad=None,
              integrator=DEFAULT_INTEGRATOR):
    """Build (step, jax_steps) for adaptive MAKLA.

    Parameters
    ----------
    num_systems : {1, 2}
        1 -> single-ensemble adaptive MAKLA with self-referential cov.
        2 -> coupled (two-ensemble) adaptive MAKLA using other system's cov.
    vectorized_val_and_grad : callable, optional
        Fused `vmap(value_and_grad(lpost))` for the single-forward-pass path.
    integrator : str, default `'bcss2'`
        Inner Hamiltonian-core integrator. One of `'verlet'`, `'bcss2'`,
        `'bcss3'`. Selected once at construction time so the JIT graph
        contains no per-step branching.
    """
    if integrator not in INTEGRATORS:
        raise ValueError(
            f"Unknown integrator {integrator!r}. Choices: {list(INTEGRATORS)}")
    b_coeffs, a_coeffs, _ = get_coefs(integrator)
    n_internal_grads = len(a_coeffs) - 1

    use_fused = vectorized_val_and_grad is not None

    def _val_and_grad(X):
        if use_fused:
            return vectorized_val_and_grad(X)
        return vectorized_logdensity_fn(X), vectorized_d_dx(X)

    # ---------- OBABO inner step (shared between 1-sys and 2-sys) ---------
    # The Python `for` loop over internal stages unrolls at trace time, so
    # the JIT graph for a Verlet-core run differs from a BCSS-2-core run
    # only in unrolled body length — no per-step conditional cost.

    def OBABO_step(ii, val):
        rng_key, h, alpha, new_X, new_m, C, cached_vals, cached_grad, delta = val

        rng_key, k_n = jax.random.split(rng_key)
        normals = jax.random.normal(k_n, shape=(2,) + new_m.shape)

        # OU coefficients (γh-coupled)
        eta12 = jnp.exp(-0.5 * alpha * h)
        etam1 = jnp.sqrt(-jnp.expm1(-alpha * h))

        # --- O (first half OU) ---
        new_m = eta12 * new_m + etam1 * normals[0]
        norm_m0 = (new_m ** 2).sum(axis=-1)

        # --- BAB(...AB) inner core, unrolled at trace time ---
        # First B uses cached grad at the chain's CURRENT position.
        # Sign convention: the adaptive kernel uses `cached_grad = +grad_logp`
        # (NOT the lpost-form), so kicks are `m += step * grad @ C` (additive).
        new_m = new_m + b_coeffs[0] * h * cached_grad @ C

        for i in range(n_internal_grads):
            new_X = new_X + a_coeffs[i] * h * new_m @ C.T
            grad_i = vectorized_d_dx(new_X)
            new_m = new_m + b_coeffs[i + 1] * h * grad_i @ C

        new_X = new_X + a_coeffs[-1] * h * new_m @ C.T
        final_vals, grad_new = _val_and_grad(new_X)
        new_m = new_m + b_coeffs[-1] * h * grad_new @ C

        norm_m1 = (new_m ** 2).sum(axis=-1)

        # --- O (second half OU) ---
        new_m = eta12 * new_m + etam1 * normals[1]

        delta = delta - (final_vals - cached_vals) + 0.5 * (norm_m1 - norm_m0)
        return rng_key, h, alpha, new_X, new_m, C, final_vals, grad_new, delta

    def propose(rng_key, h, alpha, leapfrog_steps, C, X, m, cached_vals, cached_grad):
        new_X = X.copy()
        new_m = m.copy()
        delta = jnp.zeros(cached_vals.shape)
        init_val = (rng_key, h, alpha, new_X, new_m, C, cached_vals, cached_grad, delta)
        val = jax.lax.fori_loop(0, leapfrog_steps, OBABO_step, init_val)
        rng_key, h, alpha, new_X, new_m, C, end_vals, end_grad, delta = val
        return rng_key, delta, new_X, new_m, end_vals, end_grad

    def single_system_step(rng_key, h, alpha, leapfrog_steps, sqrt_C,
                            X, m, cached_vals, cached_grad):
        """Propose + Metropolis for ONE ensemble given its chol-preconditioner."""
        rng_key, delta, new_X, new_m, end_vals, end_grad = propose(
            rng_key, h, alpha, leapfrog_steps, sqrt_C, X, m, cached_vals, cached_grad)
        rng_key, subkey = jax.random.split(rng_key)
        alphas = jax.random.uniform(subkey, shape=delta.shape)

        accept_mask = jnp.log(alphas) < -delta
        accept_mask = accept_mask & (~jnp.isnan(new_X).any(axis=-1))

        m_out  = jnp.where(accept_mask[:, None], new_m,  -m)
        X_out  = jnp.where(accept_mask[:, None], new_X,   X)
        cv_out = jnp.where(accept_mask,          end_vals, cached_vals)
        cg_out = jnp.where(accept_mask[:, None], end_grad, cached_grad)
        return rng_key, accept_mask.mean(), X_out, m_out, cv_out, cg_out

    # ---------- h jitter (UNIFIED with JaxCodes/makla_jax.py) -------------------
    def _h_jitter(rng_key, h):
        rng_key, k = jax.random.split(rng_key)
        xis = jax.random.uniform(k, [2])
        h_temp = h * jnp.where(xis[0] < 0.75, 1.0, 1.0 - xis[1] ** (1.0 / 3.0))
        return rng_key, h_temp

    # =========================================================================
    # 1-SYSTEM variant
    # =========================================================================

    def one_sys_step(rng_key, h, alpha, leapfrog_steps, adaptation_counter,
                      e, eye, cov_max_norm, C, X1, m1, cv1, cg1):
        sqrt_C = jnp.linalg.cholesky(C + e * eye, upper=False)
        rng_key, accept_prob, X1, m1, cv1, cg1 = single_system_step(
            rng_key, h, alpha, leapfrog_steps, sqrt_C, X1, m1, cv1, cg1)
        # Truncate the EMPIRICAL sample cov BEFORE the Polyak update (matches
        # the truncate-before form of Algorithms 3-4 in the paper). This
        # leaves the running C unchanged when the new sample is too large,
        # rather than shrinking the well-behaved history along with it.
        gamma = 1.0 / (adaptation_counter + 1)
        emp_C = _truncate_cov_op_norm(covariance(X1), cov_max_norm)
        new_C = (1 - gamma) * C + gamma * emp_C
        return rng_key, accept_prob, new_C, X1, m1, cv1, cg1

    def jax_one_sys_inner_loop(ii, val):
        (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
         counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
         cov_max_norm,
         C, X1, m1, cv1, cg1,
         running_means, running_squared_means, running_accept_prob) = val

        rng_key, h_eff = _h_jitter(rng_key, h)
        (rng_key, accept_prob, new_C, X1, m1, cv1, cg1) = one_sys_step(
            rng_key, h_eff, alpha, leapfrog_steps, counter, e, eye,
            cov_max_norm, C, X1, m1, cv1, cg1)

        running_means = running_means + X1 / num_iters
        running_squared_means = running_squared_means + (X1 ** 2) / num_iters
        running_accept_prob = running_accept_prob + accept_prob / num_iters

        do_reset = is_burnin * (ii > 0) * (ii / num_iters < stop_reset_cache) * (ii % reset_cache == 0)
        counter = (1 - do_reset) * (counter + 1) + do_reset * partial_reset_rate * counter

        return (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
                cov_max_norm,
                new_C, X1, m1, cv1, cg1,
                running_means, running_squared_means, running_accept_prob)

    def jax_one_sys_steps(rng_key, h, alpha, leapfrog_steps, lr_accept_ratio,
                           num_iters, e, eye,
                           counter, is_burnin, reset_cache, stop_reset_cache,
                           C, X1, m1, cv1=None, cg1=None, partial_reset_rate=0.0,
                           cov_max_norm=jnp.inf):
        if cv1 is None or cg1 is None:
            cv0, cg0 = _val_and_grad(X1)
            cv1 = cv0 if cv1 is None else cv1
            cg1 = cg0 if cg1 is None else cg1
        running_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_squared_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_accept_prob = jnp.float64(0.0)
        val = (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
               counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
               cov_max_norm,
               C, X1, m1, cv1, cg1,
               running_means, running_squared_means, running_accept_prob)
        val = jax.lax.fori_loop(0, num_iters, jax_one_sys_inner_loop, val)
        return val

    # ---- 1-sys with sample saving ----
    # Mirrors `jax_one_sys_steps` exactly, but additionally writes the
    # post-step chain positions X1 into `samples_buf` of shape
    # `(n_thin, N, d)` whenever `(ii+1) % thin == 0`. Indexing convention:
    # the k-th saved sample (0-indexed) is X1 after iteration k*thin
    # (1-indexed: iter k*thin = thin, 2*thin, ..., n_thin*thin).
    def jax_one_sys_steps_with_samples(
            rng_key, h, alpha, leapfrog_steps, lr_accept_ratio,
            num_iters, thin, samples_buf, e, eye,
            counter, is_burnin, reset_cache, stop_reset_cache,
            C, X1, m1, cv1=None, cg1=None, partial_reset_rate=0.0,
            cov_max_norm=jnp.inf):
        if cv1 is None or cg1 is None:
            cv0, cg0 = _val_and_grad(X1)
            cv1 = cv0 if cv1 is None else cv1
            cg1 = cg0 if cg1 is None else cg1
        n_thin = samples_buf.shape[0]   # static at trace time
        running_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_squared_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_accept_prob = jnp.float64(0.0)

        def body_with_samples(ii, val):
            carry, samples = val
            new_carry = jax_one_sys_inner_loop(ii, carry)
            X1_now = new_carry[15]   # X1 at position 15 (cov_max_norm was inserted at 13)
            do_save = ((ii + 1) % thin) == 0
            # save_idx is clamped into [0, n_thin-1]; out-of-range writes
            # are masked out by the jnp.where below.
            save_idx = jnp.minimum(jnp.maximum((ii + 1) // thin - 1, 0),
                                   n_thin - 1)
            new_row = jnp.where(do_save, X1_now, samples[save_idx])
            new_samples = samples.at[save_idx].set(new_row)
            return (new_carry, new_samples)

        init_val = (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio,
                    num_iters, e, eye,
                    counter, is_burnin, reset_cache, stop_reset_cache,
                    partial_reset_rate,
                    cov_max_norm,
                    C, X1, m1, cv1, cg1,
                    running_means, running_squared_means, running_accept_prob)
        final = jax.lax.fori_loop(
            0, num_iters, body_with_samples, (init_val, samples_buf))
        final_carry, final_samples = final
        return final_carry + (final_samples,)

    # =========================================================================
    # 2-SYSTEM (coupled) variant
    # =========================================================================

    def two_sys_step(rng_key, h, alpha, leapfrog_steps, adaptation_counter,
                      e, eye, cov_max_norm, C1, C2,
                      X1, X2, m1, m2, cv1, cv2, cg1, cg2):
        sqrt_C2 = jnp.linalg.cholesky(C2 + e * eye, upper=False)
        rng_key, acc1, X1, m1, cv1, cg1 = single_system_step(
            rng_key, h, alpha, leapfrog_steps, sqrt_C2, X1, m1, cv1, cg1)

        sqrt_C1 = jnp.linalg.cholesky(C1 + e * eye, upper=False)
        rng_key, acc2, X2, m2, cv2, cg2 = single_system_step(
            rng_key, h, alpha, leapfrog_steps, sqrt_C1, X2, m2, cv2, cg2)

        accept_prob = (acc1 + acc2) / 2

        # Truncate-before-Polyak (Algorithms 3-4): clip the empirical sample
        # cov, not the running estimate.
        gamma = 1.0 / (adaptation_counter + 1)
        emp_C1 = _truncate_cov_op_norm(covariance(X1), cov_max_norm)
        emp_C2 = _truncate_cov_op_norm(covariance(X2), cov_max_norm)
        new_C1 = (1 - gamma) * C1 + gamma * emp_C1
        new_C2 = (1 - gamma) * C2 + gamma * emp_C2

        return (rng_key, accept_prob, new_C1, new_C2,
                X1, X2, m1, m2, cv1, cv2, cg1, cg2)

    def jax_two_sys_inner_loop(ii, val):
        (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
         counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
         cov_max_norm,
         C1, C2, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
         running_means, running_squared_means, running_accept_prob) = val

        rng_key, h_eff = _h_jitter(rng_key, h)
        (rng_key, accept_prob, new_C1, new_C2,
         X1, X2, m1, m2, cv1, cv2, cg1, cg2) = two_sys_step(
            rng_key, h_eff, alpha, leapfrog_steps, counter, e, eye,
            cov_max_norm, C1, C2, X1, X2, m1, m2, cv1, cv2, cg1, cg2)

        running_means = running_means + (X1 + X2) / (2 * num_iters)
        running_squared_means = running_squared_means + (X1 ** 2 + X2 ** 2) / (2 * num_iters)
        running_accept_prob = running_accept_prob + accept_prob / num_iters

        do_reset = is_burnin * (ii > 0) * (ii / num_iters < stop_reset_cache) * (ii % reset_cache == 0)
        counter = (1 - do_reset) * (counter + 1) + do_reset * partial_reset_rate * counter

        return (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
                cov_max_norm,
                new_C1, new_C2, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                running_means, running_squared_means, running_accept_prob)

    def jax_two_sys_steps(rng_key, h, alpha, leapfrog_steps, lr_accept_ratio,
                           num_iters, e, eye,
                           counter, is_burnin, reset_cache, stop_reset_cache,
                           C1, C2, X1, X2, m1, m2,
                           cv1=None, cv2=None, cg1=None, cg2=None,
                           partial_reset_rate=0.0,
                           cov_max_norm=jnp.inf):
        if cv1 is None or cg1 is None:
            cv0, cg0 = _val_and_grad(X1)
            cv1 = cv0 if cv1 is None else cv1
            cg1 = cg0 if cg1 is None else cg1
        if cv2 is None or cg2 is None:
            cv0, cg0 = _val_and_grad(X2)
            cv2 = cv0 if cv2 is None else cv2
            cg2 = cg0 if cg2 is None else cg2
        running_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_squared_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_accept_prob = jnp.float64(0.0)
        val = (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
               counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
               cov_max_norm,
               C1, C2, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
               running_means, running_squared_means, running_accept_prob)
        val = jax.lax.fori_loop(0, num_iters, jax_two_sys_inner_loop, val)
        return val

    # ---- 2-sys with sample saving ----
    # Mirrors `jax_two_sys_steps` exactly, but additionally writes
    # `concat(X1, X2)` (along chain axis) into `samples_buf` of shape
    # `(n_thin, N1+N2, d)` whenever `(ii+1) % thin == 0`.
    def jax_two_sys_steps_with_samples(
            rng_key, h, alpha, leapfrog_steps, lr_accept_ratio,
            num_iters, thin, samples_buf, e, eye,
            counter, is_burnin, reset_cache, stop_reset_cache,
            C1, C2, X1, X2, m1, m2,
            cv1=None, cv2=None, cg1=None, cg2=None,
            partial_reset_rate=0.0,
            cov_max_norm=jnp.inf):
        if cv1 is None or cg1 is None:
            cv0, cg0 = _val_and_grad(X1)
            cv1 = cv0 if cv1 is None else cv1
            cg1 = cg0 if cg1 is None else cg1
        if cv2 is None or cg2 is None:
            cv0, cg0 = _val_and_grad(X2)
            cv2 = cv0 if cv2 is None else cv2
            cg2 = cg0 if cg2 is None else cg2
        n_thin = samples_buf.shape[0]   # static at trace time
        running_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_squared_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_accept_prob = jnp.float64(0.0)

        def body_with_samples(ii, val):
            carry, samples = val
            new_carry = jax_two_sys_inner_loop(ii, carry)
            X1_now = new_carry[16]   # X1 at position 16 (cov_max_norm shifted everything)
            X2_now = new_carry[17]   # X2 at position 17
            X_concat = jnp.concatenate([X1_now, X2_now], axis=0)   # (N1+N2, d)
            do_save = ((ii + 1) % thin) == 0
            save_idx = jnp.minimum(jnp.maximum((ii + 1) // thin - 1, 0),
                                   n_thin - 1)
            new_row = jnp.where(do_save, X_concat, samples[save_idx])
            new_samples = samples.at[save_idx].set(new_row)
            return (new_carry, new_samples)

        init_val = (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio,
                    num_iters, e, eye,
                    counter, is_burnin, reset_cache, stop_reset_cache,
                    partial_reset_rate,
                    cov_max_norm,
                    C1, C2, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                    running_means, running_squared_means, running_accept_prob)
        final = jax.lax.fori_loop(
            0, num_iters, body_with_samples, (init_val, samples_buf))
        final_carry, final_samples = final
        return final_carry + (final_samples,)


    if num_systems == 1:
        return one_sys_step, jax_one_sys_steps, jax_one_sys_steps_with_samples
    elif num_systems == 2:
        return two_sys_step, jax_two_sys_steps, jax_two_sys_steps_with_samples
    raise ValueError('num_systems must be 1 or 2')
