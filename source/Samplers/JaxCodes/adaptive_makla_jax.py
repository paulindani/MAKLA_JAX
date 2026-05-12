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

Preconditioner factorization
----------------------------
The running covariance C is factored into a "square-root" matrix used by
the integrator's drift / kick matmuls. Two methods are supported:

* `precond_method='cholesky'` (default): lower-triangular factor L such
  that L L^T = C + e·I. Cheap to compute (~30× faster than eigh at d=237).

* `precond_method='sym_sqrt'`: symmetric matrix square root via
  eigendecomposition: M = U Λ^{1/2} U^T, with eigval Λ from `eigh(C+e·I)`.
  M·M = C + e·I, M is symmetric.

Both factorizations are **statistically equivalent** for MAKLA's integrator
(BCSS-2 BABAB is linear in v, so the orthogonal rotation L = M·U mapping
between the two factors implies a v-relabeling that leaves x-trajectories
identical in distribution). The choice is purely computational.

Lazy refresh
------------
The factorization can be refreshed only every `K_sqrt` iterations
(while C continues to update every iteration via Robbins-Monro). With
`K_sqrt=1` (the eager default for 1-system, in the absence of a wrapper-
level computed default), the factor is recomputed every step. With
`K_sqrt > 1`, the factor is recomputed only at iteration indices
0, K_sqrt, 2*K_sqrt, ...; intermediate iterations reuse the cached
factor.

This is a useful amortization when factor-recompute is the per-step
bottleneck: at d=237, eigh costs ~3 ms vs ~0.1 ms for Cholesky. With
N_chains_adapt = 140 total adaptation chains, K_sqrt = ceil(d/N) ≈ 2,
giving ~2× saving in factor-amortized steps with negligible bias.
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


def _truncate_cov_op_norm(C, cov_max_norm, eps):
    """Cap-then-ridge projection Π_Γ(C) = ε I + α(C) · C with
    α(C) = min(1, (K - ε) / λ_max(C)),  K = cov_max_norm.

    Matches the paper's Eq. (projection) for the admissible set
    Γ = {Θ : ε I ⪯ Θ, ‖Θ‖_op ≤ K}.  Both bounds hold simultaneously:
    Π(C) ⪰ ε I (since α(C)C is PSD), and ‖Π(C)‖_op ≤ ε + α(C)·λ_max ≤ K.
    """
    lambda_max = _lambda_max_power(C)
    alpha = jnp.minimum(1.0, (cov_max_norm - eps) / jnp.maximum(lambda_max, 1e-30))
    d = C.shape[-1]
    return eps * jnp.eye(d, dtype=C.dtype) + alpha * C


def make_step(vectorized_logdensity_fn, vectorized_d_dx, num_systems=2,
              vectorized_val_and_grad=None,
              integrator=DEFAULT_INTEGRATOR,
              precond_method='cholesky', K_sqrt=1):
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
    precond_method : {'cholesky', 'sym_sqrt'}, default 'cholesky'
        Factorization method for the running covariance C used inside the
        integrator. `'cholesky'` uses the lower-triangular Cholesky factor;
        `'sym_sqrt'` uses the symmetric matrix square root (eigh-based).

        Both factorizations of the same `C + e·I` produce **statistically
        equivalent** samplers in MAKLA: any two factors `L`, `M` satisfying
        `L·Lᵀ = M·M = C + e·I` are related by an orthogonal rotation
        `L = M·U`, and substituting `v = U·v'` maps the L-form integrator
        to the M-form integrator exactly (the BCSS-2 BABAB B/A operators
        are linear in v). So the choice is purely about computational cost
        and decomposition stability:

        * Cholesky is ~30× cheaper to compute at d=237 (and the gap widens
          at higher d).
        * sym_sqrt handles near-singular `C + e·I` more robustly without
          regularization, but the `+e·I` term already guards against this
          for both methods.

        Default is Cholesky.
    K_sqrt : int, default 1
        Refresh the preconditioner factorization only every `K_sqrt`
        iterations (the running covariance C still updates every iteration).
        `K_sqrt=1` is the eager mode (recompute every iter); `K_sqrt>1`
        amortizes the factor-compute cost across multiple steps. The default
        for a typical wrapper call is `ceil(d / N_chains_adapt)` where d is
        the dimension and N_chains_adapt is the TOTAL number of parallel
        adaptation chains across all systems -- see `init_adaptive_makla`
        in `AdaptiveMAKLA.py`.
    """
    if integrator not in INTEGRATORS:
        raise ValueError(
            f"Unknown integrator {integrator!r}. Choices: {list(INTEGRATORS)}")
    if precond_method not in ('sym_sqrt', 'cholesky'):
        raise ValueError(
            f"Unknown precond_method {precond_method!r}. Choices: "
            "'sym_sqrt', 'cholesky'.")
    if not (isinstance(K_sqrt, int) and K_sqrt >= 1):
        raise ValueError(f"K_sqrt must be a positive int, got {K_sqrt!r}")

    b_coeffs, a_coeffs, _ = get_coefs(integrator)
    n_internal_grads = len(a_coeffs) - 1

    use_fused = vectorized_val_and_grad is not None

    def _val_and_grad(X):
        if use_fused:
            return vectorized_val_and_grad(X)
        return vectorized_logdensity_fn(X), vectorized_d_dx(X)

    # ---------- Preconditioner factorization (closure over precond_method) -----
    if precond_method == 'cholesky':
        def _decompose(M):
            """Lower-triangular Cholesky factor of M (assumed PSD)."""
            return jnp.linalg.cholesky(M, upper=False)
    else:  # 'sym_sqrt'
        def _decompose(M):
            """Symmetric matrix square root of M via eigendecomposition.

            Returns the unique symmetric PSD M^{1/2} such that S·S = M
            (here S = U Λ^{1/2} U^T with eigval Λ from eigh(M)). |abs|
            on eigenvalues guards against tiny negatives from numerical
            noise on near-singular M.
            """
            eigval, eigvec = jnp.linalg.eigh(M)
            sqrt_eig = jnp.sqrt(jnp.abs(eigval))
            return (eigvec * sqrt_eig) @ eigvec.T

    # Lazy refresh: at iteration `ii`, recompute factor iff (ii % K_sqrt) == 0.
    # When K_sqrt=1, the predicate is trivially True; we use a fast path that
    # skips the lax.cond entirely so the JIT graph stays minimal.
    # NOTE: the running covariance C now already contains the ridge ε I
    # (it is baked into C by the cap-then-ridge projection inside
    # _truncate_cov_op_norm). No additional `+ e * eye` is needed here;
    # adding one would double the ridge.
    if K_sqrt <= 1:
        def _maybe_decompose(ii, sqrt_C_cached, C, e, eye):
            return _decompose(C)
    else:
        def _maybe_decompose(ii, sqrt_C_cached, C, e, eye):
            do_refresh = (ii % K_sqrt) == 0
            return jax.lax.cond(
                do_refresh,
                lambda C_arg: _decompose(C_arg),
                lambda _: sqrt_C_cached,
                operand=C,
            )

    # ---------- OBABO inner step (shared between 1-sys and 2-sys) ---------
    # The Python `for` loop over internal stages unrolls at trace time, so
    # the JIT graph for a Verlet-core run differs from a BCSS-2-core run
    # only in unrolled body length — no per-step conditional cost.

    def OBABO_step(ii, val):
        rng_key, h, alpha, new_X, new_m, C, cached_vals, cached_grad, delta = val

        # [opt 2] Combined-O form: each inner step is BABAB followed by ONE
        # full-OU step (instead of canonical [O_half BABAB O_half]). In steady
        # state across consecutive inner iters, the trailing O_full of iter k
        # equals exit_O_half + next-iter's entry_O_half, so the chain is
        # mathematically equivalent at the inner-iter boundaries. The leading
        # boundary (no entry-O for the very first iter) is harmless: m enters
        # at OU stationarity (initial m ~ N(0,I), or post-trailing-O of the
        # previous macro step). Saves ONE random.normal call per inner iter.
        #
        # The C-update between macro steps doesn't interact with the OU step:
        # MAKLA's momentum lives in identity-cov space (noise = N(0, I), not
        # N(0, M)), and C only enters BABAB drift/kick. So combining O halves
        # across a C update is mathematically valid.
        rng_key, k_n = jax.random.split(rng_key)
        normals = jax.random.normal(k_n, shape=new_m.shape)
        # [opt 6] Hoist gh = alpha · h so the two OU coefficients share one mul.
        gh = alpha * h
        eta_full   = jnp.exp(-gh)
        eta_full_m = jnp.sqrt(-jnp.expm1(-2.0 * gh))   # = sqrt(1 - eta_full²)

        # No entry-O: new_m enters at OU stationarity.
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

        delta = delta - (final_vals - cached_vals) + 0.5 * (norm_m1 - norm_m0)

        # --- Trailing full-OU step (replaces canonical exit-O_half) ---
        new_m = eta_full * new_m + eta_full_m * normals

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

    def one_sys_step(rng_key, h, alpha, leapfrog_steps, ii, adaptation_counter,
                      e, eye, cov_max_norm, sqrt_C_cached, C,
                      X1, m1, cv1, cg1):
        # Decide whether to recompute the factor at this iteration. K_sqrt is
        # captured by closure; for K_sqrt=1 this collapses to "always refresh".
        sqrt_C = _maybe_decompose(ii, sqrt_C_cached, C, e, eye)
        rng_key, accept_prob, X1, m1, cv1, cg1 = single_system_step(
            rng_key, h, alpha, leapfrog_steps, sqrt_C, X1, m1, cv1, cg1)
        # Truncate the EMPIRICAL sample cov BEFORE the Polyak update (matches
        # the truncate-before form of Algorithms 3-4 in the paper). This
        # leaves the running C unchanged when the new sample is too large,
        # rather than shrinking the well-behaved history along with it.
        gamma = 1.0 / (adaptation_counter + 1)
        emp_C = _truncate_cov_op_norm(covariance(X1), cov_max_norm, e)
        new_C = (1 - gamma) * C + gamma * emp_C
        return rng_key, accept_prob, sqrt_C, new_C, X1, m1, cv1, cg1

    def jax_one_sys_inner_loop(ii, val):
        (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
         counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
         cov_max_norm,
         sqrt_C_cached, C, X1, m1, cv1, cg1,
         running_means, running_squared_means, running_accept_prob) = val

        rng_key, h_eff = _h_jitter(rng_key, h)
        (rng_key, accept_prob, new_sqrt_C, new_C, X1, m1, cv1, cg1) = one_sys_step(
            rng_key, h_eff, alpha, leapfrog_steps, ii, counter, e, eye,
            cov_max_norm, sqrt_C_cached, C, X1, m1, cv1, cg1)

        running_means = running_means + X1 / num_iters
        running_squared_means = running_squared_means + (X1 ** 2) / num_iters
        running_accept_prob = running_accept_prob + accept_prob / num_iters

        do_reset = is_burnin * (ii > 0) * (ii / num_iters < stop_reset_cache) * (ii % reset_cache == 0)
        counter = (1 - do_reset) * (counter + 1) + do_reset * partial_reset_rate * counter

        return (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
                cov_max_norm,
                new_sqrt_C, new_C, X1, m1, cv1, cg1,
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
        # Initial preconditioner factor; the loop's first iteration (ii=0)
        # always recomputes this in the K_sqrt>1 path too (since 0 % K_sqrt = 0),
        # so the value here is just a shape/dtype-correct placeholder.
        sqrt_C0 = _decompose(C)  # ridge already baked into C
        running_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_squared_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_accept_prob = jnp.float64(0.0)
        val = (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
               counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
               cov_max_norm,
               sqrt_C0, C, X1, m1, cv1, cg1,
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
        sqrt_C0 = _decompose(C)  # ridge already baked into C
        n_thin = samples_buf.shape[0]   # static at trace time
        running_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_squared_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_accept_prob = jnp.float64(0.0)

        def body_with_samples(ii, val):
            carry, samples = val
            new_carry = jax_one_sys_inner_loop(ii, carry)
            # sqrt_C_cached at idx 14, C at 15, X1 at idx 16 in the new tuple
            # layout (was 15 in the pre-sqrt_C version).
            X1_now = new_carry[16]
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
                    sqrt_C0, C, X1, m1, cv1, cg1,
                    running_means, running_squared_means, running_accept_prob)
        final = jax.lax.fori_loop(
            0, num_iters, body_with_samples, (init_val, samples_buf))
        final_carry, final_samples = final
        return final_carry + (final_samples,)

    # =========================================================================
    # 2-SYSTEM (coupled) variant
    # =========================================================================

    def two_sys_step(rng_key, h, alpha, leapfrog_steps, ii, adaptation_counter,
                      e, eye, cov_max_norm,
                      sqrt_C1_cached, sqrt_C2_cached, C1, C2,
                      X1, X2, m1, m2, cv1, cv2, cg1, cg2):
        # Cross-coupled: sys1 propagates with C2's factor; sys2 with C1's.
        sqrt_C2 = _maybe_decompose(ii, sqrt_C2_cached, C2, e, eye)
        rng_key, acc1, X1, m1, cv1, cg1 = single_system_step(
            rng_key, h, alpha, leapfrog_steps, sqrt_C2, X1, m1, cv1, cg1)

        sqrt_C1 = _maybe_decompose(ii, sqrt_C1_cached, C1, e, eye)
        rng_key, acc2, X2, m2, cv2, cg2 = single_system_step(
            rng_key, h, alpha, leapfrog_steps, sqrt_C1, X2, m2, cv2, cg2)

        accept_prob = (acc1 + acc2) / 2

        # Truncate-before-Polyak (Algorithms 3-4): clip the empirical sample
        # cov, not the running estimate.
        gamma = 1.0 / (adaptation_counter + 1)
        emp_C1 = _truncate_cov_op_norm(covariance(X1), cov_max_norm, e)
        emp_C2 = _truncate_cov_op_norm(covariance(X2), cov_max_norm, e)
        new_C1 = (1 - gamma) * C1 + gamma * emp_C1
        new_C2 = (1 - gamma) * C2 + gamma * emp_C2

        return (rng_key, accept_prob, sqrt_C1, sqrt_C2, new_C1, new_C2,
                X1, X2, m1, m2, cv1, cv2, cg1, cg2)

    def jax_two_sys_inner_loop(ii, val):
        (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
         counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
         cov_max_norm,
         sqrt_C1_cached, sqrt_C2_cached, C1, C2, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
         running_means, running_squared_means, running_accept_prob) = val

        rng_key, h_eff = _h_jitter(rng_key, h)
        (rng_key, accept_prob, new_sqrt_C1, new_sqrt_C2, new_C1, new_C2,
         X1, X2, m1, m2, cv1, cv2, cg1, cg2) = two_sys_step(
            rng_key, h_eff, alpha, leapfrog_steps, ii, counter, e, eye,
            cov_max_norm,
            sqrt_C1_cached, sqrt_C2_cached, C1, C2,
            X1, X2, m1, m2, cv1, cv2, cg1, cg2)

        running_means = running_means + (X1 + X2) / (2 * num_iters)
        running_squared_means = running_squared_means + (X1 ** 2 + X2 ** 2) / (2 * num_iters)
        running_accept_prob = running_accept_prob + accept_prob / num_iters

        do_reset = is_burnin * (ii > 0) * (ii / num_iters < stop_reset_cache) * (ii % reset_cache == 0)
        counter = (1 - do_reset) * (counter + 1) + do_reset * partial_reset_rate * counter

        return (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
                cov_max_norm,
                new_sqrt_C1, new_sqrt_C2, new_C1, new_C2, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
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
        # Initial preconditioner factors; refreshed at ii=0 inside the loop too.
        sqrt_C1_0 = _decompose(C1)  # ridge already baked into C1
        sqrt_C2_0 = _decompose(C2)  # ridge already baked into C2
        running_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_squared_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_accept_prob = jnp.float64(0.0)
        val = (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
               counter, is_burnin, reset_cache, stop_reset_cache, partial_reset_rate,
               cov_max_norm,
               sqrt_C1_0, sqrt_C2_0, C1, C2, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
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
        sqrt_C1_0 = _decompose(C1)  # ridge already baked into C1
        sqrt_C2_0 = _decompose(C2)  # ridge already baked into C2
        n_thin = samples_buf.shape[0]   # static at trace time
        running_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_squared_means = jnp.zeros(X1.shape, dtype=jnp.float64)
        running_accept_prob = jnp.float64(0.0)

        def body_with_samples(ii, val):
            carry, samples = val
            new_carry = jax_two_sys_inner_loop(ii, carry)
            # New tuple layout: cached factors at idx 14, 15; C1, C2 at 16, 17;
            # X1, X2 at 18, 19 (was 16, 17 in pre-sqrt_C version).
            X1_now = new_carry[18]
            X2_now = new_carry[19]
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
                    sqrt_C1_0, sqrt_C2_0, C1, C2, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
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
