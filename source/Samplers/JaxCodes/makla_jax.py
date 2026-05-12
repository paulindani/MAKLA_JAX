"""Base MAKLA sampler — OBABO splitting + (lpost, kick) cache.

The inner Hamiltonian core (between the two O half-steps) is a palindromic
multi-stage symplectic integrator. The integrator is selected ONCE at init
via the `integrator` parameter (default `'bcss2'`); all loop bodies are
built as closures with the stage coefficients hard-coded, so the JIT graph
contains NO per-step branching:

  * `'verlet'`  — 1 grad/step in steady state (B-A-B with kick caching)
  * `'bcss2'`   — 2 grads/step (B-A-B-A-B, McLachlan/BCSS HMC ME)
  * `'bcss3'`   — 3 grads/step (B-A-B-A-B-A-B, BCSS HMC ME)

Caching: `cached_kick` holds the C-preconditioned kick at the chain's
CURRENT position (kick = grad(lpost)(x) @ C, with lpost = -log p). After
each accepted step the cache is rolled to the new position; on reject the
old cache is preserved. The leading B of step n+1 always reuses the
trailing B's gradient from step n via this cache.

Sign convention: `lpost = -log p` (energy / "negative log posterior"),
`grad_lpost = -grad_logp`. The Metropolis test uses
    ΔH = (lpost_new - lpost_old) + 0.5*(||v_new||² - ||v_old||²)
evaluated at the boundaries of the BAB-segment.
"""

import jax
import jax.numpy as jnp
from jax import random

from ._bab_core import get_coefs, INTEGRATORS, DEFAULT_INTEGRATOR


# --- Per-step closure factory (one per integrator) -------------------------

def _make_step(integrator, lpost, grad_lpost, val_and_grad, C_is_None):
    """Build the per-step kernel for the requested integrator.

    Returns `step(x, v, gam, h, cached_vals, cached_kick, key_it)` —
    one Metropolis-adjusted OBABO step. `lpost`, `grad_lpost`,
    `val_and_grad` are scalar / per-chain functions captured by closure
    (so JAX traces them inline). `C_is_None` selects the no-precondition
    path (skips `vn @ C.T` and `grad @ C` matmuls).

    The Python `for` loops over the integrator's internal A-grad-B triples
    are unrolled at trace time, so the resulting JIT graph has the loop
    fully expanded with no runtime conditionals.
    """
    b_coeffs, a_coeffs, _ = get_coefs(integrator)
    n_internal_grads = len(a_coeffs) - 1

    use_fused = val_and_grad is not None

    def _val_and_grad(x):
        if use_fused:
            return val_and_grad(x)
        return lpost(x), grad_lpost(x)

    def step(x, v, gam, h, cached_vals, cached_kick, key_it):
        key_it, k_u, k_n, k_jit = random.split(key_it, 4)
        log_u = jnp.log(random.uniform(k_u, [1]))
        normals = random.normal(k_n, shape=(2,) + v.shape)

        # Per-step h jitter: with prob 0.75 use h, with prob 0.25 downscale
        # by factor (1 - z^(1/3)) ∈ [0, 1]. E[hn] = 0.8125·h. Same formula
        # is used in adaptive_makla_jax.py and coupled_makla_jax.py so the
        # adapt-phase covariance estimator and the sample kernel see matched
        # h distributions.
        xis = random.uniform(k_jit, [2])
        hn = h * jnp.where(xis[0] < 0.75, 1.0, 1.0 - xis[1] ** (1.0 / 3.0))
        hn = jnp.asarray(hn).reshape([1])
        etam1 = jnp.sqrt(-jnp.expm1(-gam * hn))
        eta12 = jnp.exp(-gam * hn / 2)

        xo, vo = x, v

        # --- O (first half OU) ---
        vn = eta12 * vo + etam1 * normals[0]
        norm_v0 = (vn ** 2).sum()

        # --- BAB(...AB) inner core, unrolled at trace time ---
        # First B uses the cached kick at the current position.
        vn = vn - b_coeffs[0] * hn * cached_kick

        xn = xo
        for i in range(n_internal_grads):
            drift = vn if C_is_None else vn @ _C.T  # noqa: F821
            xn = xn + a_coeffs[i] * hn * drift
            gr_i = grad_lpost(xn)
            kick_i = gr_i if C_is_None else gr_i @ _C  # noqa: F821
            vn = vn - b_coeffs[i + 1] * hn * kick_i

        drift = vn if C_is_None else vn @ _C.T  # noqa: F821
        xn = xn + a_coeffs[-1] * hn * drift
        final_vals, gr_new = _val_and_grad(xn)
        new_kick = gr_new if C_is_None else gr_new @ _C  # noqa: F821
        vn = vn - b_coeffs[-1] * hn * new_kick

        norm_v1 = (vn ** 2).sum()

        # --- O (second half OU) ---
        vn = eta12 * vn + etam1 * normals[1]

        # --- Metropolis on the deterministic BAB segment ---
        delta = (final_vals - cached_vals) + 0.5 * (norm_v1 - norm_v0)
        acc = log_u < (-delta)
        x_out  = jnp.where(acc, xn, xo)
        v_out  = jnp.where(acc, vn, -vo)
        cv_out = jnp.where(acc, final_vals, cached_vals)
        ck_out = jnp.where(acc, new_kick, cached_kick)
        return x_out, v_out, acc, cv_out, ck_out, key_it

    return step


def _make_step_bound(integrator, lpost, grad_lpost, val_and_grad, C):
    """Build the step closure, baking C into the body to remove the runtime
    `if C is None` branch entirely. Returns a callable equivalent to
    `step(x, v, gam, h, cv, ck, key_it)`.

    Three compiled variants per integrator (selected by C's shape at build
    time):
      * `C is None`       : no preconditioner; matmul-free identity-cov path.
      * `C.ndim == 1`     : DIAGONAL preconditioner (1-D vector of length d).
                              Drift/kick use elementwise multiplication, so
                              per-step cost is O(d) per stage instead of
                              O(d²). Suitable when the posterior is well-
                              approximated by an axis-aligned Gaussian (e.g.
                              diag(H^{-1}) at MAP).
      * `C.ndim == 2`     : DENSE matrix preconditioner. Drift/kick do full
                              matmul `vn @ C.T` and `g @ C`. Standard
                              Hessian-rescaled / Cholesky-of-cov form.
    JIT inlines the fast path on each call.

    OBABO splitting: combined-O form
    --------------------------------
    Each step does one BABAB inner core + one FULL OU step at the end (not
    two half-OU steps around BABAB). In steady state this is identical to
    the canonical [O(γh/2) BABAB O(γh/2)] splitting (consecutive halves
    combine into one full O between adjacent macro steps), but it saves
    ONE Gaussian-noise generation and one OU vector update per step. The
    burnin's initial v ~ N(0, I) is already at OU stationarity, so no extra
    initial O is needed. MH validity is preserved: the BABAB segment is
    energy-conserving and palindromic, the trailing O preserves the
    Boltzmann distribution exactly, and v-negation on rejection makes the
    chain reversible.

    Other micro-optimizations applied:
      * Both per-step uniforms (MH log-u + h-jitter draws) come from a
        single `random.uniform([3])` call instead of two separate calls.
      * `hn` stays scalar throughout (no `reshape([1])` cast); broadcasts
        naturally in subsequent ops.
      * `gh = γ·hn` is computed once and reused for the OU coefficients.
    """
    b_coeffs, a_coeffs, _ = get_coefs(integrator)
    n_internal_grads = len(a_coeffs) - 1
    use_fused = val_and_grad is not None
    C_is_None = C is None
    C_is_diag = (not C_is_None) and (jnp.ndim(C) == 1)

    def _val_and_grad(x):
        if use_fused:
            return val_and_grad(x)
        return lpost(x), grad_lpost(x)

    if C_is_None:
        def step(x, v, gam, h, cached_vals, cached_kick, key_it):
            # [opt 4] Combined uniform draw (MH log-u + 2 h-jitter draws).
            key_it, k_u, k_n = random.split(key_it, 3)
            us = random.uniform(k_u, [3])
            log_u = jnp.log(us[0])
            xis = us[1:3]
            # [opt 2] Single set of normals for the trailing full-OU step
            # (combined from both half-OU steps of canonical OBABO).
            normals = random.normal(k_n, shape=v.shape)
            # [opt 5] Scalar hn — no `reshape([1])`.
            hn = h * jnp.where(xis[0] < 0.75, 1.0, 1.0 - xis[1] ** (1.0 / 3.0))
            # [opt 6] Hoist gh = γ·hn so the OU coefficients reuse one mul.
            gh = gam * hn
            eta_full   = jnp.exp(-gh)
            eta_full_m = jnp.sqrt(-jnp.expm1(-2.0 * gh))   # = sqrt(1 - eta_full²)
            xo, vo = x, v
            # No entry-O: vo is already at OU stationarity (N(0,I) at start,
            # post-O-step from previous iter thereafter).
            norm_v0 = (vo ** 2).sum()
            vn = vo - b_coeffs[0] * hn * cached_kick
            xn = xo
            for i in range(n_internal_grads):
                xn = xn + a_coeffs[i] * hn * vn
                gr_i = grad_lpost(xn)
                vn = vn - b_coeffs[i + 1] * hn * gr_i
            xn = xn + a_coeffs[-1] * hn * vn
            final_vals, gr_new = _val_and_grad(xn)
            new_kick = gr_new
            vn = vn - b_coeffs[-1] * hn * new_kick
            norm_v1 = (vn ** 2).sum()
            # MH on BABAB segment.
            delta = (final_vals - cached_vals) + 0.5 * (norm_v1 - norm_v0)
            acc = log_u < (-delta)
            x_out  = jnp.where(acc, xn, xo)
            v_post = jnp.where(acc, vn, -vo)
            cv_out = jnp.where(acc, final_vals, cached_vals)
            ck_out = jnp.where(acc, new_kick, cached_kick)
            # Trailing full-OU step (the only O step per iter).
            v_out = eta_full * v_post + eta_full_m * normals
            return x_out, v_out, acc, cv_out, ck_out, key_it
    elif C_is_diag:
        # Diagonal preconditioner: C is a 1-D vector of length d.
        # Drift `vn @ C.T = vn * C` (elementwise broadcast) and kick
        # `g @ C = g * C`. O(d) per stage instead of O(d²).
        def step(x, v, gam, h, cached_vals, cached_kick, key_it):
            key_it, k_u, k_n = random.split(key_it, 3)
            us = random.uniform(k_u, [3])
            log_u = jnp.log(us[0])
            xis = us[1:3]
            normals = random.normal(k_n, shape=v.shape)
            hn = h * jnp.where(xis[0] < 0.75, 1.0, 1.0 - xis[1] ** (1.0 / 3.0))
            gh = gam * hn
            eta_full   = jnp.exp(-gh)
            eta_full_m = jnp.sqrt(-jnp.expm1(-2.0 * gh))
            xo, vo = x, v
            norm_v0 = (vo ** 2).sum()
            vn = vo - b_coeffs[0] * hn * cached_kick
            xn = xo
            for i in range(n_internal_grads):
                xn = xn + a_coeffs[i] * hn * (vn * C)
                gr_i = grad_lpost(xn)
                kick_i = gr_i * C
                vn = vn - b_coeffs[i + 1] * hn * kick_i
            xn = xn + a_coeffs[-1] * hn * (vn * C)
            final_vals, gr_new = _val_and_grad(xn)
            new_kick = gr_new * C
            vn = vn - b_coeffs[-1] * hn * new_kick
            norm_v1 = (vn ** 2).sum()
            delta = (final_vals - cached_vals) + 0.5 * (norm_v1 - norm_v0)
            acc = log_u < (-delta)
            x_out  = jnp.where(acc, xn, xo)
            v_post = jnp.where(acc, vn, -vo)
            cv_out = jnp.where(acc, final_vals, cached_vals)
            ck_out = jnp.where(acc, new_kick, cached_kick)
            v_out = eta_full * v_post + eta_full_m * normals
            return x_out, v_out, acc, cv_out, ck_out, key_it
    else:
        # Dense matrix preconditioner: C is shape (d, d). Drift `vn @ C.T`
        # and kick `g @ C` are full O(d²) matmuls.
        def step(x, v, gam, h, cached_vals, cached_kick, key_it):
            key_it, k_u, k_n = random.split(key_it, 3)
            us = random.uniform(k_u, [3])
            log_u = jnp.log(us[0])
            xis = us[1:3]
            normals = random.normal(k_n, shape=v.shape)
            hn = h * jnp.where(xis[0] < 0.75, 1.0, 1.0 - xis[1] ** (1.0 / 3.0))
            gh = gam * hn
            eta_full   = jnp.exp(-gh)
            eta_full_m = jnp.sqrt(-jnp.expm1(-2.0 * gh))
            xo, vo = x, v
            norm_v0 = (vo ** 2).sum()
            vn = vo - b_coeffs[0] * hn * cached_kick
            xn = xo
            for i in range(n_internal_grads):
                xn = xn + a_coeffs[i] * hn * (vn @ C.T)
                gr_i = grad_lpost(xn)
                kick_i = gr_i @ C
                vn = vn - b_coeffs[i + 1] * hn * kick_i
            xn = xn + a_coeffs[-1] * hn * (vn @ C.T)
            final_vals, gr_new = _val_and_grad(xn)
            new_kick = gr_new @ C
            vn = vn - b_coeffs[-1] * hn * new_kick
            norm_v1 = (vn ** 2).sum()
            delta = (final_vals - cached_vals) + 0.5 * (norm_v1 - norm_v0)
            acc = log_u < (-delta)
            x_out  = jnp.where(acc, xn, xo)
            v_post = jnp.where(acc, vn, -vo)
            cv_out = jnp.where(acc, final_vals, cached_vals)
            ck_out = jnp.where(acc, new_kick, cached_kick)
            v_out = eta_full * v_post + eta_full_m * normals
            return x_out, v_out, acc, cv_out, ck_out, key_it

    return step


# --- Burnin / sample / sample-with-thinning runners -----------------------

def makla_burnin(burnin, gam, h, lpost, grad_lpost, x0, key,
                 val_and_grad=None, C=None,
                 integrator=DEFAULT_INTEGRATOR):
    """Run `burnin` MAKLA steps and return the final chain state.

    Returns a 5-tuple `(x, v, cached_vals, cached_kick, key_hmc)`.
    `cached_kick = grad(lpost)(x) @ C` (kick form, or just `grad(lpost)(x)`
    when C is None).
    """
    nbeta = x0.shape[0]
    key_hmc, split_key = random.split(key)
    v0 = random.normal(split_key, [nbeta,])

    if val_and_grad is not None:
        cv0, cg0 = val_and_grad(x0)
        cached_vals = cv0.reshape([1,])
    else:
        cached_vals = lpost(x0).reshape([1,])
        cg0 = grad_lpost(x0)
    # Build the cached kick: `grad @ C` in the dense case, `grad * C`
    # (elementwise) in the diagonal case (1-D C), or just `grad` when C is None.
    if C is None:
        cached_kick = cg0
    elif jnp.ndim(C) == 1:
        cached_kick = cg0 * C
    else:
        cached_kick = cg0 @ C

    step = _make_step_bound(integrator, lpost, grad_lpost, val_and_grad, C)

    def body(it, inp):
        xx, vv, cv, ck, key_hmc = inp
        xn, vn, _, cv_new, ck_new, key_hmc = step(
            xx, vv, gam, h, cv, ck, key_hmc)
        return (xn, vn, cv_new, ck_new, key_hmc)

    return jax.lax.fori_loop(0, burnin, body,
                             (x0, v0, cached_vals, cached_kick, key_hmc))


def makla_sample(niter, gam, h, lpost, grad_lpost, test_function, test_dim, state,
                 val_and_grad=None, C=None, track_cov=False,
                 integrator=DEFAULT_INTEGRATOR):
    """Sample `niter` MAKLA steps starting from a burnin state.

    Returns (means, sqmeans, mean_acc, niter, sum_outer, final_state).
    """
    xx, vv, cached_vals, cached_kick, key_hmc = state
    tot_acc = jnp.asarray([0])
    means = jnp.zeros(test_dim)
    sqmeans = jnp.zeros(test_dim)
    sum_outer = jnp.zeros((test_dim, test_dim))

    step = _make_step_bound(integrator, lpost, grad_lpost, val_and_grad, C)

    if track_cov:
        def body(it, inp):
            xx, vv, tot_acc, cv, ck, key_hmc, means, sqmeans, sum_outer = inp
            xn, vn, acc, cv_new, ck_new, key_hmc = step(
                xx, vv, gam, h, cv, ck, key_hmc)
            txx = test_function(xn)
            return (xn, vn, tot_acc + acc, cv_new, ck_new, key_hmc,
                    means + txx, sqmeans + (txx ** 2),
                    sum_outer + jnp.outer(txx, txx))
    else:
        def body(it, inp):
            xx, vv, tot_acc, cv, ck, key_hmc, means, sqmeans, sum_outer = inp
            xn, vn, acc, cv_new, ck_new, key_hmc = step(
                xx, vv, gam, h, cv, ck, key_hmc)
            txx = test_function(xn)
            return (xn, vn, tot_acc + acc, cv_new, ck_new, key_hmc,
                    means + txx, sqmeans + (txx ** 2), sum_outer)

    (xx, vv, tot_acc, cv, ck, key_hmc,
     means, sqmeans, sum_outer) = jax.lax.fori_loop(
        0, niter, body,
        (xx, vv, tot_acc, cached_vals, cached_kick, key_hmc, means, sqmeans, sum_outer))

    final_state = (xx, vv, cv, ck, key_hmc)
    return means / niter, sqmeans / niter, tot_acc / niter, niter, sum_outer, final_state


def makla_sample_with_samples(niter, thin, samples_buf, gam, h, lpost, grad_lpost,
                               test_function, test_dim, state,
                               val_and_grad=None, C=None,
                               integrator=DEFAULT_INTEGRATOR):
    """Same as `makla_sample` but additionally writes *raw* per-chain
    positions (NOT `test_function`-applied) into `samples_buf` of shape
    `(n_thin, d)` at every `thin`-th iteration.

    Concretely, sample `k` (0-indexed) is the chain state immediately after
    iteration `(k+1) * thin`, for `k = 0, 1, ..., n_thin - 1`, where
    `n_thin = samples_buf.shape[0]` (static at trace time). Iterations
    past `n_thin*thin` (if `niter % thin != 0`) are still executed but
    are not saved.

    Returns `(means, sqmeans, mean_acc, niter, samples, final_state)`,
    matching `makla_sample` plus the filled `samples` buffer.
    """
    xx, vv, cached_vals, cached_kick, key_hmc = state
    tot_acc = jnp.asarray([0])
    means = jnp.zeros(test_dim)
    sqmeans = jnp.zeros(test_dim)

    n_thin = samples_buf.shape[0]   # static at trace time

    step = _make_step_bound(integrator, lpost, grad_lpost, val_and_grad, C)

    def body(it, inp):
        xx, vv, tot_acc, cv, ck, key_hmc, means, sqmeans, samples = inp
        xn, vn, acc, cv_new, ck_new, key_hmc = step(
            xx, vv, gam, h, cv, ck, key_hmc)
        txx = test_function(xn)
        # Save the raw post-step position xn at every thin-th iter.
        do_save = ((it + 1) % thin) == 0
        save_idx = jnp.minimum(jnp.maximum((it + 1) // thin - 1, 0),
                               n_thin - 1)
        new_row = jnp.where(do_save, xn, samples[save_idx])
        new_samples = samples.at[save_idx].set(new_row)
        return (xn, vn, tot_acc + acc, cv_new, ck_new, key_hmc,
                means + txx, sqmeans + (txx ** 2), new_samples)

    (xx, vv, tot_acc, cv, ck, key_hmc, means, sqmeans, samples) = jax.lax.fori_loop(
        0, niter, body,
        (xx, vv, tot_acc, cached_vals, cached_kick, key_hmc, means, sqmeans, samples_buf))

    final_state = (xx, vv, cv, ck, key_hmc)
    return means / niter, sqmeans / niter, tot_acc / niter, niter, samples, final_state


def makla_sample_save(niter, n_save, gam, h, lpost, grad_lpost,
                      test_function, test_dim, state,
                      val_and_grad=None, C=None,
                      integrator=DEFAULT_INTEGRATOR):
    """Same as `makla_sample` but ALSO returns `n_save` thinned per-iter samples."""
    xx, vv, cached_vals, cached_kick, key_hmc = state
    tot_acc = jnp.asarray([0])
    means = jnp.zeros(test_dim)
    sqmeans = jnp.zeros(test_dim)
    samples = jnp.zeros((n_save, test_dim))
    thin = jnp.maximum(1, niter // n_save)

    step = _make_step_bound(integrator, lpost, grad_lpost, val_and_grad, C)

    def body(it, inp):
        xx, vv, tot_acc, cv, ck, key_hmc, means, sqmeans, samples = inp
        xn, vn, acc, cv_new, ck_new, key_hmc = step(
            xx, vv, gam, h, cv, ck, key_hmc)
        txx = test_function(xn)
        slot = jnp.minimum(it // thin, n_save - 1)
        do_save = (it % thin) == 0
        new_row = jnp.where(do_save, txx, samples[slot])
        samples = samples.at[slot].set(new_row)
        return (xn, vn, tot_acc + acc, cv_new, ck_new, key_hmc,
                means + txx, sqmeans + (txx ** 2), samples)

    (xx, vv, tot_acc, cv, ck, key_hmc, means, sqmeans, samples) = jax.lax.fori_loop(
        0, niter, body,
        (xx, vv, tot_acc, cached_vals, cached_kick, key_hmc, means, sqmeans, samples))

    final_state = (xx, vv, cv, ck, key_hmc)
    return means / niter, sqmeans / niter, tot_acc / niter, niter, samples, final_state


# --- jit'd / vmapped variants --------------------------------------------

makla_burnin_jit = jax.jit(
    makla_burnin,
    static_argnames=["lpost", "grad_lpost", "val_and_grad", "integrator"])
makla_sample_jit = jax.jit(
    makla_sample,
    static_argnames=["lpost", "grad_lpost", "test_function", "test_dim",
                     "val_and_grad", "track_cov", "integrator"])
makla_sample_save_jit = jax.jit(
    makla_sample_save,
    static_argnames=["lpost", "grad_lpost", "test_function", "test_dim",
                     "n_save", "val_and_grad", "integrator"])
makla_sample_with_samples_jit = jax.jit(
    makla_sample_with_samples,
    static_argnames=["lpost", "grad_lpost", "test_function", "test_dim",
                     "val_and_grad", "integrator"])

vmap_makla_burnin = jax.vmap(
    makla_burnin_jit,
    in_axes=(None, None, None, None, None, 0, 0),
)
vmap_makla_sample = jax.vmap(
    makla_sample_jit,
    in_axes=(None, None, None, None, None, None, None, (0, 0, 0, 0, 0)),
)
vmap_makla_sample_save = jax.vmap(
    makla_sample_save_jit,
    in_axes=(None, None, None, None, None, None, None, None, (0, 0, 0, 0, 0)),
)
# vmap_makla_sample_with_samples: vmaps over the chain axis. samples_buf is
# per-chain (axis 0 = chain), so in_axes for it is 0. niter / thin / gam /
# h / C are scalars (None). state_tuple is per-chain (axis 0 in each leaf).
vmap_makla_sample_with_samples = jax.vmap(
    makla_sample_with_samples_jit,
    in_axes=(None, None, 0, None, None, None, None, None, None,
             (0, 0, 0, 0, 0)),
)
