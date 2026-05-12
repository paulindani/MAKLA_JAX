"""Coupled MAKLA inner kernel — OBABO splitting + grad cache + lpost cache.

Three parallel parametrisations:

* `make_step(vlogd, vd_dx)` — single-device implementation.
* `make_step(vlogd, vd_dx, mesh=mesh)` — sharded implementation, GLOBAL cov.
  The ENTIRE fori_loop body lives inside a single `shard_map` call. Per-system
  cov+chol is computed via explicit `psum` collectives so that all chains
  across all shards contribute to a single global cov estimate. cov+chol
  refreshed every step so the invariant distribution is preserved.
* `make_step(vlogd, vd_dx, mesh=mesh, independent_shards=True)` — INDEPENDENT
  sharded implementation. No collectives. Each shard runs its own complete
  CoupledMAKLA (own pair of ensembles, own LOCAL cov estimate) in parallel
  via shard_map. The `mesh` is used purely for device parallelism. This is
  the right choice on CPU where psum thread-barriers dominate (~50-80us each)
  for small models, and lets you run e.g. 14 fully-independent coupled chains
  in parallel on 14 CPU devices.

Algorithm: O-B-A-B-O splitting per inner step (instead of the older O-A-B-A-O).
With caching, OBABO costs the same per step as OABAO -- 1 grad + 1 lpost --
but uses gradients at BOTH endpoints of the drift, giving better position-
evolution accuracy.

Caches:
  * `cached_vals` = lpost at the chain's current position
  * `cached_grad` = ∇log p at the chain's current position
After accept/reject:
  * accept -> caches updated to (lpost, grad) at the new position
  * reject -> caches unchanged (still valid at the unchanged position)

Random-key minimisation (matches the optimised static MAKLA):
  * 1 `random.split` into 2 sub-keys per OBABO_step.
  * 1 `random.normal(shape=m.shape)` per OBABO_step (combined-O form: only
    ONE OU step per inner iter, so half the noise of canonical OBABO).

Caller responsibilities for the sharded path:
  * Place X1, X2, m1, m2, cached_vals1, cached_vals2, cached_grad1,
    cached_grad2 on the mesh.
  * Pass a single PRNG key; per-shard sub-keys are derived inside.
"""

from functools import partial

import jax
from jax.experimental.shard_map import shard_map
from jax.sharding import PartitionSpec as P

from source.utils import covariance
from ._bab_core import get_coefs, INTEGRATORS, DEFAULT_INTEGRATOR
from .adaptive_makla_jax import _truncate_cov_op_norm


def make_step(vectorized_logdensity_fn, vectorized_d_dx, mesh=None,
              vectorized_val_and_grad=None, independent_shards=False,
              vectorized_test_fn=None, test_dim=None,
              integrator=DEFAULT_INTEGRATOR,
              cov_max_norm=1e4):
    """Build (step, jax_steps) for coupled MAKLA.

    Parameters
    ----------
    vectorized_logdensity_fn, vectorized_d_dx
        vmap'd log-density and its gradient.
    mesh : jax.sharding.Mesh, optional
        If provided, the kernel runs under shard_map across the mesh's
        'chain' axis. By default uses psum-based per-system covariance for
        a single global cov estimate across all shards.
    vectorized_val_and_grad : callable, optional
        Pre-built `vmap(value_and_grad(lpost))` -- when provided, OBABO_step
        and the cache initialiser fuse the lpost and grad calls at the same
        position into one model evaluation, saving ~20 % of the per-iter
        model-eval cost. If None we call vectorized_logdensity_fn and
        vectorized_d_dx separately.
    independent_shards : bool, default False
        Only meaningful when `mesh` is provided. If True, each shard runs an
        INDEPENDENT CoupledMAKLA (own pair of ensembles, own local cov, own
        PRNG sub-key) with no cross-shard collectives. shard_map is used
        purely for parallelism. On CPU with small models this is much faster
        than the global-cov path (no psum thread-barrier contention).
    vectorized_test_fn : callable, optional
        Pre-vmap'd test function. If provided, running_means /
        running_squared_means accumulate `test_fn(X)` instead of `X`. Used
        to track stats in a transformed coord system (e.g. flattened
        constrained X for benchmarking ESS on the original parameter
        space). Requires `test_dim` to match its output shape per chain.
    test_dim : int, optional
        Output dim per chain of `vectorized_test_fn`. Required if
        `vectorized_test_fn` is given.
    integrator : str, default `'bcss2'`
        Inner Hamiltonian-core integrator. One of `'verlet'`, `'bcss2'`,
        `'bcss3'`. Selected once at construction time so the JIT graph
        contains no per-step branching. Per-step gradient cost: 1, 2, 3.
    cov_max_norm : float, default 1e4
        Operator-norm cap K for the cap-then-ridge projection
        Π_Γ(C) = ε I + α(C) C with α(C) = min(1, (K - ε) / ‖C‖_op).
        Matches the paper's Algorithm 2 (Coupled MAKLA-BCSS-2) spec. The
        empirical covariance from the opposite subsystem is mapped into
        Γ = {Θ : ε I ⪯ Θ, ‖Θ‖_op ≤ K} before the Cholesky factorisation.
    """
    if integrator not in INTEGRATORS:
        raise ValueError(
            f"Unknown integrator {integrator!r}. Choices: {list(INTEGRATORS)}")
    b_coeffs, a_coeffs, _ = get_coefs(integrator)
    n_internal_grads = len(a_coeffs) - 1
    use_shard = mesh is not None
    use_independent = use_shard and independent_shards
    n_shards = mesh.devices.size if use_shard else 1
    use_fused = vectorized_val_and_grad is not None
    use_test  = vectorized_test_fn is not None
    if use_test and test_dim is None:
        raise ValueError("`test_dim` must be supplied when `vectorized_test_fn` is given.")

    def _val_and_grad(X):
        if use_fused:
            return vectorized_val_and_grad(X)
        # fall back: 2 separate calls
        return vectorized_logdensity_fn(X), vectorized_d_dx(X)

    # ---------- shared building blocks -----------------------------------------

    def OBABO_step(ii, val):
        """One OBABO inner step (combined-O form: BABAB + trailing full-OU).

        Inputs (carried through fori_loop):
          rng_key, h, alpha, new_X, new_m, C, cached_vals, cached_grad, delta
        cached_grad / cached_vals = ∇log p / log p at `new_X` going in.
        Returns same tuple with `new_X`, `new_m` advanced, `cached_vals`
        replaced by `final_vals` (lpost at advanced X), `cached_grad` replaced
        by `grad_new` (grad at advanced X), and `delta` accumulated.

        `alpha` is interpreted as γ (OU friction). Combined-O uses one full
        step at end of each inner iter:
          eta_full   = exp(-γh)
          eta_full_m = sqrt(1 - exp(-2γh))
        Saves one random.normal call per inner iter vs canonical [O_half BABAB
        O_half]. m enters BABAB at OU stationarity (from initial N(0, I) or
        post-trailing-O of previous inner iter).
        """
        rng_key, h, alpha, new_X, new_m, C, cached_vals, cached_grad, delta = val

        rng_key, k_n = jax.random.split(rng_key)
        normals = jax.random.normal(k_n, shape=new_m.shape)

        # OU coefficients (full step)
        gh = alpha * h
        eta_full   = jax.numpy.exp(-gh)
        eta_full_m = jax.numpy.sqrt(-jax.numpy.expm1(-2.0 * gh))

        # No entry-O: new_m is already at OU stationarity.
        norm_m0 = (new_m ** 2).sum(axis=-1)

        # --- BAB(...AB) inner core, unrolled at trace time ---
        # First B uses cached grad at the chain's CURRENT position.
        new_m = new_m + b_coeffs[0] * h * cached_grad @ C

        # Internal A-grad-B triples (none for Verlet, 1 for BCSS-2, 2 for BCSS-3).
        for i in range(n_internal_grads):
            new_X = new_X + a_coeffs[i] * h * new_m @ C.T
            grad_i = vectorized_d_dx(new_X)
            new_m = new_m + b_coeffs[i + 1] * h * grad_i @ C

        # Final A then fused (value, grad) at proposed X then final B.
        new_X = new_X + a_coeffs[-1] * h * new_m @ C.T
        final_vals, grad_new = _val_and_grad(new_X)
        new_m = new_m + b_coeffs[-1] * h * grad_new @ C

        norm_m1 = (new_m ** 2).sum(axis=-1)

        delta = delta - (final_vals - cached_vals) + 0.5 * (norm_m1 - norm_m0)

        # --- Trailing full-OU step (replaces canonical exit-O_half) ---
        new_m = eta_full * new_m + eta_full_m * normals

        return rng_key, h, alpha, new_X, new_m, C, final_vals, grad_new, delta

    def propose(rng_key, h, alpha, leapfrog_steps, C, X, m, cached_vals, cached_grad):
        """Run `leapfrog_steps` OBABO inner steps. Returns end-of-trajectory
        position, momentum, lpost, and grad."""
        new_X = X.copy()
        new_m = m.copy()
        delta = jax.numpy.zeros(cached_vals.shape)
        init_val = (rng_key, h, alpha, new_X, new_m, C, cached_vals, cached_grad, delta)
        val = jax.lax.fori_loop(0, leapfrog_steps, OBABO_step, init_val)
        rng_key, h, alpha, new_X, new_m, C, end_vals, end_grad, delta = val
        return rng_key, delta, new_X, new_m, end_vals, end_grad

    def _local_single_system(rng_key, h, alpha, leapfrog_steps, C, X, m,
                              cached_vals, cached_grad, chain_axis_name=None,
                              return_accept_local_sum=False):
        """Per-shard leapfrog + MH on local data with cached lpost + grad.

        If `return_accept_local_sum=True`, returns the LOCAL accept count
        (sum, not mean) cast to X's dtype. The caller is responsible for the
        cross-shard reduction. This is used to fuse the accept psum with the
        next system's cov+outer psums into a single packed collective per
        system per iter (Option A: 6 collectives/iter -> 2 collectives/iter).
        In this mode `chain_axis_name` is ignored.
        """
        rng_key, delta, new_X, new_m, end_vals, end_grad = propose(
            rng_key, h, alpha, leapfrog_steps, C, X, m, cached_vals, cached_grad)
        rng_key, subkey = jax.random.split(rng_key)
        alphas = jax.random.uniform(subkey, shape=delta.shape)

        accept_mask = jax.numpy.log(alphas) < -delta
        accept_mask = accept_mask & (~jax.numpy.isnan(new_X).any(axis=-1))

        # Use jnp.where instead of arithmetic mixing: it correctly drops NaN
        # in the rejected branch without needing nan_to_num. Faster and lets
        # XLA fuse better than 4 nan_to_num calls.
        m_out = jax.numpy.where(accept_mask[:, None], new_m, -m)
        X_out = jax.numpy.where(accept_mask[:, None], new_X, X)
        new_cached_vals = jax.numpy.where(accept_mask, end_vals, cached_vals)
        new_cached_grad = jax.numpy.where(accept_mask[:, None], end_grad, cached_grad)

        if return_accept_local_sum:
            accept = accept_mask.sum().astype(X.dtype)
        else:
            accept = accept_mask.mean()
            if chain_axis_name is not None:
                accept = jax.lax.pmean(accept, axis_name=chain_axis_name)
        return (rng_key, accept, X_out, m_out, new_cached_vals, new_cached_grad)

    def _cov_chol_psum(X_local, e, eye, n_global, chain_axis_name='chain'):
        """Cholesky of Π_Γ(cov(X_full)) using psum collectives.

        Π_Γ is the cap-then-ridge projection Π_Γ(C) = ε I + α(C) C with
        α(C) = min(1, (K - ε) / ‖C‖_op), K = cov_max_norm (from the
        enclosing make_step closure). Matches Algorithm 2 of the paper.
        """
        local_sum   = X_local.sum(axis=0)
        local_outer = X_local.T @ X_local
        global_sum   = jax.lax.psum(local_sum, axis_name=chain_axis_name)
        global_outer = jax.lax.psum(local_outer, axis_name=chain_axis_name)
        mean = global_sum / n_global
        cov  = global_outer / n_global - jax.numpy.outer(mean, mean)
        cov  = _truncate_cov_op_norm(cov, cov_max_norm, e)
        return jax.numpy.linalg.cholesky(cov, upper=False)

    def _packed_psum_for_system(X_local, accept_local_sum, n_global, e, eye,
                                  chain_axis_name='chain'):
        """ONE packed psum that fuses accept count + cov sum + cov outer.

        Packs `[accept_local_sum, X_local.sum(axis=0), (X_local.T @ X_local).flatten()]`
        into a flat 1-D buffer, performs ONE psum, then unpacks. On hardware
        where collectives are bandwidth-bound this is a wash vs 3 separate
        psums; on hardware where collectives are latency-bound (CPU
        thread-barriers) this saves ~2x-3x vs 3 collectives. Combined with
        carrying chol_C2 across the fori_loop, this drops the per-iter
        collective count from 6 to 2.

        Returns (accept_global_mean, chol_C).
        """
        d = X_local.shape[-1]
        local_sum   = X_local.sum(axis=0)              # (d,)
        local_outer = X_local.T @ X_local              # (d, d)
        packed = jax.numpy.concatenate([
            accept_local_sum[None],                    # (1,)
            local_sum,                                 # (d,)
            local_outer.reshape(-1),                   # (d*d,)
        ])
        packed_global = jax.lax.psum(packed, axis_name=chain_axis_name)
        accept_global_sum = packed_global[0]
        global_sum   = packed_global[1:1 + d]
        global_outer = packed_global[1 + d:].reshape(d, d)
        accept_global_mean = accept_global_sum / n_global
        mean = global_sum / n_global
        cov  = global_outer / n_global - jax.numpy.outer(mean, mean)
        cov  = _truncate_cov_op_norm(cov, cov_max_norm, e)
        chol_C = jax.numpy.linalg.cholesky(cov, upper=False)
        return accept_global_mean, chol_C

    # ---------- single-iteration `step` (exposed for API parity) --------------

    def step_single_device(rng_key, h, alpha, leapfrog_steps, e, eye,
                            X1, X2, m1, m2,
                            cached_vals1, cached_vals2,
                            cached_grad1, cached_grad2):
        # Cap-then-ridge projection of the opposite subsystem's empirical
        # covariance into Γ = {Θ : ε I ⪯ Θ, ‖Θ‖_op ≤ K}, matching the
        # paper's Algorithm 2.
        emp_C  = _truncate_cov_op_norm(covariance(X2), cov_max_norm, e)
        chol_C = jax.numpy.linalg.cholesky(emp_C, upper=False)
        (rng_key, accept1, X1, m1,
         cached_vals1, cached_grad1) = _local_single_system(
            rng_key, h, alpha, leapfrog_steps, chol_C,
            X1, m1, cached_vals1, cached_grad1)
        emp_C  = _truncate_cov_op_norm(covariance(X1), cov_max_norm, e)
        chol_C = jax.numpy.linalg.cholesky(emp_C, upper=False)
        (rng_key, accept2, X2, m2,
         cached_vals2, cached_grad2) = _local_single_system(
            rng_key, h, alpha, leapfrog_steps, chol_C,
            X2, m2, cached_vals2, cached_grad2)
        return (rng_key, (accept1 + accept2) / 2, X1, X2, m1, m2,
                cached_vals1, cached_vals2, cached_grad1, cached_grad2)

    if use_independent:
        # ---- INDEPENDENT-SHARDS path ----
        # Each shard runs `step_single_device` on its LOCAL chains. No psum.
        # rng_key is sharded as a (n_shards,) array; each shard pulls [0].

        def _step_indep_inner(rng_key_per_shard, h, alpha, leapfrog_steps, e, eye,
                                X1_local, X2_local, m1_local, m2_local,
                                cv1, cv2, cg1, cg2):
            rng_key = rng_key_per_shard[0]
            (rng_key_out, accept_local, X1, X2, m1, m2,
             cv1, cv2, cg1, cg2) = step_single_device(
                rng_key, h, alpha, leapfrog_steps, e, eye,
                X1_local, X2_local, m1_local, m2_local, cv1, cv2, cg1, cg2)
            # accept_local is a SCALAR per-shard mean. To keep the output
            # spec compatible with `P('chain')` we pack it into a (1,) array.
            return (rng_key_out[None], accept_local[None],
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2)

        sharded_step_indep = shard_map(
            _step_indep_inner, mesh=mesh,
            in_specs=(P('chain'), P(), P(), P(), P(), P(),
                       P('chain'), P('chain'), P('chain'), P('chain'),
                       P('chain'), P('chain'), P('chain'), P('chain')),
            out_specs=(P('chain'), P('chain'),
                        P('chain'), P('chain'), P('chain'), P('chain'),
                        P('chain'), P('chain'), P('chain'), P('chain')),
            check_rep=False,
        )

        def step(rng_key, h, alpha, leapfrog_steps, e, eye,
                 X1, X2, m1, m2,
                 cached_vals1, cached_vals2, cached_grad1, cached_grad2):
            rng_key, key = jax.random.split(rng_key)
            keys = jax.random.split(key, n_shards)
            (_keys_out, accept_per_shard, X1, X2, m1, m2,
             cached_vals1, cached_vals2, cached_grad1, cached_grad2) = sharded_step_indep(
                keys, h, alpha, leapfrog_steps, e, eye,
                X1, X2, m1, m2, cached_vals1, cached_vals2,
                cached_grad1, cached_grad2)
            # Global accept = mean over shard-local means (each shard had the
            # same number of chains -> simple average is unbiased).
            accept = accept_per_shard.mean()
            return (rng_key, accept, X1, X2, m1, m2,
                    cached_vals1, cached_vals2, cached_grad1, cached_grad2)
    elif use_shard:
        def _step_inner_for_one_iter(rng_key_per_shard, h, alpha, leapfrog_steps,
                                      e, eye,
                                      X1_local, X2_local, m1_local, m2_local,
                                      cv1_local, cv2_local,
                                      cg1_local, cg2_local, n_global):
            rng_key = rng_key_per_shard[0]
            chol_C2 = _cov_chol_psum(X2_local, e, eye, n_global)
            (rng_key, accept1, X1_local, m1_local,
             cv1_local, cg1_local) = _local_single_system(
                rng_key, h, alpha, leapfrog_steps, chol_C2,
                X1_local, m1_local, cv1_local, cg1_local,
                chain_axis_name='chain')
            chol_C1 = _cov_chol_psum(X1_local, e, eye, n_global)
            (rng_key, accept2, X2_local, m2_local,
             cv2_local, cg2_local) = _local_single_system(
                rng_key, h, alpha, leapfrog_steps, chol_C1,
                X2_local, m2_local, cv2_local, cg2_local,
                chain_axis_name='chain')
            return (rng_key[None], (accept1 + accept2) / 2,
                    X1_local, X2_local, m1_local, m2_local,
                    cv1_local, cv2_local, cg1_local, cg2_local)

        sharded_step_inner = shard_map(
            _step_inner_for_one_iter, mesh=mesh,
            in_specs=(P('chain'), P(), P(), P(), P(), P(),
                       P('chain'), P('chain'), P('chain'), P('chain'),
                       P('chain'), P('chain'), P('chain'), P('chain'), P()),
            out_specs=(P('chain'), P(),
                        P('chain'), P('chain'), P('chain'), P('chain'),
                        P('chain'), P('chain'), P('chain'), P('chain')),
            check_rep=False,
        )

        def step(rng_key, h, alpha, leapfrog_steps, e, eye,
                 X1, X2, m1, m2,
                 cached_vals1, cached_vals2, cached_grad1, cached_grad2):
            n_global = X1.shape[0]
            rng_key, key = jax.random.split(rng_key)
            keys = jax.random.split(key, n_shards)
            (_, accept, X1, X2, m1, m2,
             cached_vals1, cached_vals2, cached_grad1, cached_grad2) = sharded_step_inner(
                keys, h, alpha, leapfrog_steps, e, eye,
                X1, X2, m1, m2, cached_vals1, cached_vals2,
                cached_grad1, cached_grad2, n_global)
            return (rng_key, accept, X1, X2, m1, m2,
                    cached_vals1, cached_vals2, cached_grad1, cached_grad2)
    else:
        step = step_single_device

    # ---------- jax_steps: the whole fori_loop -----------------------------

    def _h_jitter(rng_key, h, lr_accept_ratio):
        """Single split + one shape-(2,) uniform call for the h-jitter draws."""
        rng_key, k = jax.random.split(rng_key)
        xis = jax.random.uniform(k, [2])
        accept_h = xis[0] < lr_accept_ratio
        h_temp = h * (accept_h + (1.0 - accept_h) * (1 - (1 - xis[1]) ** (1 / 3)))
        return rng_key, h_temp

    # ---------- helper: write `concat(X1, X2)` into samples_buf ----------
    # Pattern shared by all three sample-saving inner loops below.
    # `samples` shape: (n_thin, 2*n_chains_local, d). Save the concatenated
    # post-step state at iter `(k+1)*thin` into row `k`.
    def _save_samples_step(samples, ii, thin, X1, X2):
        n_thin = samples.shape[0]
        X_concat = jax.numpy.concatenate([X1, X2], axis=0)   # (2*n_local, d)
        do_save = ((ii + 1) % thin) == 0
        save_idx = jax.numpy.minimum(
            jax.numpy.maximum((ii + 1) // thin - 1, 0),
            n_thin - 1)
        new_row = jax.numpy.where(do_save, X_concat, samples[save_idx])
        return samples.at[save_idx].set(new_row)

    if use_independent:
        # ---- INDEPENDENT-SHARDS jax_steps (per-shard fori_loop, no psum) ----
        # Each shard runs a complete CoupledMAKLA with local cov.

        def _jax_steps_indep_inner(rng_key_per_shard,
                                    h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                                    e, eye,
                                    X1_local, X2_local, m1_local, m2_local,
                                    cv1_local, cv2_local, cg1_local, cg2_local):
            rng_key = rng_key_per_shard[0]
            # Accumulator shape: (n_per_local, accum_dim) where accum_dim
            # is `test_dim` if a test_fn was given, otherwise the chain dim.
            n_per_local = X1_local.shape[0]
            accum_dim   = test_dim if use_test else X1_local.shape[1]
            running_means         = jax.numpy.zeros((n_per_local, accum_dim))
            running_squared_means = jax.numpy.zeros((n_per_local, accum_dim))
            running_accept_prob   = jax.numpy.zeros(())

            def body(ii, val):
                (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                 running_means, running_squared_means, running_accept_prob) = val

                rng_key, h_temp = _h_jitter(rng_key, h, lr_accept_ratio)

                # Local single-device coupled MAKLA step (no psum).
                (rng_key, accept_prob, X1, X2, m1, m2,
                 cv1, cv2, cg1, cg2) = step_single_device(
                    rng_key, h_temp, alpha, leapfrog_steps, e, eye,
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2)

                # Apply test_fn if provided (e.g. to track stats in
                # constrained X coords); else accumulate raw chain state.
                if use_test:
                    tX1 = vectorized_test_fn(X1)
                    tX2 = vectorized_test_fn(X2)
                else:
                    tX1, tX2 = X1, X2
                running_means         = running_means + (tX1 + tX2) / (2 * num_iters)
                running_squared_means = running_squared_means + (tX1 ** 2 + tX2 ** 2) / (2 * num_iters)
                running_accept_prob   = running_accept_prob + accept_prob / num_iters

                return (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                        running_means, running_squared_means, running_accept_prob)

            init = (rng_key, X1_local, X2_local, m1_local, m2_local,
                    cv1_local, cv2_local, cg1_local, cg2_local,
                    running_means, running_squared_means, running_accept_prob)
            final = jax.lax.fori_loop(0, num_iters, body, init)
            (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
             running_means, running_squared_means, running_accept_prob) = final
            # Pack accept-prob into a (1,) array so it shards along 'chain'.
            return (rng_key[None],
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                    running_means, running_squared_means,
                    running_accept_prob[None])

        sharded_jax_steps_indep = shard_map(
            _jax_steps_indep_inner, mesh=mesh,
            in_specs=(P('chain'),
                       P(), P(), P(), P(), P(), P(), P(),
                       P('chain'), P('chain'), P('chain'), P('chain'),
                       P('chain'), P('chain'), P('chain'), P('chain')),
            out_specs=(P('chain'),
                        P('chain'), P('chain'), P('chain'), P('chain'),
                        P('chain'), P('chain'), P('chain'), P('chain'),
                        P('chain'), P('chain'), P('chain')),
            check_rep=False,
        )

        def jax_steps(rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                      e, eye, X1, X2, m1, m2,
                      cached_vals1=None, cached_vals2=None,
                      cached_grad1=None, cached_grad2=None):
            # Lazy cache init (single fused call per system).
            if cached_vals1 is None or cached_grad1 is None:
                cv1, cg1 = _val_and_grad(X1)
                cached_vals1 = cv1 if cached_vals1 is None else cached_vals1
                cached_grad1 = cg1 if cached_grad1 is None else cached_grad1
            if cached_vals2 is None or cached_grad2 is None:
                cv2, cg2 = _val_and_grad(X2)
                cached_vals2 = cv2 if cached_vals2 is None else cached_vals2
                cached_grad2 = cg2 if cached_grad2 is None else cached_grad2

            keys = jax.random.split(rng_key, n_shards)
            (next_keys, X1, X2, m1, m2,
             cached_vals1, cached_vals2, cached_grad1, cached_grad2,
             running_means, running_squared_means, running_accept_per_shard) = sharded_jax_steps_indep(
                keys, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                X1, X2, m1, m2, cached_vals1, cached_vals2,
                cached_grad1, cached_grad2)
            running_accept_prob = running_accept_per_shard.mean()
            return (next_keys[0], h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                    e, eye, X1, X2, m1, m2,
                    cached_vals1, cached_vals2, cached_grad1, cached_grad2,
                    running_means, running_squared_means, running_accept_prob)

        # ---- Independent-shards jax_steps WITH samples ----
        # Per-shard inner saves to a per-shard samples_buf of shape
        # (n_thin, 2*n_per_local, d). After shard_map, the global samples
        # has shape (n_thin, 2*N_per_local*n_shards, d) = (n_thin, n_chains_total, d)
        # with chain ordering: shard0_X1, shard0_X2, shard1_X1, shard1_X2, ...
        # (per-shard interleaved, NOT matching state['beta']'s
        # all_X1-then-all_X2 layout). Caller's wrapper documents this.
        def _jax_steps_indep_inner_with_samples(
                rng_key_per_shard, samples_buf_local, thin,
                h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                e, eye,
                X1_local, X2_local, m1_local, m2_local,
                cv1_local, cv2_local, cg1_local, cg2_local):
            rng_key = rng_key_per_shard[0]
            n_per_local = X1_local.shape[0]
            accum_dim   = test_dim if use_test else X1_local.shape[1]
            running_means         = jax.numpy.zeros((n_per_local, accum_dim))
            running_squared_means = jax.numpy.zeros((n_per_local, accum_dim))
            running_accept_prob   = jax.numpy.zeros(())

            def body(ii, val):
                (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                 running_means, running_squared_means, running_accept_prob,
                 samples) = val

                rng_key, h_temp = _h_jitter(rng_key, h, lr_accept_ratio)

                (rng_key, accept_prob, X1, X2, m1, m2,
                 cv1, cv2, cg1, cg2) = step_single_device(
                    rng_key, h_temp, alpha, leapfrog_steps, e, eye,
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2)

                if use_test:
                    tX1 = vectorized_test_fn(X1)
                    tX2 = vectorized_test_fn(X2)
                else:
                    tX1, tX2 = X1, X2
                running_means         = running_means + (tX1 + tX2) / (2 * num_iters)
                running_squared_means = running_squared_means + (tX1 ** 2 + tX2 ** 2) / (2 * num_iters)
                running_accept_prob   = running_accept_prob + accept_prob / num_iters

                samples = _save_samples_step(samples, ii, thin, X1, X2)

                return (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                        running_means, running_squared_means, running_accept_prob,
                        samples)

            init = (rng_key, X1_local, X2_local, m1_local, m2_local,
                    cv1_local, cv2_local, cg1_local, cg2_local,
                    running_means, running_squared_means, running_accept_prob,
                    samples_buf_local)
            final = jax.lax.fori_loop(0, num_iters, body, init)
            (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2,
             running_means, running_squared_means, running_accept_prob,
             samples) = final
            return (rng_key[None],
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                    running_means, running_squared_means,
                    running_accept_prob[None],
                    samples)

        sharded_jax_steps_indep_with_samples = shard_map(
            _jax_steps_indep_inner_with_samples, mesh=mesh,
            in_specs=(P('chain'),                                 # rng_key_per_shard
                       P(None, 'chain', None),                    # samples_buf: (n_thin, n_chains_total, d), sharded on axis 1
                       P(),                                        # thin
                       P(), P(), P(), P(), P(), P(), P(),          # h, alpha, lf, lr, num_iters, e, eye
                       P('chain'), P('chain'), P('chain'), P('chain'),   # X1,X2,m1,m2
                       P('chain'), P('chain'), P('chain'), P('chain')),  # cv1,cv2,cg1,cg2
            out_specs=(P('chain'),                                 # rng_key
                        P('chain'), P('chain'), P('chain'), P('chain'),  # X1,X2,m1,m2
                        P('chain'), P('chain'), P('chain'), P('chain'),  # cv1,cv2,cg1,cg2
                        P('chain'), P('chain'), P('chain'),              # running_means/sq/acc
                        P(None, 'chain', None)),                          # samples: (n_thin, n_chains_total, d)
            check_rep=False,
        )

        def jax_steps_with_samples(rng_key, samples_buf, thin,
                                    h, alpha, leapfrog_steps, lr_accept_ratio,
                                    num_iters, e, eye, X1, X2, m1, m2,
                                    cached_vals1=None, cached_vals2=None,
                                    cached_grad1=None, cached_grad2=None):
            if cached_vals1 is None or cached_grad1 is None:
                cv1, cg1 = _val_and_grad(X1)
                cached_vals1 = cv1 if cached_vals1 is None else cached_vals1
                cached_grad1 = cg1 if cached_grad1 is None else cached_grad1
            if cached_vals2 is None or cached_grad2 is None:
                cv2, cg2 = _val_and_grad(X2)
                cached_vals2 = cv2 if cached_vals2 is None else cached_vals2
                cached_grad2 = cg2 if cached_grad2 is None else cached_grad2

            keys = jax.random.split(rng_key, n_shards)
            (next_keys, X1, X2, m1, m2,
             cached_vals1, cached_vals2, cached_grad1, cached_grad2,
             running_means, running_squared_means, running_accept_per_shard,
             samples) = sharded_jax_steps_indep_with_samples(
                keys, samples_buf, thin,
                h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                X1, X2, m1, m2, cached_vals1, cached_vals2,
                cached_grad1, cached_grad2)
            running_accept_prob = running_accept_per_shard.mean()
            return (next_keys[0], h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                    e, eye, X1, X2, m1, m2,
                    cached_vals1, cached_vals2, cached_grad1, cached_grad2,
                    running_means, running_squared_means, running_accept_prob,
                    samples)
    elif not use_shard:
        def jax_inner_loop(ii, val):
            (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
             X1, X2, m1, m2,
             cv1, cv2, cg1, cg2,
             running_means, running_squared_means, running_accept_prob) = val

            rng_key, h_temp = _h_jitter(rng_key, h, lr_accept_ratio)

            (rng_key, accept_prob, X1, X2, m1, m2,
             cv1, cv2, cg1, cg2) = step(
                rng_key, h_temp, alpha, leapfrog_steps, e, eye,
                X1, X2, m1, m2, cv1, cv2, cg1, cg2)
            if use_test:
                tX1 = vectorized_test_fn(X1)
                tX2 = vectorized_test_fn(X2)
            else:
                tX1, tX2 = X1, X2
            running_means = running_means + (tX1 + tX2) / (2 * num_iters)
            running_squared_means = running_squared_means + (tX1 ** 2 + tX2 ** 2) / (2 * num_iters)
            running_accept_prob = running_accept_prob + accept_prob / num_iters

            return (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                    running_means, running_squared_means, running_accept_prob)

        def jax_steps(rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                      e, eye, X1, X2, m1, m2,
                      cached_vals1=None, cached_vals2=None,
                      cached_grad1=None, cached_grad2=None):
            # Initialise (lpost, grad) caches with a single fused call per system
            if cached_vals1 is None or cached_grad1 is None:
                cv1, cg1 = _val_and_grad(X1)
                cached_vals1 = cv1 if cached_vals1 is None else cached_vals1
                cached_grad1 = cg1 if cached_grad1 is None else cached_grad1
            if cached_vals2 is None or cached_grad2 is None:
                cv2, cg2 = _val_and_grad(X2)
                cached_vals2 = cv2 if cached_vals2 is None else cached_vals2
                cached_grad2 = cg2 if cached_grad2 is None else cached_grad2
            accum_dim = test_dim if use_test else X1.shape[1]
            running_means = jax.numpy.zeros((X1.shape[0], accum_dim))
            running_squared_means = jax.numpy.zeros((X1.shape[0], accum_dim))
            running_accept_prob = 0
            val = (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                   X1, X2, m1, m2,
                   cached_vals1, cached_vals2, cached_grad1, cached_grad2,
                   running_means, running_squared_means, running_accept_prob)
            val = jax.lax.fori_loop(0, num_iters, jax_inner_loop, val)
            return val

        # ---- Single-device jax_steps WITH samples ----
        # samples_buf shape: (n_thin, 2*N, d), chain layout = concat(X1, X2)
        # matching state['beta'] for the single-device path.
        def jax_inner_loop_with_samples(ii, val):
            (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
             X1, X2, m1, m2, cv1, cv2, cg1, cg2,
             running_means, running_squared_means, running_accept_prob,
             thin, samples) = val

            rng_key, h_temp = _h_jitter(rng_key, h, lr_accept_ratio)

            (rng_key, accept_prob, X1, X2, m1, m2,
             cv1, cv2, cg1, cg2) = step(
                rng_key, h_temp, alpha, leapfrog_steps, e, eye,
                X1, X2, m1, m2, cv1, cv2, cg1, cg2)
            if use_test:
                tX1 = vectorized_test_fn(X1)
                tX2 = vectorized_test_fn(X2)
            else:
                tX1, tX2 = X1, X2
            running_means = running_means + (tX1 + tX2) / (2 * num_iters)
            running_squared_means = running_squared_means + (tX1 ** 2 + tX2 ** 2) / (2 * num_iters)
            running_accept_prob = running_accept_prob + accept_prob / num_iters

            samples = _save_samples_step(samples, ii, thin, X1, X2)

            return (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                    running_means, running_squared_means, running_accept_prob,
                    thin, samples)

        def jax_steps_with_samples(rng_key, samples_buf, thin,
                                    h, alpha, leapfrog_steps, lr_accept_ratio,
                                    num_iters, e, eye, X1, X2, m1, m2,
                                    cached_vals1=None, cached_vals2=None,
                                    cached_grad1=None, cached_grad2=None):
            if cached_vals1 is None or cached_grad1 is None:
                cv1, cg1 = _val_and_grad(X1)
                cached_vals1 = cv1 if cached_vals1 is None else cached_vals1
                cached_grad1 = cg1 if cached_grad1 is None else cached_grad1
            if cached_vals2 is None or cached_grad2 is None:
                cv2, cg2 = _val_and_grad(X2)
                cached_vals2 = cv2 if cached_vals2 is None else cached_vals2
                cached_grad2 = cg2 if cached_grad2 is None else cached_grad2
            accum_dim = test_dim if use_test else X1.shape[1]
            running_means = jax.numpy.zeros((X1.shape[0], accum_dim))
            running_squared_means = jax.numpy.zeros((X1.shape[0], accum_dim))
            running_accept_prob = 0
            val = (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                   X1, X2, m1, m2,
                   cached_vals1, cached_vals2, cached_grad1, cached_grad2,
                   running_means, running_squared_means, running_accept_prob,
                   thin, samples_buf)
            val = jax.lax.fori_loop(0, num_iters, jax_inner_loop_with_samples, val)
            # Strip thin (don't return) and return samples as last entry.
            (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
             X1, X2, m1, m2, cv1, cv2, cg1, cg2,
             running_means, running_squared_means, running_accept_prob,
             _thin, samples) = val
            return (rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                    running_means, running_squared_means, running_accept_prob,
                    samples)
    else:
        def _jax_steps_inner(rng_key_per_shard,
                              h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                              e, eye,
                              X1_local, X2_local, m1_local, m2_local,
                              cv1_local, cv2_local, cg1_local, cg2_local, n_global):
            """Fused-psum sharded fori_loop body (Option A).

            Per-iter collective count: 2 packed psums (one per system),
            down from 6 in the naive version. Strategy:

              * `chol_C2` (used to step X1) is carried across iterations:
                computed at the END of iter t (during X2's packed psum) and
                consumed at the START of iter t+1 (to step X1).
              * `chol_C1` (used to step X2) is computed mid-iter t,
                bundled with the accept reduction for X1 into ONE psum.
              * Initial `chol_C2` (for the very first X1 step) is computed
                pre-loop with one cov+chol psum.
            """
            rng_key = rng_key_per_shard[0]
            running_means = jax.numpy.zeros(X1_local.shape)
            running_squared_means = jax.numpy.zeros(X1_local.shape)
            running_accept_prob = jax.numpy.zeros(())

            # One-time pre-loop reduction: chol_C2 for the very first iter.
            chol_C2_init = _cov_chol_psum(X2_local, e, eye, n_global)

            def body(ii, val):
                (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2, chol_C2,
                 running_means, running_squared_means, running_accept_prob) = val

                rng_key, h_temp = _h_jitter(rng_key, h, lr_accept_ratio)

                # --- System 1: step X1 with carried chol_C2 ---
                # Returns LOCAL accept sum; cross-shard reduction is fused
                # into the next packed psum below.
                (rng_key, accept1_local_sum, X1, m1, cv1, cg1) = _local_single_system(
                    rng_key, h_temp, alpha, leapfrog_steps, chol_C2,
                    X1, m1, cv1, cg1, return_accept_local_sum=True)
                # ONE packed psum: accept1 (global mean) + chol(cov(X1)+e*eye).
                accept1, chol_C1 = _packed_psum_for_system(
                    X1, accept1_local_sum, n_global, e, eye)

                # --- System 2: step X2 with chol_C1 ---
                (rng_key, accept2_local_sum, X2, m2, cv2, cg2) = _local_single_system(
                    rng_key, h_temp, alpha, leapfrog_steps, chol_C1,
                    X2, m2, cv2, cg2, return_accept_local_sum=True)
                # ONE packed psum: accept2 (global mean) + chol(cov(X2)+e*eye).
                # The new chol_C2 is carried into the next iter for X1's step.
                accept2, chol_C2 = _packed_psum_for_system(
                    X2, accept2_local_sum, n_global, e, eye)

                accept_prob = (accept1 + accept2) / 2

                running_means = running_means + (X1 + X2) / (2 * num_iters)
                running_squared_means = running_squared_means + (X1 ** 2 + X2 ** 2) / (2 * num_iters)
                running_accept_prob = running_accept_prob + accept_prob / num_iters

                return (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2, chol_C2,
                        running_means, running_squared_means, running_accept_prob)

            init = (rng_key, X1_local, X2_local, m1_local, m2_local,
                    cv1_local, cv2_local, cg1_local, cg2_local, chol_C2_init,
                    running_means, running_squared_means, running_accept_prob)
            final = jax.lax.fori_loop(0, num_iters, body, init)
            (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2, _chol_C2_unused,
             running_means, running_squared_means, running_accept_prob) = final
            return (rng_key[None],
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                    running_means, running_squared_means, running_accept_prob)

        sharded_jax_steps = shard_map(
            _jax_steps_inner, mesh=mesh,
            in_specs=(P('chain'),
                       P(), P(), P(), P(), P(), P(), P(),
                       P('chain'), P('chain'), P('chain'), P('chain'),
                       P('chain'), P('chain'), P('chain'), P('chain'),
                       P()),
            out_specs=(P('chain'),
                        P('chain'), P('chain'), P('chain'), P('chain'),
                        P('chain'), P('chain'), P('chain'), P('chain'),
                        P('chain'), P('chain'), P()),
            check_rep=False,
        )

        def jax_steps(rng_key, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                      e, eye, X1, X2, m1, m2,
                      cached_vals1=None, cached_vals2=None,
                      cached_grad1=None, cached_grad2=None):
            # Initialise (lpost, grad) caches with a single fused call per system
            if cached_vals1 is None or cached_grad1 is None:
                cv1, cg1 = _val_and_grad(X1)
                cached_vals1 = cv1 if cached_vals1 is None else cached_vals1
                cached_grad1 = cg1 if cached_grad1 is None else cached_grad1
            if cached_vals2 is None or cached_grad2 is None:
                cv2, cg2 = _val_and_grad(X2)
                cached_vals2 = cv2 if cached_vals2 is None else cached_vals2
                cached_grad2 = cg2 if cached_grad2 is None else cached_grad2
            n_global = X1.shape[0]
            keys = jax.random.split(rng_key, n_shards)
            (next_keys, X1, X2, m1, m2,
             cached_vals1, cached_vals2, cached_grad1, cached_grad2,
             running_means, running_squared_means, running_accept_prob) = sharded_jax_steps(
                keys, h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                X1, X2, m1, m2, cached_vals1, cached_vals2,
                cached_grad1, cached_grad2, n_global)
            return (next_keys[0], h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                    e, eye, X1, X2, m1, m2,
                    cached_vals1, cached_vals2, cached_grad1, cached_grad2,
                    running_means, running_squared_means, running_accept_prob)

        # ---- Sharded-with-psum jax_steps WITH samples ----
        # samples_buf shape: (n_thin, 2*N_global, d), sharded along axis 1.
        # Per-shard rows = local concat(X1, X2). Global gather order:
        # shard0_X1, shard0_X2, shard1_X1, shard1_X2, ...
        def _jax_steps_inner_with_samples(
                rng_key_per_shard, samples_buf_local, thin,
                h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                e, eye,
                X1_local, X2_local, m1_local, m2_local,
                cv1_local, cv2_local, cg1_local, cg2_local, n_global):
            rng_key = rng_key_per_shard[0]
            running_means = jax.numpy.zeros(X1_local.shape)
            running_squared_means = jax.numpy.zeros(X1_local.shape)
            running_accept_prob = jax.numpy.zeros(())

            chol_C2_init = _cov_chol_psum(X2_local, e, eye, n_global)

            def body(ii, val):
                (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2, chol_C2,
                 running_means, running_squared_means, running_accept_prob,
                 samples) = val

                rng_key, h_temp = _h_jitter(rng_key, h, lr_accept_ratio)

                (rng_key, accept1_local_sum, X1, m1, cv1, cg1) = _local_single_system(
                    rng_key, h_temp, alpha, leapfrog_steps, chol_C2,
                    X1, m1, cv1, cg1, return_accept_local_sum=True)
                accept1, chol_C1 = _packed_psum_for_system(
                    X1, accept1_local_sum, n_global, e, eye)

                (rng_key, accept2_local_sum, X2, m2, cv2, cg2) = _local_single_system(
                    rng_key, h_temp, alpha, leapfrog_steps, chol_C1,
                    X2, m2, cv2, cg2, return_accept_local_sum=True)
                accept2, chol_C2 = _packed_psum_for_system(
                    X2, accept2_local_sum, n_global, e, eye)

                accept_prob = (accept1 + accept2) / 2

                running_means = running_means + (X1 + X2) / (2 * num_iters)
                running_squared_means = running_squared_means + (X1 ** 2 + X2 ** 2) / (2 * num_iters)
                running_accept_prob = running_accept_prob + accept_prob / num_iters

                samples = _save_samples_step(samples, ii, thin, X1, X2)

                return (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2, chol_C2,
                        running_means, running_squared_means, running_accept_prob,
                        samples)

            init = (rng_key, X1_local, X2_local, m1_local, m2_local,
                    cv1_local, cv2_local, cg1_local, cg2_local, chol_C2_init,
                    running_means, running_squared_means, running_accept_prob,
                    samples_buf_local)
            final = jax.lax.fori_loop(0, num_iters, body, init)
            (rng_key, X1, X2, m1, m2, cv1, cv2, cg1, cg2, _chol_C2_unused,
             running_means, running_squared_means, running_accept_prob,
             samples) = final
            return (rng_key[None],
                    X1, X2, m1, m2, cv1, cv2, cg1, cg2,
                    running_means, running_squared_means, running_accept_prob,
                    samples)

        sharded_jax_steps_with_samples = shard_map(
            _jax_steps_inner_with_samples, mesh=mesh,
            in_specs=(P('chain'),                                 # rng_key_per_shard
                       P(None, 'chain', None),                    # samples_buf
                       P(),                                        # thin
                       P(), P(), P(), P(), P(), P(), P(),          # h, alpha, lf, lr, num_iters, e, eye
                       P('chain'), P('chain'), P('chain'), P('chain'),   # X1,X2,m1,m2
                       P('chain'), P('chain'), P('chain'), P('chain'),   # cv1,cv2,cg1,cg2
                       P()),                                       # n_global
            out_specs=(P('chain'),                                 # rng_key
                        P('chain'), P('chain'), P('chain'), P('chain'),  # X1,X2,m1,m2
                        P('chain'), P('chain'), P('chain'), P('chain'),  # cv1,cv2,cg1,cg2
                        P('chain'), P('chain'), P(),                      # running_means/sq/acc (acc replicated)
                        P(None, 'chain', None)),                          # samples
            check_rep=False,
        )

        def jax_steps_with_samples(rng_key, samples_buf, thin,
                                    h, alpha, leapfrog_steps, lr_accept_ratio,
                                    num_iters, e, eye, X1, X2, m1, m2,
                                    cached_vals1=None, cached_vals2=None,
                                    cached_grad1=None, cached_grad2=None):
            if cached_vals1 is None or cached_grad1 is None:
                cv1, cg1 = _val_and_grad(X1)
                cached_vals1 = cv1 if cached_vals1 is None else cached_vals1
                cached_grad1 = cg1 if cached_grad1 is None else cached_grad1
            if cached_vals2 is None or cached_grad2 is None:
                cv2, cg2 = _val_and_grad(X2)
                cached_vals2 = cv2 if cached_vals2 is None else cached_vals2
                cached_grad2 = cg2 if cached_grad2 is None else cached_grad2
            n_global = X1.shape[0]
            keys = jax.random.split(rng_key, n_shards)
            (next_keys, X1, X2, m1, m2,
             cached_vals1, cached_vals2, cached_grad1, cached_grad2,
             running_means, running_squared_means, running_accept_prob,
             samples) = sharded_jax_steps_with_samples(
                keys, samples_buf, thin,
                h, alpha, leapfrog_steps, lr_accept_ratio, num_iters, e, eye,
                X1, X2, m1, m2, cached_vals1, cached_vals2,
                cached_grad1, cached_grad2, n_global)
            return (next_keys[0], h, alpha, leapfrog_steps, lr_accept_ratio, num_iters,
                    e, eye, X1, X2, m1, m2,
                    cached_vals1, cached_vals2, cached_grad1, cached_grad2,
                    running_means, running_squared_means, running_accept_prob,
                    samples)

    return step, jax_steps, jax_steps_with_samples
