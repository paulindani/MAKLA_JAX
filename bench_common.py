"""Shared infrastructure for the MAKLA / NUTS benchmark scripts.

Common pipeline:
  load_model -> pso_trust_ncg_map -> hessian_precondition -> make_rescaled

All sampler code lives in `bench_makla.py` / `bench_nuts.py`.
"""

# IMPORTANT: XLA_FLAGS must be set BEFORE `import jax` anywhere in the
# process. Bench scripts should `from bench_common import ...` *before*
# importing jax (or they should just not import jax directly).
#
# `BENCH_N_DEVICES` controls the CPU device count exposed to XLA via
# `--xla_force_host_platform_device_count`. Default 14 (matches our
# 14-physical-core reference machine). Set to a smaller value when
# running on machines with fewer cores. Ignored on GPU runs (where
# `JAX_PLATFORMS=gpu` overrides the CPU device-count flag).
import os
_N_DEVICES_DEFAULT = int(os.environ.get("BENCH_N_DEVICES", 14))
os.environ.setdefault(
    "XLA_FLAGS",
    f"--xla_force_host_platform_device_count={_N_DEVICES_DEFAULT}",
)

# Silence INFO-level chatter from third-party loggers that import-time-log
# (jax announces TPU absence). We do this BEFORE importing those packages
# so the messages are caught.
import logging
for _logname in ("jax._src.xla_bridge",):
    logging.getLogger(_logname).setLevel(logging.WARNING)

import glob
import importlib
import time

import jax
# Enable double precision for all JAX computation by default. Bench
# diagnostics (R-hat, ESS, bootstrap variance) require enough precision
# to distinguish a stuck chain (within-chain variance ~ machine zero)
# from a slowly mixing one. Float32 noise (~1e-7 of magnitude) overlaps
# with realistic small variances on normalized parameters; float64
# (~1e-15) leaves a clear gap.
#
# Set `BENCH_USE_X64=0` to switch the whole pipeline to float32 (e.g.
# for GPU runs where fp32 throughput is 2x-30x higher than fp64).
# Caveat: the absolute-scale stuck mask in `_stuck_within_var_mask`
# uses `abs_eps=1e-12` which is well below fp32's ~1e-7 roundoff at
# unit scale. Set `BENCH_STUCK_ABS_EPS=1e-5` (or similar) when running
# in fp32 to avoid false-positives. NUTS leapfrog is also more prone
# to divergences in fp32; expect somewhat smaller adapted step sizes.
_USE_X64 = bool(int(os.environ.get("BENCH_USE_X64", 1)))
jax.config.update("jax_enable_x64", _USE_X64)

# On Ampere+ NVIDIA GPUs, JAX defaults `jax_default_matmul_precision='default'`,
# which routes fp32 matmul through TF32 (~10-bit mantissa). For the bench's
# Hessian-rescaling matmuls (`grad @ C`, running cov `outer(X,X)`, etc.),
# TF32 introduces enough systematic bias to break the 1-sys adapt geometric
# ladder in fp32 (acc plateaus at ~0.94 instead of climbing toward 1.0).
# Forcing 'highest' uses true fp32 internally and matches CPU behaviour.
# CPU runs are unaffected (CPU XLA already uses fp32 for fp32 matmul).
jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as _jnp_probe
print(f"[bench_common] BENCH_USE_X64={int(_USE_X64)}  "
      f"default_dtype={_jnp_probe.zeros(()).dtype}  "
      f"matmul_precision=highest", flush=True)
del _jnp_probe
import jax.numpy as jnp
import numpy as np
import pyswarms as ps
from scipy.optimize import minimize
from jax.sharding import Mesh, PartitionSpec as P
from jax.experimental.shard_map import shard_map


# Models package and source folder. Default points at the standard
# PosteriorDB panel in `jax_models/`; the synthetic-target orchestrators
# override via `BENCH_MODELS_PKG=jax_models_synthetic` so the same bench
# scripts iterate over a different set of models without needing per-bench
# filtering logic. The package and folder must agree (one importable
# Python package, the folder pointing at its source files).
#
# `BENCH_MODELS_PKG` may be a comma-separated list of packages, in which
# case `load_model` tries each in order until import succeeds. The first
# entry is treated as the "primary" namespace -- `get_model_names` and
# `_MODELS_FOLDER` derive from it. Use this to merge multiple model dirs
# (e.g. `jax_models_big,jax_models` for high-d benches that fall back to
# the standard panel).
_MODELS_PKG_LIST = [
    p.strip() for p in os.environ.get("BENCH_MODELS_PKG", "jax_models").split(",")
    if p.strip()
]
_MODELS_PKG    = _MODELS_PKG_LIST[0]
_MODELS_FOLDER = os.environ.get("BENCH_MODELS_DIR", './' + _MODELS_PKG)


def get_model_names(folder=None):
    """Return the list of model names (filenames without .py).

    Uses `BENCH_MODELS_DIR` env var (or its default `./jax_models`) when
    `folder` is not explicitly provided.
    """
    folder = folder if folder is not None else _MODELS_FOLDER
    files = sorted(glob.glob(os.path.join(folder, '*.py')))
    names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    # Drop `__init__` if present.
    return [n for n in names if not n.startswith('__')]


def load_model(name):
    """Import a model module and return (module, d, jit_nlp, grad_nlp, hess_nlp).

    Loads from the packages set by `BENCH_MODELS_PKG` (default `jax_models`).
    May be comma-separated: the loader tries each package in order until
    import succeeds. The synthetic orchestrators override via
    `BENCH_MODELS_PKG=jax_models_synthetic`; the high-d orchestrators use
    `BENCH_MODELS_PKG=jax_models_big,jax_models` so they pick up models
    from `jax_models_big/` first and fall back to the standard panel.

    The Hessian defaults to `jax.hessian` (= `jacfwd∘jacrev`), the standard
    fwd-over-rev recipe that's optimal for most twice-differentiable nlp's.
    A model module may override this by exporting its own `hess_nlp` (already
    jitted) — the ODE models do, since `jax.experimental.ode.odeint` defines
    its adjoint via `custom_vjp` and does not support forward-mode autodiff.
    """
    last_err = None
    module = None
    for pkg in _MODELS_PKG_LIST:
        try:
            module = importlib.import_module(pkg + '.' + name)
            break
        except ModuleNotFoundError as e:
            last_err = e
    if module is None:
        raise last_err or ModuleNotFoundError(
            f"{name!r} not found in any of {_MODELS_PKG_LIST}")
    d = module.unconstrained_dim()
    jit_nlp = jax.jit(module.nlp)
    grad_nlp = jax.jit(jax.grad(jit_nlp))
    hess_nlp = getattr(module, 'hess_nlp', None)
    if hess_nlp is None:
        hess_nlp = jax.jit(jax.hessian(jit_nlp))
    return module, d, jit_nlp, grad_nlp, hess_nlp


def pso_trust_ncg_map(d, jit_nlp, grad_nlp, hess_nlp,
                      n_particles=100, pso_iters=200, seed=0):
    """PSO from N(0,2) followed by trust-ncg refinement. Returns (x0, fun)."""
    np.random.seed(seed)
    init_pos = np.random.normal(0.0, 2.0, size=(n_particles, d))
    optimizer = ps.single.GlobalBestPSO(
        n_particles=n_particles, dimensions=d,
        options={'c1': 0.5, 'c2': 0.3, 'w': 0.9, 'k': 3, 'p': 2},
        init_pos=init_pos,
    )
    vj = jax.vmap(jit_nlp)
    cost, pos = optimizer.optimize(lambda x: vj(x), iters=pso_iters, verbose=False)
    res = minimize(jit_nlp, jnp.array(pos), method='trust-ncg',
                   jac=grad_nlp, hess=hess_nlp,
                   options={'gtol': 1e-10, 'maxiter': 50000, 'disp': False})
    return jnp.array(res.x), float(res.fun)


def hessian_precondition(x0, hess_nlp):
    """Eigendecompose the Hessian at the MAP. Returns (dim_tf, inv_dim_tf)."""
    hess = hess_nlp(x0)
    eigval, eigvec = jnp.linalg.eigh(hess)
    dim_tf     = eigvec @ jnp.diag(1.0 / jnp.sqrt(jnp.abs(eigval) + 1e-10)) @ eigvec.T
    inv_dim_tf = eigvec @ jnp.diag(jnp.sqrt(jnp.abs(eigval) + 1e-10)) @ eigvec.T
    return dim_tf, inv_dim_tf


def hessian_diag_precondition(x0, hess_nlp, eps=1e-10):
    """Diagonal-of-inverse-Hessian preconditioner.

    Computes the marginal posterior std-devs under the Laplace approximation:
        diag_M[i] = sqrt( (H^{-1})[i, i] )
    where H = hess_nlp(x0) is the Hessian of the negative log posterior at
    the MAP. The preconditioner is a 1-D vector of length d (NOT the inverse
    of the diagonal of H; for non-diagonal H these differ).

    Returns the 1-D vector `diag_M` suitable for passing as `C` to
    `init_makla` -- the kernel will dispatch to its elementwise-multiplication
    code path (O(d) per stage instead of O(d²) for the dense form).

    Compared to `hessian_precondition`, this throws away cross-coordinate
    curvature info (only marginal variances), so per-grad ESS will typically
    be worse on ill-conditioned posteriors. It's the static analogue of
    NUTS WA(diag), and useful for d-large models where the dense matmul
    cost dominates per-step time.
    """
    hess = hess_nlp(x0)
    d = hess.shape[0]
    H_inv = jnp.linalg.inv(hess + eps * jnp.eye(d))
    diag_H_inv = jnp.diag(H_inv)
    # Take absolute value to guard against tiny negatives from numerical
    # noise on near-singular H. Take sqrt for the "factor" form so that
    # diag_M * diag_M = diag(H^{-1}).
    return jnp.sqrt(jnp.abs(diag_H_inv))


# When within-chain variance is essentially zero relative to the pooled
# posterior variance, the i.i.d.-cross-chain ESS formula degenerates:
#   * ESS = (W + B) / B = 1 + W/B → 1 (chains saw effectively one
#     value each; Var(chain_means) ≫ Var_within(chain)).
#   * R̂ = sqrt(((N-1)/N)W + B/N) / sqrt(W) → ∞.
# The arithmetic ESS=1 is correct (each chain delivered ~1 effective
# sample) but for diagnostic reporting it masks the failure: a 140-chain
# panel with stuck chains still tabulates as "ESS_min=1" rather than
# something obviously broken. We reclassify these points as ESS=0
# (so grad/ESS=∞) and R̂=∞ so they surface as failures in tables.
#
# Threshold is well above float64 noise (~1e-15 of the magnitude in our
# cross-chain variance computation, after enabling jax_enable_x64) and
# well below any realistic mixing level (a barely-mixing chain has
# within/total ~ 0.5; a stuck chain has within/total < 1e-13 in practice).
_STUCK_REL_EPS = 1e-12
# Absolute-scale stuck threshold: chain unable to move past floating-point
# roundoff at the parameter's natural squared magnitude.
#
# Default 1e-12 is appropriate for fp64 (~1000 × ε_machine = 2.2e-13);
# leaves a comfortable margin without false-flagging chains that moved
# by ≳ 1e-6 of the parameter scale.
#
# Override via `BENCH_STUCK_ABS_EPS` -- recommend ~1e-5 for fp32 runs
# (fp32 ε_machine ≈ 1.2e-7, so accumulator roundoff is ~1e-7 of |MAP|²).
_STUCK_ABS_EPS = float(os.environ.get(
    "BENCH_STUCK_ABS_EPS", 1e-12 if _USE_X64 else 1e-5))

def fmt_metric(x):
    """Format an ESS / grad-per-ESS / throughput value for log lines and
    tables.

    Picks the format based on magnitude so that:
      * Very large values (≥ 10000) get thousand-separated integer form.
      * Mid-range values (1 to 10000) get 1-3 decimal places.
      * Small values (10^-3 to 1) keep enough decimals to be readable
        without rounding to 0 -- the failure mode for slow chains where
        ESS/sec can be << 1.
      * Tiny values (< 10^-3) switch to scientific notation.
      * Non-finite values render as 'inf' or 'nan' (matches '%g').
    """
    import math
    try:
        f = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(f):
        return f"{f:g}"
    ax = abs(f)
    if ax == 0:
        return "0"
    if ax >= 10000:
        return f"{f:,.0f}"
    if ax >= 100:
        return f"{f:.1f}"
    if ax >= 1:
        return f"{f:.2f}"
    if ax >= 1e-3:
        return f"{f:.4f}"
    return f"{f:.2e}"


def _stuck_within_var_mask(within_var, between_var, sqmeans=None,
                            *, rel_eps=_STUCK_REL_EPS, abs_eps=_STUCK_ABS_EPS):
    """Per-coordinate boolean mask: chains have not moved meaningfully.

    Two criteria, OR'd:
      1. RELATIVE  (always): W <= rel_eps * (W + B). Catches the
         pure-stuck case where W = 0 exactly (all chains pinned to
         identical points) and any case where W is dwarfed by B.
      2. ABSOLUTE  (only if sqmeans is provided):
            W <= abs_eps * max(mean_chain[E[x^2]], 1).
         Catches the floating-point-noise regime where W is at fp
         roundoff relative to the parameter's natural squared magnitude.
         In that regime W can exceed B by many orders -- so the relative
         test misses it -- yet the chain has clearly not moved (e.g.
         NUTS rejecting every proposal at tree depth 0).

    Works on both numpy and jax arrays; the return type matches the
    input backend so callers can use np.where or jnp.where consistently.
    """
    is_jax = isinstance(within_var, jax.Array) or isinstance(between_var, jax.Array)
    xp = jnp if is_jax else np
    total = within_var + between_var
    rel_stuck = (total <= 0) | ((total > 0) & (within_var < rel_eps * total))
    if sqmeans is None:
        return rel_stuck
    pooled_sqmean = xp.mean(sqmeans, axis=-2)
    scale_sq = xp.maximum(pooled_sqmean, 1.0)
    abs_stuck = within_var <= abs_eps * scale_sq
    return rel_stuck | abs_stuck


def compute_rhat(means, sqmeans, n_steps):
    """Gelman-Rubin R-hat in the BDA3 / Brooks-Gelman 1998 form.

    For M chains of length N, with per-chain means μ_m and per-chain
    *unbiased* sample variances s²_m, the diagnostic is

        s²_m    = (1/(N-1)) Σ_i (x_{m,i} - μ_m)²    # unbiased within-chain var
        W       = (1/M) Σ_m s²_m                    # mean within-chain variance
        B       = N/(M-1) Σ_m (μ_m - μ̄)²            # between-chain variance × N
        V̂      = ((N-1)/N) W + B/N                  # marginal posterior variance
        R-hat   = sqrt(V̂ / W)

    The running accumulators give us the BIASED variance directly:
        sqmeans - means**2  =  (1/N) Σ (x_i - μ_m)²
    so we multiply by N/(N-1) to recover the unbiased s²_m.

    R-hat → 1 as the chains converge to the same stationary distribution.
    Conventionally, R-hat < 1.01 is considered "converged"; > 1.05 suggests
    the chains haven't mixed.

    Note: the truly original Gelman & Rubin 1992 formula adds a small
    `B/(MN)` correction in V̂ and an extra (d+3)/(d+1) d.f. factor inside
    the sqrt — both are dropped in BDA3 (and by Stan/PyMC) since they're
    negligible for typical M, N.

    Args:
      means:    array of shape (M, K) — per-chain means
      sqmeans:  array of shape (M, K) — per-chain mean-of-squares
      n_steps:  N, samples per chain.

    Returns:
      rhat: array of shape (K,) — R-hat per parameter dimension.
    """
    means = np.asarray(means)
    sqmeans = np.asarray(sqmeans)
    M = means.shape[0]
    N = float(n_steps)
    if M < 2 or N < 2:
        return np.full(means.shape[1], np.nan)
    # Bias-correct: convert (1/N) Σ(x-μ)² → (1/(N-1)) Σ(x-μ)².
    chain_var = (sqmeans - means ** 2) * (N / (N - 1.0))   # (M, K) unbiased
    W = chain_var.mean(axis=0)                              # (K,)
    pooled_mean = means.mean(axis=0)                        # (K,)
    B = N / (M - 1) * ((means - pooled_mean) ** 2).sum(axis=0)
    var_hat = ((N - 1) / N) * W + B / N
    rhat = np.sqrt(np.maximum(var_hat, 0.0) / np.maximum(W, 1e-30))
    # Mark stuck-chain coords as ∞ rather than ~0 (see _stuck_within_var_mask).
    stuck = np.asarray(_stuck_within_var_mask(W, B / N, sqmeans=sqmeans))
    return np.where(stuck, np.inf, rhat)


def flatten_constrained(constrained_dict):
    """Flatten a model's constrained-parameter dict into a flat 1-D vector,
    iterating in dict insertion order. JAX models' `constrain_params` returns
    keys in declaration order (Python 3.7+ dict semantics), which matches
    Stan's CSV column order — so concatenating in that order gives output
    aligned with what Stan would write.
    """
    return jnp.concatenate(
        [jnp.atleast_1d(jnp.asarray(v)).reshape(-1) for v in constrained_dict.values()])


def constrained_dim(module):
    """Return the model's constrained-space dimension by tracing
    `module.constrain_params(zeros)` and counting flat elements.

    May differ from `unconstrained_dim()`. Examples:
      * `simplex[K]`           → K-1 unconstrained, K constrained
      * `positive_ordered[K]`  → K   unconstrained, K constrained
      * `corr_matrix[K]`       → K(K-1)/2 unconstrained, K² constrained
    """
    d_unc = module.unconstrained_dim()
    out = module.constrain_params(jnp.zeros(d_unc))
    if isinstance(out, dict):
        return int(sum(jnp.atleast_1d(jnp.asarray(v)).size for v in out.values()))
    return int(jnp.atleast_1d(jnp.asarray(out)).size)


def make_rescaled(jit_nlp, dim_tf, d):
    """Build rescaled_nlp (and its grad) on the Hessian-preconditioned coords."""
    @jax.jit
    def rescaled_nlp(y):
        return jit_nlp((y.reshape([1, d]) @ dim_tf).reshape([d,]))
    rescaled_grad = jax.jit(jax.grad(rescaled_nlp))
    return rescaled_nlp, rescaled_grad


def block(x):
    """Force materialization of every leaf of x."""
    jax.block_until_ready(x)
    return x


def get_chain_mesh(n_devices=None):
    """Return a 1-D jax.sharding.Mesh with axis name 'chain'.

    Uses all jax.devices() by default; n_devices lets you select a subset.
    When running on CPU with
    `XLA_FLAGS=--xla_force_host_platform_device_count=N`, len(jax.devices())
    equals N, and each device maps to a separate host thread.
    """
    devs = np.asarray(jax.devices()[:n_devices] if n_devices else jax.devices())
    return Mesh(devs, ('chain',))


def shard_chain_axis(arr, mesh):
    """Partition a leading chain axis across the mesh's 'chain' axis.

    Only the device placement changes; values are moved to the target
    shards (no reshaping). Uses jax.device_put with NamedSharding so the
    output is directly usable as the input of a shard_map'd function.
    """
    from jax.sharding import NamedSharding
    return jax.device_put(arr, NamedSharding(mesh, P('chain')))


def time_call(fn, *args, **kwargs):
    """Call fn(*args, **kwargs), block on the result, return (output, dt)."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    block(out)
    return out, time.perf_counter() - t0


def process_ess(means, sqmeans, par_runs, ngradtot_per_chain):
    """Per-dim ESS (summed across chains) and grad/ESS.

    means and sqmeans have shape (par_runs, d); ngradtot_per_chain is the avg
    per-chain total gradient calls during sampling.

    Numerical note: the pooled posterior variance is computed via the
    *law of total variance*

        Var_total = E_chain[Var_within]  +  Var_chain[E_within]

    rather than the canonical `mean(x²) − mean(x)²` form, which suffers
    catastrophic cancellation whenever |posterior mean|² ≫ posterior
    variance.  Each per-chain biased variance `sm[i] − m[i]²` still has
    cancellation, but it is bounded by |chain mean|² × ε_machine — orders
    of magnitude smaller than the cross-chain cancellation in the original
    formula. We clip the per-chain variances at 0 to guarantee the sum is
    ≥ 0 in floating point.

    The denominator `Var_chain[E_within] = jnp.var(m)` is computed by
    JAX's two-pass `mean(|x − mean(x)|²)` algorithm, which is also ≥ 0
    by construction. So `ess = nonneg / nonneg` is guaranteed positive
    (NaN only if all chain means coincide).
    """
    bind = jnp.arange(par_runs)
    m = means[bind, ]
    sm = sqmeans[bind, ]
    # Within-chain variance (biased, per chain), clipped at 0:
    within_per_chain = jnp.maximum(sm - jnp.square(m), 0.0)   # (M, d), ≥ 0
    within_var       = within_per_chain.mean(axis=0)          # E_chain[Var_within]
    # Between-chain variance (jnp.var uses two-pass, ≥ 0 by construction):
    between_var      = jnp.var(m, axis=0)                     # Var_chain[E_within]
    test_post_var    = within_var + between_var               # ≥ 0 in fp
    ess              = test_post_var / jnp.maximum(between_var, 1e-30)
    # Stuck-chain coords: report ESS=0 and grad/ESS=∞ instead of the
    # arithmetic ESS≈1 / grad/ESS≈ngradtot (see _stuck_within_var_mask).
    stuck            = _stuck_within_var_mask(within_var, between_var, sqmeans=sm)
    ess              = jnp.where(stuck, 0.0, ess)
    grad_per_ess     = jnp.where(stuck, jnp.inf, ngradtot_per_chain / jnp.maximum(ess, 1e-30))
    return np.asarray(ess), np.asarray(grad_per_ess)


def bootstrap_ess_grad_stats(means, sqmeans, par_runs, ngradtot_per_chain,
                              t_sample, B=200, seed=0):
    """Returns (i) the direct point estimates of ESS / grad-per-ESS
    statistics, computed once on all `par_runs` chains, and (ii) the
    bootstrap means + standard deviations across `B` chain-resamples
    with replacement.

    Naming convention (each metric appears under THREE keys):

      <metric>             : DIRECT POINT ESTIMATE (all chains, no bootstrap).
                              This is the headline value to use in tables/figures.
      <metric>_bootmean    : Bootstrap MEAN across the B resamples.
                              Differs from the point estimate by a small
                              Jensen-inequality bias because ESS is a
                              non-linear function of the chain-level moments.
                              Useful for diagnostics; NOT the headline value.
      <metric>_sd          : Bootstrap STANDARD DEVIATION across resamples.
                              Use as the SE bar for the point estimate.

    Metrics:
      grad_per_ess_avg   (mean over dims of g/ess)
      grad_per_ess_max   (max over dims, i.e. worst-mixing direction)
      ess_avg_per_sec    (mean over dims of per-chain ess) / wall_time
      ess_min_per_sec    (min over dims of per-chain ess) / wall_time

    The direct ESS estimator is the standard i.i.d.-cross-chain formula
        ESS_j = (V_within_j + V_between_j) / V_between_j,
    with V_within = E_chain[Var_within] and V_between = Var_chain[E_within].
    """
    from jax import random
    means = jnp.asarray(means)
    sqmeans = jnp.asarray(sqmeans)

    # ---- Direct point estimates (all chains, single computation) ----
    within_pt  = jnp.maximum(sqmeans - means ** 2, 0.0).mean(axis=0)
    between_pt = jnp.var(means, axis=0)
    stuck_pt   = _stuck_within_var_mask(within_pt, between_pt, sqmeans=sqmeans)
    ess_pt     = jnp.where(
        stuck_pt, 0.0,
        (within_pt + between_pt) / jnp.maximum(between_pt, 1e-30))
    gpe_pt     = jnp.where(stuck_pt, jnp.inf,
                           ngradtot_per_chain / jnp.maximum(ess_pt, 1e-30))

    # ---- Bootstrap (means and SDs over B resamples) ----
    keys = random.split(random.key(seed), B)

    def one_bootstrap(key):
        bind = jnp.floor(random.uniform(key, [par_runs]) * par_runs).astype(jnp.int32)
        m  = means[bind, ]
        sm = sqmeans[bind, ]
        within  = jnp.maximum(sm - m ** 2, 0.0).mean(axis=0)
        between = jnp.var(m, axis=0)
        stuck   = _stuck_within_var_mask(within, between, sqmeans=sm)
        ess = jnp.where(stuck, 0.0,
                        (within + between) / jnp.maximum(between, 1e-30))
        gpe = jnp.where(stuck, jnp.inf,
                        ngradtot_per_chain / jnp.maximum(ess, 1e-30))
        return ess.mean(), ess.min(), gpe.mean(), gpe.max()

    ess_avgs, ess_mins, gpe_avgs, gpe_maxs = jax.vmap(one_bootstrap)(keys)

    # NOTE on naming. After bench files apply the standard
    # `fields.update({f"boot_{k}": v for k, v in boot.items()})` step,
    # the NPZ ends up with three distinct fields per metric:
    #   <metric>             : direct point estimate (saved elsewhere by
    #                          the bench from `process_ess` -- e.g.
    #                          `fields["grad_per_ess_max"]`).
    #   boot_<metric>        : bootstrap mean across B resamples (this
    #                          dict's first block; `boot_` prefix added
    #                          automatically by the bench-file update).
    #   boot_<metric>_sd     : bootstrap standard deviation.
    # Tables and figures should read `<metric>` (direct point) for the
    # central value and `boot_<metric>_sd` for the SE bar; the
    # `boot_<metric>` (bootstrap mean) is kept for diagnostics only.
    return {
        # First block: bootstrap means. Get `boot_` prefix in the bench update.
        'grad_per_ess_avg':  float(jnp.mean(gpe_avgs)),
        'grad_per_ess_max':  float(jnp.mean(gpe_maxs)),
        'ess_avg_per_sec':   float(jnp.mean(ess_avgs) / t_sample),
        'ess_min_per_sec':   float(jnp.mean(ess_mins) / t_sample),
        # Second block: bootstrap standard deviations. Become `boot_<m>_sd`.
        'grad_per_ess_avg_sd': float(jnp.std(gpe_avgs)),
        'grad_per_ess_max_sd': float(jnp.std(gpe_maxs)),
        'ess_avg_per_sec_sd':  float(jnp.std(ess_avgs) / t_sample),
        'ess_min_per_sec_sd':  float(jnp.std(ess_mins) / t_sample),
    }


def save_npz(path, per_model):
    """Flatten {model_name: {field: value}} into a single .npz.

    Each (model, field) becomes one entry named `f"{model}__{field}"`.
    Scalars are stored as 0-d arrays; arrays as-is. Strings become numpy
    unicode arrays so they round-trip cleanly.
    """
    flat = {}
    for name, fields in per_model.items():
        for f, v in fields.items():
            key = f"{name}__{f}"
            if isinstance(v, str):
                flat[key] = np.asarray(v)
            else:
                flat[key] = np.asarray(v)
    np.savez(path, **flat)


def load_npz(path):
    """Inverse of save_npz: returns {model_name: {field: array}}."""
    data = np.load(path, allow_pickle=False)
    out = {}
    for k in data.files:
        if "__" not in k:
            continue
        name, field = k.rsplit("__", 1)
        out.setdefault(name, {})[field] = data[k]
    return out
