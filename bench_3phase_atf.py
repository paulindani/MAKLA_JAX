"""Simplified adaptive-then-fixed MAKLA bench.

Pipeline per model:
  1. ADAPTATION (single chain group, 1-system, in Hessian-preconditioned Y coords):
       * Run diffusion-time ADAPT_TIME (default 2000) at step size h, i.e.
         ceil(ADAPT_TIME / h) MAKLA steps with rolling-cov adaptation.
       * Soft (partial) resets at diffusion times 0, 200, 400, 600, 800
         (configurable via RESET_TIMES). After the last reset (time 800)
         the chain runs from 800 -> ADAPT_TIME with NO further resets;
         acceptance over this final segment is the h-acceptance criterion.
       * If acc_check < 1 - h/16, decrease h by H_DECREASE_FACTOR (default
         0.8) and retry. No bisection — pure geometric decrease, like the
         simplified bench_makla.py adapt_h.
       * The rolling cov C at time ADAPT_TIME is the FINAL preconditioner.
  2. BURNIN: fixed h, fixed C, no further adaptation.
       * BURNIN_TIME diffusion time = ceil(BURNIN_TIME / h) MAKLA steps.
  3. SAMPLE: fixed h, fixed C, accumulate per-chain (means, sqmeans) for
       process_ess + classical Gelman-Rubin R-hat.
       * SAMPLE_TIME diffusion time = ceil(SAMPLE_TIME / h) MAKLA steps.

Notable simplifications vs the previous 3-phase version:
  * Single chain group (num_systems=1) — dropped the 1-sys / 2-sys split.
  * Single adaptation stage — no Chain A refinement, no second h-bisection.
  * Geometric h decrease (factor 0.8) — no bisection.
  * Diffusion-time semantics throughout — chain length scales as ceil(T/h).
  * Classical Gelman-Rubin R-hat (BDA3 form), not Vehtari.
  * No step-size adaptation during burnin / sampling — h and C are frozen
    after the adaptation phase.
"""

import os
import time

# XLA device count is set in bench_common.py via the BENCH_N_DEVICES env var.
from bench_common import (
    fmt_metric, block, bootstrap_ess_grad_stats, compute_rhat, constrained_dim,
    flatten_constrained, get_chain_mesh, get_model_names, hessian_precondition,
    load_model, make_rescaled, process_ess, pso_trust_ncg_map, save_npz,
    shard_chain_axis, time_call,
)

import jax
# Precision is set by bench_common via `BENCH_USE_X64`; do not override here.

import jax.numpy as jnp
import numpy as np
from jax import random

from source.Samplers import (
    init_adaptive_makla, adaptive_makla_jaxrun, finalize_preconditioner,
    init_makla, makla_jaxrun,
)
from source.Samplers.JaxCodes._bab_core import INTEGRATORS, DEFAULT_INTEGRATOR


# -----------------------------------------------------------------------------
# Hyperparameters (all env-overridable)
# -----------------------------------------------------------------------------
# Adaptation
# Default 2000 diffusion-time of adaptation, with soft resets every 200 units
# from time 200 through 1000 (= 5 reset events at times 200, 400, 600, 800,
# 1000), then NO more resets from 1000 → 2000 (a 1000-unit "settling" window
# where the rolling cov can stabilise without further perturbation).
ADAPT_TIME       = float(os.environ.get("BENCH_ADAPT_TIME", 2000))
RESET_TIMES_STR  = os.environ.get("BENCH_RESET_TIMES",
                                   "200,400,600,800,1000")
RESET_TIMES      = [float(x) for x in RESET_TIMES_STR.split(",") if x.strip()]
PARTIAL_RESET_RATE = float(os.environ.get("BENCH_PARTIAL_RESET_RATE", 0.5))

# Inner Hamiltonian-core integrator. Default `'bcss2'` (Blanes-Casas-Sanz-Serna
# 2014, 2-stage HMC ME). `BENCH_INTEGRATOR=verlet|bcss2|bcss3`. Per-step
# gradient cost: 1, 2, 3. The bench scales `ngradtot_per_chain` by the
# integrator's grads/step so g/ESS reflects the true cost.
INTEGRATOR       = os.environ.get("BENCH_INTEGRATOR",               DEFAULT_INTEGRATOR)
if INTEGRATOR not in INTEGRATORS:
    raise ValueError(
        f"BENCH_INTEGRATOR={INTEGRATOR!r} unknown. Choices: {list(INTEGRATORS)}")
GRADS_PER_STEP   = INTEGRATORS[INTEGRATOR]['grads_per_step']

# h-adapt search (geometric decrease, no bisection)
H_START          = float(os.environ.get("BENCH_H_START",            2.4))
H_DECREASE_FACTOR= float(os.environ.get("BENCH_H_DECREASE_FACTOR",  0.8))
H_LO             = float(os.environ.get("BENCH_H_LO",               0.001))
TARGET_FACTOR    = float(os.environ.get("BENCH_TARGET_FACTOR",      16.0))

# Fixed acceptance-rate target. When set, the h-search uses
# `acc >= BENCH_ACC_TARGET` instead of the decay form 1 - h/factor.
# Used by the "fixed-acc" variants in the 21-way orchestrator (e.g. 0.8
# for MAKLA, 0.574 for MALA -- Roberts & Rosenthal 2001 optimal scaling).
_FIXED_ACC_RAW   = os.environ.get("BENCH_ACC_TARGET")
FIXED_ACC        = float(_FIXED_ACC_RAW) if _FIXED_ACC_RAW is not None else None

# Refine target_factor — independently env-controlled. Default 16.
# Set this to make the refine-phase target match the (potentially stricter)
# adapt-phase target, e.g. BENCH_TARGET_FACTOR=32 + BENCH_REFINE_TARGET_FACTOR=32
# enforces `acc >= 1 - h/32` everywhere.
REFINE_TARGET_FACTOR = float(os.environ.get("BENCH_REFINE_TARGET_FACTOR", 16.0))


def _acc_passes(h, acc, target_factor=None):
    """Acceptance criterion: fixed-target if BENCH_ACC_TARGET set, else
    decay 1 - h/target_factor (using TARGET_FACTOR if not given)."""
    if FIXED_ACC is not None:
        return acc >= FIXED_ACC

    tf = target_factor if target_factor is not None else TARGET_FACTOR
    return acc >= 1.0 - h / tf


def _acc_target_show(h, target_factor=None):
    if FIXED_ACC is not None:
        return FIXED_ACC

    tf = target_factor if target_factor is not None else TARGET_FACTOR
    return 1.0 - h / tf


MAX_TRIES        = int(  os.environ.get("BENCH_MAX_TRIES",          30))

# Burnin / sampling (diffusion times — actual step counts = ceil(T / h))
BURNIN_TIME      = float(os.environ.get("BENCH_BURNIN_TIME",        5000))
SAMPLE_TIME      = float(os.environ.get("BENCH_SAMPLE_TIME",       30000))

# Chain counts
# Adaptation: 20 chains is enough for the rolling-cov estimator. For the
# 2-system variant (NUM_SYSTEMS=2), this gets split into 2 ensembles of 10
# chains each; per-system rolling covs converge over time despite single
# snapshots being rank-deficient.
# Sampling: 140 chains spread across 14 devices (10/device), matching the
# bench_logp_grad_speed configuration.
# Refinement: small chain count for fast acc-trial loops. The chosen value
# must divide one of the available device counts (we build a sub-mesh of
# size N_CHAINS_REFINE for this — works for any value 1..14 inclusive).
N_CHAINS_ADAPT   = int(os.environ.get("BENCH_N_CHAINS_ADAPT",       20))
# Default chain count for sample/refine phases. `BENCH_PAR_RUNS` is the
# unified env-var name across bench_makla / bench_mala / bench_nuts /
# bench_3phase_atf*; the more-specific `BENCH_N_CHAINS_SAMPLE` and
# `BENCH_N_CHAINS_REFINE` still override it if explicitly set.
_PAR_RUNS_DEFAULT = int(os.environ.get("BENCH_PAR_RUNS", 140))
N_CHAINS_SAMPLE  = int(os.environ.get("BENCH_N_CHAINS_SAMPLE",  _PAR_RUNS_DEFAULT))
N_CHAINS_REFINE  = int(os.environ.get("BENCH_N_CHAINS_REFINE",  _PAR_RUNS_DEFAULT))
# 1 = self-referential adaptive MAKLA (cov of own ensemble drives own dynamics)
# 2 = coupled adaptive MAKLA (each system's chain uses other system's cov;
#     unbiased but per-system snapshot has fewer chains).
NUM_SYSTEMS      = int(os.environ.get("BENCH_NUM_SYSTEMS",          1))

# Static-Hessian preconditioning: 'hess' (default) computes Σ̂ = -inv(H@MAP)
# and rescales the lp via Y = X @ inv_dim_tf so the chain runs in
# (approximately) isotropic coords. 'none' uses identity rescaling (the
# chain runs directly in original X coordinates), which is the right
# setting for testing whether the in-sampler chain-history covariance
# alone is sufficient on a target.
PRECOND          = os.environ.get("BENCH_PRECOND",                  "hess")
if PRECOND not in ("hess", "none"):
    raise ValueError(f"BENCH_PRECOND must be 'hess' or 'none', got {PRECOND!r}")

# Other
GAM              = float(os.environ.get("BENCH_GAM",                0.1))
INIT_NOISE       = float(os.environ.get("BENCH_INIT_NOISE",         1.0))
EPS_REG          = float(os.environ.get("BENCH_EPS",                1e-6))
BOOTSTRAP_B      = int(  os.environ.get("BENCH_BOOTSTRAP_B",        200))
BOOTSTRAP_SEED   = int(  os.environ.get("BENCH_BOOTSTRAP_SEED",     0))
# Initial scale of the rolling cov estimate (in Y-space): C_init * Identity.
# C_init=1.0 corresponds to "trust the Hessian Laplace prior" (since Y-space
# is Hessian-preconditioned, Y-cov ≈ I means X-cov ≈ H^{-1}). Smaller values
# (e.g. 0.1) shrink the initial preconditioner so the chain takes smaller
# steps until the rolling cov updates.
C_INIT           = float(os.environ.get("BENCH_C_INIT",             1.0))

# I/O
SKIP_ODE    = int(os.environ.get("BENCH_SKIP_ODE", 0))
LIMIT       = int(os.environ.get("BENCH_LIMIT", 0))
ONLY_MODELS = os.environ.get("BENCH_ONLY", "")
NPZ_PATH    = os.environ.get("BENCH_NPZ", "bench_3phase_atf.npz")


# -----------------------------------------------------------------------------
# Sharded sampler infra (mirrors bench_makla.py)
# -----------------------------------------------------------------------------
_MESH = get_chain_mesh()
_N_SHARDS = _MESH.devices.size
if N_CHAINS_SAMPLE % _N_SHARDS != 0:
    divisors = [d for d in range(1, _N_SHARDS + 1) if N_CHAINS_SAMPLE % d == 0]
    _N_SHARDS = max(divisors)
    _MESH = get_chain_mesh(_N_SHARDS)
_PAR_PER_SHARD = N_CHAINS_SAMPLE // _N_SHARDS

print(f"[bench_3phase_atf] devices={len(jax.devices())}  shards={_N_SHARDS}  "
      f"par_per_shard={_PAR_PER_SHARD}\n"
      f"  ADAPT_TIME={ADAPT_TIME}  RESET_TIMES={RESET_TIMES}  PRR={PARTIAL_RESET_RATE}\n"
      f"  NUM_SYSTEMS={NUM_SYSTEMS}\n"
      f"  H_START={H_START}  H_DECREASE_FACTOR={H_DECREASE_FACTOR}  TARGET={TARGET_FACTOR}\n"
      f"  BURNIN_TIME={BURNIN_TIME}  SAMPLE_TIME={SAMPLE_TIME}\n"
      f"  N_CHAINS_ADAPT={N_CHAINS_ADAPT}  N_CHAINS_SAMPLE={N_CHAINS_SAMPLE}\n"
      f"  GAM={GAM}  INIT_NOISE={INIT_NOISE}  EPS={EPS_REG}  C_INIT={C_INIT}")


def _steps_for_time(diffusion_time, h):
    """Convert diffusion time -> integer MAKLA step count: ceil(T / h)."""
    return max(1, int(np.ceil(float(diffusion_time) / float(h))))


def _apply_partial_reset(state, prr):
    """Apply a partial-reset to the iter counter ONLY (matches the kernel's
    new behavior — see `adaptive_makla_jax.py`):

        C       unchanged
        counter <- prr * counter  (e.g. halved when prr=0.5)

    Effect: the cov estimate is preserved, but the next Robbins-Monro update
    gets γ = 1/(prr·counter + 1) ≈ (1/prr) × the old γ — so future ensemble
    cov observations get weighted more heavily. This lets the cov adapt to
    new chain behavior without losing the past estimate.

    With prr=0.5: counter halves on reset (γ doubles next step).
    With prr=0:   counter zeroes (γ=1 next step → first observation fully
                  replaces C, then uniform Robbins-Monro from there).
    With prr=1:   no-op.
    """
    new_iter = max(1, int(round(prr * float(state['iter']))))
    return {**state, 'iter': new_iter}




def build_sample_state(lp_scalar, beta_init, h, test_fn, test_dim, mesh, rng_key,
                        C=None):
    """Build a base-MAKLA state (init_makla) for the sample phase.

    `lp_scalar` is the scalar log-density (so init_makla derives
    per-chain `lpost = -lp_scalar`, `grad_lpost`, fused `value_and_grad`).
    The mesh-sharded JIT runners are compiled here once and stashed in
    state for `makla_jaxrun` to reuse.

    `C` is the preconditioner factor passed to `init_makla`:
      * `C=None` (or identity-shaped): integrator runs without per-step
        `vn @ C.T` matmuls; any rescaling must be absorbed into `lp_scalar`
        (z-coords form, slower because of autodiff chain rule).
      * `C=<dense d×d factor>`: integrator does explicit `vn @ C.T` and
        `g @ C` matmuls (cached symmetric Riemannian form, faster). Pass
        raw `lp_scalar = -nlp(x)` and let MAKLA's kernel apply C.
    """
    vlp  = jax.jit(jax.vmap(lp_scalar))
    vgr  = jax.jit(jax.vmap(jax.grad(lp_scalar)))
    return init_makla(
        rng_key, vlp, vgr, beta_init,
        h=h, lr_accept_ratio=0.75, alpha=GAM,
        e=1e-4, C=C,
        mesh=mesh, logdensity_fn=lp_scalar,
        test_fn=test_fn, test_dim=test_dim,
        integrator=INTEGRATOR,
    )


# -----------------------------------------------------------------------------
# Adaptation: one h trial
# -----------------------------------------------------------------------------

def run_adaptation_at_h(adapt_state_ctor, h, partial_reset_rate):
    """Run ONE adaptation pass at step size `h` and return
    (state_after, acc_check, t_total).

    Two sequential jaxrun calls (kernel-side rolling cov is the preconditioner):

      Call 1   (0 -> LAST_RESET_TIME, e.g. 0 -> 800):
        Resets active. Kernel fires partial resets at iters RESET_CACHE,
        2·RESET_CACHE, ... while progress < 1.0 (iter=0 reset skipped — it
        was a no-op since cov hasn't formed). Each reset only halves the
        counter; C is preserved (so the cov estimate keeps its information,
        and γ doubles to allow faster re-adaptation in the new regime).

      [manual partial reset]
        Materialises the "reset at LAST_RESET_TIME" event (the kernel's
        strict `<` skips it). Halves counter; C unchanged.

      Call 2   (LAST_RESET_TIME -> ADAPT_TIME, e.g. 800 -> 2000):
        No in-loop resets. Chain mixes uninterrupted; the kernel's
        rolling cov continues to refine via Robbins-Monro updates.
        acc_check = running acceptance over this call (h-criterion).

    The final preconditioner for sampling is taken from the kernel's
    rolling cov estimate at the end of Call 2 (via `finalize_preconditioner`,
    which returns chol(C_avg + e·I) where C_avg = C_dict[0] for 1-sys,
    or 0.5*(C_dict[0] + C_dict[1]) for 2-sys).
    """
    last_reset_time = max(RESET_TIMES) if RESET_TIMES else 0.0
    reset_intervals = [t for t in RESET_TIMES if t > 0]
    reset_interval  = reset_intervals[0] if reset_intervals else last_reset_time

    n_steps_pre  = _steps_for_time(last_reset_time, h)
    n_steps_post = _steps_for_time(ADAPT_TIME - last_reset_time, h)
    reset_cache_steps = max(1, _steps_for_time(reset_interval, h))

    state = adapt_state_ctor(h, reset_cache_steps)

    t0 = time.perf_counter()
    # ---- Call 1: 0 -> LAST_RESET_TIME, resets active ----
    state = {**state, 'stop_reset_cache': 1.0}
    state, _, _, _ = adaptive_makla_jaxrun(state, num_iters=n_steps_pre, is_burnin=True)
    block(state['beta'])

    # Manual partial reset for the time-LAST_RESET_TIME event (kernel skips
    # it because of its strict `<` condition). Halves counter; C unchanged.
    state = _apply_partial_reset(state, partial_reset_rate)

    # ---- Call 2: LAST_RESET_TIME -> ADAPT_TIME, no resets ----
    # Chain runs uninterrupted; the kernel's rolling cov keeps updating.
    # acc_check from this call is the h-acceptance criterion.
    state = {**state, 'stop_reset_cache': 0.0}
    state, _, _, acc_check = adaptive_makla_jaxrun(state, num_iters=n_steps_post, is_burnin=True)
    block(state['beta'])

    t_total = time.perf_counter() - t0
    return state, float(acc_check), t_total


REFINE_BURNIN_TIME = float(os.environ.get("BENCH_REFINE_BURNIN_TIME", 200.0))
REFINE_TRIAL_TIME  = float(os.environ.get("BENCH_REFINE_TRIAL_TIME",  400.0))


def refine_h_at_fixed_C(state_R, h_init,
                         h_decrease_factor=0.8,
                         target_factor=16.0, max_tries=10):
    """Find the LARGEST h on the geometric ladder {…, h_init·0.8², h_init·0.8,
    h_init, h_init/0.8, h_init/0.8², …} such that

        acc(h)        ≥ 1 - h / target_factor              (passes), AND
        acc(h / 0.8)  <  1 - (h / 0.8) / target_factor     (one step up FAILS).

    The original adaptation `adapt_h_geometric` may have settled on a smaller-
    than-necessary h because the cov estimate was changing during the search.
    With the cov now FROZEN (chol_C absorbed into the coord transform), we
    can usually go LARGER. Equally, if the frozen cov leaves us slightly
    over-stepping, we can go smaller.

    Strategy:
      1. Initialise N_CHAINS_REFINE chains from MAP + N(0, I) (the caller
         provides this via `state_R`, which is an init_makla state on the
         refine sub-mesh); burn in for REFINE_BURNIN_TIME diffusion-time at
         h_init so the chain is near equilibrium under the frozen
         preconditioner.
      2. Snapshot post-warmup state.
      3. Trial at h_init for REFINE_TRIAL_TIME diffusion-time.
         - If passes: walk UP the ladder (h ← h / 0.8) until a trial fails.
         - If fails:  walk DOWN the ladder (h ← h · 0.8) until a trial passes.
      4. Return the largest passing h.

    Each trial reuses the same warmed-up snapshot — we don't re-burnin per
    trial. This is fine because chains are already near equilibrium under
    chol_C and small h-changes don't materially perturb the chain state.

    Returns (h_refined, n_trials, t_total, last_acc).
    """
    h_inv = 1.0 / h_decrease_factor
    n_burnin = _steps_for_time(REFINE_BURNIN_TIME, h_init)

    # Burnin so trial chains start near equilibrium under chol_C. `state_R`
    # is unchanged; `warm_state` carries the post-burnin chain.
    t0 = time.perf_counter()
    warm_state, _, _, _ = makla_jaxrun({**state_R, 'h': h_init}, n_burnin, is_burnin=True)

    def trial(h):
        n = _steps_for_time(REFINE_TRIAL_TIME, h)
        out, _ = time_call(makla_jaxrun, {**warm_state, 'h': h}, n)
        _, _, _, mean_acc = out
        return float(jnp.mean(mean_acc))

    def show(h, acc, feasible, prefix=""):
        target = _acc_target_show(h, target_factor)
        print(f"    [refine{prefix}] h={h:.4f}  acc={acc:.3f}  target={target:.3f}  "
              f"({'ACCEPT' if feasible else 'too big'})", flush=True)

    n_trials = 1
    h = h_init
    acc = trial(h)
    feasible = _acc_passes(h, acc, target_factor)
    show(h, acc, feasible)

    if feasible:
        # Walk UP until a step fails — return the LAST passing h.
        last_pass_h, last_pass_acc = h, acc
        while n_trials < max_tries:
            h_try = h * h_inv
            acc_try = trial(h_try)
            n_trials += 1
            feasible_try = _acc_passes(h_try, acc_try, target_factor)
            show(h_try, acc_try, feasible_try, " ↑")
            if feasible_try:
                last_pass_h, last_pass_acc = h_try, acc_try
                h = h_try
            else:
                break
        h, acc = last_pass_h, last_pass_acc
    else:
        # Walk DOWN until passing.
        while n_trials < max_tries:
            h *= h_decrease_factor
            acc = trial(h)
            n_trials += 1
            feasible = _acc_passes(h, acc, target_factor)
            show(h, acc, feasible, " ↓")
            if feasible:
                break

    t_total = time.perf_counter() - t0
    return h, n_trials, t_total, acc


def adapt_h_geometric(adapt_state_ctor):
    """Search for an h that satisfies acc_check >= 1 - h / TARGET_FACTOR via
    pure geometric decrease (no bisection). Mirrors bench_makla.adapt_h.

    Strategy:
      h = H_START
      while acc(h) < 1 - h / TARGET_FACTOR:
          h *= H_DECREASE_FACTOR
      return h, state_at_h
    """
    h = H_START
    n_trials = 0
    t_total  = 0.0
    last_state = None
    last_acc   = float('nan')

    while n_trials < MAX_TRIES and h >= H_LO:
        state, acc, dt = run_adaptation_at_h(adapt_state_ctor, h, PARTIAL_RESET_RATE)
        t_total += dt
        n_trials += 1
        target = _acc_target_show(h)
        feasible = acc >= target
        print(f"    [adapt] h={h:.4f}  acc_check={acc:.3f}  target={target:.3f}  "
              f"({'ACCEPT' if feasible else 'too big'})", flush=True)
        last_state, last_acc = state, acc
        if feasible:
            return h, state, n_trials, t_total, acc
        h *= H_DECREASE_FACTOR

    # Did not converge. Fall back to last attempt.
    return h / H_DECREASE_FACTOR, last_state, n_trials, t_total, last_acc


# -----------------------------------------------------------------------------
# Main per-model run
# -----------------------------------------------------------------------------

def run_one(name):
    print(f"\n=== {name} ===", flush=True)
    fields = {}
    try:
        # --- Model + MAP + Hessian ---
        t0 = time.perf_counter()
        module, d, jit_nlp, grad_nlp, hess_nlp = load_model(name)
        x0, map_fun = pso_trust_ncg_map(d, jit_nlp, grad_nlp, hess_nlp)
        block(x0)
        fields["d"]       = d
        fields["t_map"]   = time.perf_counter() - t0
        fields["map_fun"] = map_fun

        t0 = time.perf_counter()
        eye_d = jnp.eye(d)
        if PRECOND == "hess":
            dim_tf, inv_dim_tf = hessian_precondition(x0, hess_nlp)
        else:
            # PRECOND == 'none' -- run in original X coordinates.
            # The in-sampler chain-history covariance is the only
            # preconditioner; the Hessian-at-MAP is not used.
            dim_tf, inv_dim_tf = eye_d, eye_d
        block(dim_tf); block(inv_dim_tf)
        rescaled_nlp, rescaled_grad = make_rescaled(jit_nlp, dim_tf, d)
        fields["t_hess"] = time.perf_counter() - t0
        fields["precond"] = PRECOND

        # --- Y-coord helpers (adaptation runs in Hessian-preconditioned coords) ---
        def lp_Y(y): return -rescaled_nlp(y)
        vlp_Y  = jax.jit(jax.vmap(lp_Y))
        vgrad_Y = jax.jit(jax.vmap(jax.grad(lp_Y)))

        # --- Adaptation init ---
        y0 = (x0.reshape([1, d]) @ inv_dim_tf).reshape([d,])
        # Seed sweep: BENCH_SEED env var overrides the default 7919. Useful for
        # diagnosing whether per-model regressions are RNG-luck artefacts vs
        # structural algorithm issues.
        master_key = random.key(int(os.environ.get("BENCH_SEED", 7919)))
        adapt_key, sample_key, burnin_key = random.split(master_key, 3)

        ystart_adapt = (y0.reshape([1, d])
                        + random.normal(adapt_key, shape=[N_CHAINS_ADAPT, d]) * INIT_NOISE)

        # `adapt_state_ctor(h, reset_cache_steps)` — fresh state per h trial.
        #
        # Counter init: HALF the first restart interval, in DIFFUSION TIME
        # (default RESET_TIMES start at 200, so init_counter_time = 100).
        # The counter sets the Robbins-Monro decay schedule
        # `γ_t = 1/(counter_t + 1)`, so a larger init counter places more
        # "imaginary prior observations" on the initial identity cov before
        # chain-derived cov dominates. The "half-the-first-restart" rule
        # gives the rolling cov roughly the time between restarts (200 dt)
        # to reach an effective sample size comparable to its imaginary
        # prior — empirically a sweet spot across the panel that
        # outperforms the previous `ceil(100·d/N)` formula on
        # non-Gaussian models like banana while not regressing elsewhere.
        # Override via `BENCH_INIT_COUNTER_TIME` env var (in diffusion-time
        # units).
        _ic_raw = os.environ.get("BENCH_INIT_COUNTER_TIME")
        if _ic_raw is not None:
            init_counter_time = float(_ic_raw)
        else:
            _pos_resets = [t for t in RESET_TIMES if t > 0]
            _first_reset = min(_pos_resets) if _pos_resets else 200.0
            init_counter_time = float(_first_reset) / 2.0
        def adapt_state_ctor(h, reset_cache_steps):
            state = init_adaptive_makla(
                adapt_key, vlp_Y, vgrad_Y, ystart_adapt,
                h=h, lr_accept_ratio=0.75, alpha=GAM,
                leapfrog_steps=1, e=EPS_REG,
                num_systems=NUM_SYSTEMS,
                reset_cache=reset_cache_steps,
                stop_reset_cache=1.0,
                partial_reset_rate=PARTIAL_RESET_RATE,
                C_init=C_INIT,
                logdensity_fn=lp_Y,
                integrator=INTEGRATOR,
            )
            # Override default counter (=1 in init_adaptive_makla).
            init_counter = _steps_for_time(init_counter_time, h)   # ceil(time / h)
            return {**state, 'iter': init_counter}

        # --- Geometric h-adapt ---
        t0 = time.perf_counter()
        h_final, adapt_state, n_tries, t_adapt, acc_check = adapt_h_geometric(adapt_state_ctor)
        fields["chosen_h"]    = h_final
        fields["adapt_tries"] = n_tries
        fields["t_adapt"]     = t_adapt
        fields["adapt_acc"]   = acc_check

        # --- Final preconditioner from the kernel's rolling cov ---
        # `finalize_preconditioner` returns chol(C_avg + e·I) where:
        #   * 1-sys: C_avg = state['C_dict'][0]
        #   * 2-sys: C_avg = 0.5 * (state['C_dict'][0] + state['C_dict'][1])
        chol_C_Y, C_Y = finalize_preconditioner(adapt_state)
        block(chol_C_Y)
        # --- Diagnostics: dump the C estimator(s) so we can compare runs ---
        fields["C_Y"] = np.asarray(C_Y)
        fields["C_dict_0"] = np.asarray(adapt_state['C_dict'][0])
        if NUM_SYSTEMS == 2:
            fields["C_dict_1"] = np.asarray(adapt_state['C_dict'][1])
        fields["adapt_iter_final"] = int(adapt_state['iter'])

        # --- Fuse Hessian + adapt-cov preconditioners into a SYMMETRIC factor.
        # The implied posterior covariance in X-coords (under chains with
        # identity-cov noise + this preconditioner) is
        #     Σ_X = dim_tf · (C_Y + e·I_Y) · dim_tf
        # where the `+ e·I_Y` regularization is applied in Y-coords (matching
        # the OLD `chol(C_Y + e·I_Y)` form) — NOT in X-coords. This matters
        # for ill-conditioned models like kilpisjarvi where dim_tf has very
        # different eigenvalues in different directions: regularizing in
        # X-coords (`Σ_X + e·I_X`) over-inflates M_X's smallest eigenvalue
        # by ~1/dim_tf_min² in that direction, causing the chain to take
        # too-large steps in high-Hessian-curvature directions and reject.
        #
        # We compute M_X = sym_sqrt(Σ_X) via eigh:
        #     M_X · M_X = Σ_X,   M_X = M_X^T.
        # M_X is then passed as the C argument to the cached symmetric
        # Riemannian sample kernel (chains live in original X-coords, the
        # integrator does explicit `vn @ M_X.T` and `g @ M_X` matmuls).
        C_Y_reg = C_Y + adapt_state['e'] * eye_d                           # Y-space regularization
        Sigma_X = dim_tf @ C_Y_reg @ dim_tf                                 # (d, d)
        eigval_X, eigvec_X = jnp.linalg.eigh(Sigma_X)
        sqrt_eig_X = jnp.sqrt(jnp.abs(eigval_X))
        M_X = (eigvec_X * sqrt_eig_X) @ eigvec_X.T                          # symmetric
        block(M_X)
        fields["Sigma_X"] = np.asarray(Sigma_X)

        # --- Sample-phase test fn: x_unc -> constrained (no rescale).
        con_dim = constrained_dim(module)
        @jax.jit
        def test_fn(x_unc):
            return flatten_constrained(module.constrain_params(x_unc))
        fields["constrained_dim"] = con_dim

        # --- Sharded chain init in X-coords -----------------------------
        # Same bootstrap-resample-from-adapt-positions strategy as before,
        # but mapped to X-coords (= adapt-Y multiplied by dim_tf).
        adapt_beta_Y = jnp.asarray(adapt_state['beta'])               # (N_ADAPT, d)
        adapt_beta_X = adapt_beta_Y @ dim_tf                          # (N_ADAPT, d)
        n_adapt = adapt_beta_X.shape[0]

        sample_idx_key, refine_init_key, refine_burnin_keys = random.split(
            random.fold_in(burnin_key, 1), 3)
        idx_B = random.randint(sample_idx_key, shape=[N_CHAINS_SAMPLE],
                                minval=0, maxval=n_adapt)
        xstart_B = adapt_beta_X[idx_B]                                # (N_SAMPLE, d)
        xstart_B = shard_chain_axis(xstart_B, _MESH)

        refine_n_devices = min(N_CHAINS_REFINE, len(jax.devices()))
        _MESH_REFINE = get_chain_mesh(refine_n_devices)
        idx_R = random.randint(refine_init_key, shape=[N_CHAINS_REFINE],
                                minval=0, maxval=n_adapt)
        xstart_R = adapt_beta_X[idx_R]                                # (N_REFINE, d)
        xstart_R = shard_chain_axis(xstart_R, _MESH_REFINE)

        # Diagnostics: spread of adapt-final positions in *standardized* X-coords
        # (subtract mean, multiply by M_X^{-1}). If the preconditioner matches
        # the actual posterior cov, deviations should be O(sqrt(d)) per chain.
        _adapt_X_mean = adapt_beta_X.mean(axis=0, keepdims=True)
        # Solve M_X · z = (X - mean)^T for z = M_X^{-1} (X - mean)^T;
        # batched over chains via the trailing axis of (X-mean).T.
        _adapt_Z_check = jnp.linalg.solve(M_X, (adapt_beta_X - _adapt_X_mean).T).T
        _adapt_Z_dev = jnp.linalg.norm(_adapt_Z_check, axis=-1)
        fields["adapt_final_Z_dev_mean"] = float(_adapt_Z_dev.mean())
        fields["adapt_final_Z_dev_max"]  = float(_adapt_Z_dev.max())

        # --- Build base-MAKLA states with cached symmetric Riemannian form.
        # init_makla receives raw lp_X (no make_rescaled wrapping) plus
        # C=M_X (the symmetric factor). The integrator's per-step
        # `vn @ C.T = vn @ M_X` and `g @ C = g @ M_X` matmuls implement the
        # preconditioning explicitly, with FSAL caching the post-matmul kick.
        def lp_X(x): return -jit_nlp(x)
        state_main = build_sample_state(
            lp_X, xstart_B, h_final, test_fn, con_dim, _MESH, burnin_key,
            C=M_X)
        state_R = build_sample_state(
            lp_X, xstart_R, h_final, test_fn, con_dim, _MESH_REFINE,
            refine_burnin_keys, C=M_X)

        # --- JIT warmup (NOT counted) ---
        # `makla_jaxrun` always uses the same `_run_sample` JIT graph for
        # both burnin (is_burnin=True) and sample, so one warmup call per
        # state suffices. Returned states are discarded -- state_main /
        # state_R are unchanged (each makla_jaxrun call returns a NEW dict).
        _ = makla_jaxrun(state_main, 1, is_burnin=True)
        _ = makla_jaxrun(state_R,    1, is_burnin=True)

        # --- Refine h with the FROZEN preconditioner ---
        # The adaptation phase chose h_final under a CHANGING cov estimate;
        # now that the cov is fixed we typically need a slightly different
        # h. Refine walks up/down the {h_final · 0.8^k} ladder until the
        # LARGEST h with acc(h) >= 1-h/REFINE_TARGET_FACTOR AND
        # acc(h/0.8) < 1-(h/0.8)/REFINE_TARGET_FACTOR.
        # `REFINE_TARGET_FACTOR` is independently env-controlled
        # (BENCH_REFINE_TARGET_FACTOR; default 16) so adapt and refine
        # targets can be decoupled or coupled at any value.
        # Uses N_CHAINS_REFINE chains (= 14 by default, 1/device — fewer
        # than sample's 140, hence faster trials at acceptable SE).
        h_refined, n_refine_tries, t_h_refine, acc_refined = refine_h_at_fixed_C(
            state_R, h_final, target_factor=REFINE_TARGET_FACTOR)
        fields["h_pre_refine"]    = h_final
        fields["h_refined"]       = h_refined
        fields["refine_tries"]    = n_refine_tries
        fields["t_h_refine"]      = t_h_refine
        fields["refine_last_acc"] = acc_refined
        # Use the refined h for the actual burnin + sample.
        h_final = h_refined

        # --- Diffusion-time -> step counts ---
        n_burnin = _steps_for_time(BURNIN_TIME, h_final)
        n_sample = _steps_for_time(SAMPLE_TIME, h_final)
        fields["n_burnin_steps"] = n_burnin
        fields["n_sample_steps"] = n_sample

        # --- Timed burnin (FIXED h, FIXED C) ---
        out, t_burnin = time_call(
            makla_jaxrun, {**state_main, 'h': h_final}, n_burnin, is_burnin=True)
        burnin_state, _, _, _ = out
        fields["t_burnin"] = t_burnin

        # --- Timed sample (FIXED h, FIXED C) ---
        # Pre-warm so the timed call does NOT include JIT compilation. With
        # makla_jaxrun, burnin and sample share the same JIT graph (both go
        # through `_run_sample`), so the timed-burnin call already warmed
        # it. We keep a 10-iter pre-warm for parity with the previous bench
        # (and as belt-and-suspenders against shard_map input-spec hash
        # mismatches between the burnin'd state and the initial state).
        warm_out = makla_jaxrun(burnin_state, 10)
        block(warm_out[1])
        out, t_sample = time_call(makla_jaxrun, burnin_state, n_sample)
        _, means, sqmeans, mean_acc = out
        fields["t_sample"] = t_sample
        fields["mean_acc"]           = float(jnp.mean(mean_acc))
        # `ngradtot_per_chain` reflects the TRUE gradient cost: each integrator
        # step does GRADS_PER_STEP grad evals (1 for Verlet, 2 for BCSS-2,
        # 3 for BCSS-3). This is what process_ess and bootstrap_ess_grad_stats
        # divide by ESS, so g/ESS is apples-to-apples across integrators.
        ngradtot_per_chain = float(n_sample * GRADS_PER_STEP)
        fields["ngradtot_per_chain"] = ngradtot_per_chain
        fields["integrator"]         = INTEGRATOR
        fields["grads_per_step"]     = GRADS_PER_STEP

        # --- ESS + classical R-hat ---
        ess, gpe = process_ess(means, sqmeans, N_CHAINS_SAMPLE, ngradtot_per_chain)
        m_arr  = np.asarray(means)
        sm_arr = np.asarray(sqmeans)
        pooled_mean = m_arr.mean(axis=0)
        pooled_var  = sm_arr.mean(axis=0) - pooled_mean ** 2
        pooled_std  = np.sqrt(np.maximum(pooled_var, 0.0))
        rhat = compute_rhat(m_arr, sm_arr, n_sample)

        fields["mean"]             = pooled_mean.astype(np.float64)
        fields["std"]              = pooled_std.astype(np.float64)
        fields["ess"]              = np.asarray(ess, dtype=np.float64)
        fields["grad_per_ess"]     = np.asarray(gpe, dtype=np.float64)
        fields["ess_min"]          = float(np.min(ess))
        fields["ess_max"]          = float(np.max(ess))
        fields["ess_avg"]          = float(np.mean(ess))
        fields["grad_per_ess_min"] = float(np.min(gpe))
        fields["grad_per_ess_max"] = float(np.max(gpe))
        fields["grad_per_ess_avg"] = float(np.mean(gpe))
        fields["rhat"]             = rhat.astype(np.float64)
        fields["rhat_max"]         = float(np.max(rhat))
        fields["rhat_min"]         = float(np.min(rhat))

        # --- Bootstrap SE estimates for grad/ESS and ESS/sec ---
        boot = bootstrap_ess_grad_stats(
            means, sqmeans, N_CHAINS_SAMPLE, ngradtot_per_chain,
            t_sample=t_sample, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
        fields.update({f"boot_{k}": v for k, v in boot.items()})
        # TOTAL throughput across all chains.
        ess_avg_per_sec_total    = boot['ess_avg_per_sec']    * N_CHAINS_SAMPLE
        ess_avg_per_sec_total_sd = boot['ess_avg_per_sec_sd'] * N_CHAINS_SAMPLE
        ess_min_per_sec_total    = boot['ess_min_per_sec']    * N_CHAINS_SAMPLE
        ess_min_per_sec_total_sd = boot['ess_min_per_sec_sd'] * N_CHAINS_SAMPLE
        fields["boot_ess_avg_per_sec_total"]    = ess_avg_per_sec_total
        fields["boot_ess_avg_per_sec_total_sd"] = ess_avg_per_sec_total_sd
        fields["boot_ess_min_per_sec_total"]    = ess_min_per_sec_total
        fields["boot_ess_min_per_sec_total_sd"] = ess_min_per_sec_total_sd

        print(f"  d={d}  t_map={fields['t_map']:.2f}  t_hess={fields['t_hess']:.2f}  "
              f"t_adapt={t_adapt:.2f}  t_h_refine={fields['t_h_refine']:.2f}  "
              f"t_burnin={t_burnin:.2f}  t_sample={t_sample:.2f}")
        print(f"  h={h_final:.4f}  n_burn/n_samp={n_burnin}/{n_sample}  "
              f"adapt_acc={acc_check:.3f}  sample_acc={fields['mean_acc']:.3f}  "
              f"ess(avg/worst)={fmt_metric(fields['ess_avg'])}/{fmt_metric(fields['ess_min'])}")
        print(f"  g/ess_avg = {fmt_metric(boot['grad_per_ess_avg'])} ± {fmt_metric(boot['grad_per_ess_avg_sd'])}     "
              f"g/ess_worst = {fmt_metric(boot['grad_per_ess_max'])} ± {fmt_metric(boot['grad_per_ess_max_sd'])}")
        print(f"  ess_avg/sec (total) = {fmt_metric(ess_avg_per_sec_total)} ± {fmt_metric(ess_avg_per_sec_total_sd)}     "
              f"ess_worst/sec (total) = {fmt_metric(ess_min_per_sec_total)} ± {fmt_metric(ess_min_per_sec_total_sd)}")
        print(f"  R-hat(min/max)={fields['rhat_min']:.4f}/{fields['rhat_max']:.4f}")
    except Exception as e:
        print(f"  FAILED: {repr(e)[:200]}")
        import traceback; traceback.print_exc()
        fields["error"] = repr(e)[:300]
    return fields


def main():
    per_model = {}
    n_ok = 0
    names = get_model_names()
    if SKIP_ODE:
        before = len(names)
        names = [n for n in names if "hudson" not in n and "one_comp" not in n]
        print(f"[bench_3phase_atf] SKIP_ODE -> {before}->{len(names)} models")
    if ONLY_MODELS:
        wanted = [s.strip() for s in ONLY_MODELS.split(",") if s.strip()]
        names = [n for n in names if any(w in n for w in wanted)]
        print(f"[bench_3phase_atf] BENCH_ONLY filter -> {len(names)} models")
    if LIMIT > 0:
        names = names[:LIMIT]
        print(f"[bench_3phase_atf] BENCH_LIMIT={LIMIT} -> {len(names)} models")

    for name in names:
        per_model[name] = run_one(name)
        if "error" not in per_model[name]:
            n_ok += 1
        save_npz(NPZ_PATH, per_model)

    print(f"\nDone. {n_ok}/{len(names)} succeeded. NPZ: {NPZ_PATH}")


if __name__ == "__main__":
    main()
