"""Simplified adaptive-then-fixed MALA bench.

Pipeline per model:
  1. ADAPTATION (single chain group, 1-system, in Hessian-preconditioned Y coords):
       * Run diffusion-time ADAPT_TIME (default 2000) at step size h, i.e.
         ceil(ADAPT_TIME / h) MALA steps with rolling-cov adaptation.
       * Soft (partial) resets at diffusion times 0, 200, 400, 600, 800
         (configurable via RESET_TIMES). After the last reset (time 800)
         the chain runs from 800 -> ADAPT_TIME with NO further resets;
         acceptance over this final segment is the h-acceptance criterion.
       * If acc_check < 1 - h/16, decrease h by H_DECREASE_FACTOR (default
         0.8) and retry. No bisection — pure geometric decrease, like the
         simplified bench_makla.py adapt_h.
       * The rolling cov C at time ADAPT_TIME is the FINAL preconditioner.
  2. BURNIN: fixed h, fixed C, no further adaptation.
       * BURNIN_TIME diffusion time = ceil(BURNIN_TIME / h) MALA steps.
  3. SAMPLE: fixed h, fixed C, accumulate per-chain (means, sqmeans) for
       process_ess + classical Gelman-Rubin R-hat.
       * SAMPLE_TIME diffusion time = ceil(SAMPLE_TIME / h) MALA steps.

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
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax import random

from source.Samplers import (
    init_adaptive_mala, adaptive_mala_jaxrun, finalize_preconditioner,
    init_mala, mala_jaxrun,
)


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

# h-adapt search (geometric decrease, no bisection)
H_START          = float(os.environ.get("BENCH_H_START",            0.6))
H_DECREASE_FACTOR= float(os.environ.get("BENCH_H_DECREASE_FACTOR",  0.8))
H_LO             = float(os.environ.get("BENCH_H_LO",               0.001))
TARGET_FACTOR    = float(os.environ.get("BENCH_TARGET_FACTOR",      16.0))

# Fixed acceptance-rate target. When set, the h-search uses
# `acc >= BENCH_ACC_TARGET` instead of the decay form 1 - h/factor.
# Used by the "fixed-acc" variants in the 21-way orchestrator (e.g. 0.8
# for MAKLA, 0.574 for MALA -- Roberts & Rosenthal 2001 optimal scaling).
_FIXED_ACC_RAW   = os.environ.get("BENCH_ACC_TARGET")
FIXED_ACC        = float(_FIXED_ACC_RAW) if _FIXED_ACC_RAW is not None else None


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
# `BENCH_PAR_RUNS` is the unified env-var name across bench_makla /
# bench_mala / bench_nuts / bench_3phase_atf*; the more-specific
# `BENCH_N_CHAINS_SAMPLE` and `BENCH_N_CHAINS_REFINE` still override it
# if explicitly set.
_PAR_RUNS_DEFAULT = int(os.environ.get("BENCH_PAR_RUNS", 140))
N_CHAINS_SAMPLE  = int(os.environ.get("BENCH_N_CHAINS_SAMPLE",  _PAR_RUNS_DEFAULT))
N_CHAINS_REFINE  = int(os.environ.get("BENCH_N_CHAINS_REFINE",  _PAR_RUNS_DEFAULT))
# 1 = self-referential adaptive MALA (cov of own ensemble drives own dynamics)
# 2 = coupled adaptive MALA (each system's chain uses other system's cov;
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
NPZ_PATH    = os.environ.get("BENCH_NPZ", "bench_3phase_atf_mala.npz")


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

print(f"[bench_3phase_atf_mala] devices={len(jax.devices())}  shards={_N_SHARDS}  "
      f"par_per_shard={_PAR_PER_SHARD}\n"
      f"  ADAPT_TIME={ADAPT_TIME}  RESET_TIMES={RESET_TIMES}  PRR={PARTIAL_RESET_RATE}\n"
      f"  NUM_SYSTEMS={NUM_SYSTEMS}\n"
      f"  H_START={H_START}  H_DECREASE_FACTOR={H_DECREASE_FACTOR}  TARGET={TARGET_FACTOR}\n"
      f"  BURNIN_TIME={BURNIN_TIME}  SAMPLE_TIME={SAMPLE_TIME}\n"
      f"  N_CHAINS_ADAPT={N_CHAINS_ADAPT}  N_CHAINS_SAMPLE={N_CHAINS_SAMPLE}\n"
      f"  GAM={GAM}  INIT_NOISE={INIT_NOISE}  EPS={EPS_REG}  C_INIT={C_INIT}")


def _steps_for_time(diffusion_time, h):
    """Convert diffusion time -> integer MALA step count: ceil(T / h)."""
    return max(1, int(np.ceil(float(diffusion_time) / float(h))))


def _apply_partial_reset(state, prr):
    """Apply a partial-reset to the iter counter ONLY (matches the kernel's
    new behavior — see `adaptive_mala_jax.py`):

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




def build_sample_state(lp_scalar, beta_init, h, test_fn, test_dim, mesh, rng_key):
    """Build a base-MALA state (init_mala) for the sample phase.

    `lp_scalar` is the scalar log-density (so init_mala derives
    per-chain `lpost = -lp_scalar`, `grad_lpost`, fused `value_and_grad`).
    The mesh-sharded JIT runners are compiled here once and stashed in
    state for `mala_jaxrun` to reuse. C=None: any cov preconditioner is
    expected to be absorbed into the coordinate transform (so the kernel
    runs the simplest in-loop without per-step `vn @ C.T`).
    """
    vlp  = jax.jit(jax.vmap(lp_scalar))
    vgr  = jax.jit(jax.vmap(jax.grad(lp_scalar)))
    return init_mala(
        rng_key, vlp, vgr, beta_init,
        h=h, lr_accept_ratio=0.75, e=1e-4,
        mesh=mesh, logdensity_fn=lp_scalar,
        test_fn=test_fn, test_dim=test_dim,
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
    state, _, _, _ = adaptive_mala_jaxrun(state, num_iters=n_steps_pre, is_burnin=True)
    block(state['beta'])

    # Manual partial reset for the time-LAST_RESET_TIME event (kernel skips
    # it because of its strict `<` condition). Halves counter; C unchanged.
    state = _apply_partial_reset(state, partial_reset_rate)

    # ---- Call 2: LAST_RESET_TIME -> ADAPT_TIME, no resets ----
    # Chain runs uninterrupted; the kernel's rolling cov keeps updating.
    # acc_check from this call is the h-acceptance criterion.
    state = {**state, 'stop_reset_cache': 0.0}
    state, _, _, acc_check = adaptive_mala_jaxrun(state, num_iters=n_steps_post, is_burnin=True)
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
         provides this via `state_R`, which is an init_mala state on the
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
    warm_state, _, _, _ = mala_jaxrun({**state_R, 'h': h_init}, n_burnin, is_burnin=True)

    def trial(h):
        n = _steps_for_time(REFINE_TRIAL_TIME, h)
        out, _ = time_call(mala_jaxrun, {**warm_state, 'h': h}, n)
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
        if PRECOND == "hess":
            dim_tf, inv_dim_tf = hessian_precondition(x0, hess_nlp)
        else:
            # PRECOND == 'none' -- run in original X coordinates.
            # The in-sampler chain-history covariance is the only
            # preconditioner; the Hessian-at-MAP is not used.
            eye_d = jnp.eye(d)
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
        master_key = random.key(7919)
        adapt_key, sample_key, burnin_key = random.split(master_key, 3)

        ystart_adapt = (y0.reshape([1, d])
                        + random.normal(adapt_key, shape=[N_CHAINS_ADAPT, d]) * INIT_NOISE)

        # `adapt_state_ctor(h, reset_cache_steps)` — fresh state per h trial.
        #
        # Counter init: ceil(100 · d / N) in DIFFUSION TIME, where d is the
        # parameter dimension and N = N_CHAINS_ADAPT. For gp_pois (d=13, N=10)
        # → 130 dt; for one_comp (d=4, N=20) → 20 dt; for 3-param models
        # (d=3, N=20) → 15 dt. Higher d → more imaginary prior observations
        # to dampen the first-snapshot ensemble cov which has rank ≤ N-1
        # and is rank-deficient when N < d. More chains → less warm-up needed.
        init_counter_time = float(np.ceil(100.0 * d / N_CHAINS_ADAPT))
        def adapt_state_ctor(h, reset_cache_steps):
            state = init_adaptive_mala(
                adapt_key, vlp_Y, vgrad_Y, ystart_adapt,
                h=h, lr_accept_ratio=0.75, e=EPS_REG,
                num_systems=NUM_SYSTEMS,
                reset_cache=reset_cache_steps,
                stop_reset_cache=1.0,
                partial_reset_rate=PARTIAL_RESET_RATE,
                C_init=C_INIT,
                logdensity_fn=lp_Y,
            )
            # Override default counter (=1 in init_adaptive_mala).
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

        # --- Absorb chol_C_Y into the coordinate rescaling ---------------
        # Running MALA-with-C in Y coords is mathematically equivalent to
        # running plain MALA (C=None) in Z coords where Z = Y @ inv(chol_C_Y).T,
        # i.e. the chains move in the doubly-rescaled coord system that's
        # both Hessian-preconditioned (Y = X @ inv_dim_tf) AND C-preconditioned
        # (Z = Y @ inv(chol_C_Y).T). Composed: X = Z @ (chol_C_Y.T @ dim_tf).
        #
        # By doing this transform once up-front, the in-kernel `vn @ C.T` and
        # `gr_new @ C` matmuls disappear entirely -- the kernel runs identically
        # to bench_makla's, eliminating ~2-3x per-iter overhead from XLA
        # per-op launch costs at low d.
        dim_tf_combined = chol_C_Y.T @ dim_tf                              # (d, d)
        # Note: rescaled_nlp_Z(z) = jit_nlp(z @ dim_tf_combined). We
        # construct it via the existing `make_rescaled` helper for symmetry
        # with the adapt-phase rescaled_nlp.
        rescaled_nlp_Z, rescaled_grad_Z = make_rescaled(jit_nlp, dim_tf_combined, d)

        # --- Sample-phase test fn (constrained-space stats for ESS / Rhat) ---
        # Now in Z coords: x_unc = z @ dim_tf_combined.
        con_dim = constrained_dim(module)
        @jax.jit
        def test_fn(z):
            x_unc = (z.reshape([1, d]) @ dim_tf_combined).reshape([d,])
            return flatten_constrained(module.constrain_params(x_unc))
        fields["constrained_dim"] = con_dim

        # --- Sharded chain init in Z coords ------------------------------
        # MAP in Z coords: z_MAP = x_MAP @ inv(dim_tf_combined).
        # Equivalently, since y_MAP = x_MAP @ inv_dim_tf and y = z @ chol_C_Y.T,
        # we have z_MAP = inv(chol_C_Y) @ y_MAP (column-vector form).
        # The previous code incorrectly used z_MAP = 0, which only holds when
        # the original MAP happens to sit at the origin. For models with
        # MAP far from origin (e.g. bball HMMs, diamonds) this caused chains
        # to start in low-density regions, REFINE_BURNIN couldn't recover, and
        # refine acceptance collapsed.
        y0 = (x0.reshape([1, d]) @ inv_dim_tf).reshape([d,])
        z0 = jax.scipy.linalg.solve_triangular(chol_C_Y, y0, lower=True)
        zstart_B = (z0.reshape([1, d])
                    + random.normal(sample_key, shape=[N_CHAINS_SAMPLE, d]) * INIT_NOISE)
        zstart_B = shard_chain_axis(zstart_B, _MESH)

        refine_n_devices = min(N_CHAINS_REFINE, len(jax.devices()))
        _MESH_REFINE = get_chain_mesh(refine_n_devices)
        refine_init_key, refine_burnin_keys = random.split(random.fold_in(burnin_key, 1), 2)
        zstart_R = (z0.reshape([1, d])
                    + random.normal(refine_init_key, shape=[N_CHAINS_REFINE, d]) * INIT_NOISE)
        zstart_R = shard_chain_axis(zstart_R, _MESH_REFINE)

        # --- Build base-MALA states (one for the main 140-chain mesh, one
        # for the refine sub-mesh). init_mala compiles the JIT'd
        # shard_map+vmap runners and seeds the per-chain (lpost, kick) caches
        # at the chain init positions. C=None: chol_C_Y is absorbed into
        # the coord transform, so the kernel skips per-step `vn @ C.T`.
        # `test_fn` (Z → constrained X) sizes the running-stat buffers for
        # ESS in constrained space.
        def lp_Z(z): return -rescaled_nlp_Z(z)
        state_main = build_sample_state(
            lp_Z, zstart_B, h_final, test_fn, con_dim, _MESH, burnin_key)
        state_R = build_sample_state(
            lp_Z, zstart_R, h_final, test_fn, con_dim, _MESH_REFINE,
            refine_burnin_keys)

        # --- JIT warmup (NOT counted) ---
        # `mala_jaxrun` always uses the same `_run_sample` JIT graph for
        # both burnin (is_burnin=True) and sample, so one warmup call per
        # state suffices. Returned states are discarded -- state_main /
        # state_R are unchanged (each mala_jaxrun call returns a NEW dict).
        _ = mala_jaxrun(state_main, 1, is_burnin=True)
        _ = mala_jaxrun(state_R,    1, is_burnin=True)

        # --- Refine h with the FROZEN preconditioner ---
        # The adaptation phase chose h_final under a CHANGING cov estimate;
        # now that the cov is fixed we typically need a slightly different
        # h. Refine walks up/down the {h_final · 0.8^k} ladder until the
        # LARGEST h with acc(h) >= 1-h/16 AND acc(h/0.8) < 1-(h/0.8)/16.
        # Uses N_CHAINS_REFINE chains (= 14 by default, 1/device — fewer
        # than sample's 140, hence faster trials at acceptable SE).
        h_refined, n_refine_tries, t_h_refine, acc_refined = refine_h_at_fixed_C(
            state_R, h_final)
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
            mala_jaxrun, {**state_main, 'h': h_final}, n_burnin, is_burnin=True)
        burnin_state, _, _, _ = out
        fields["t_burnin"] = t_burnin

        # --- Timed sample (FIXED h, FIXED C) ---
        # Pre-warm so the timed call does NOT include JIT compilation. With
        # mala_jaxrun, burnin and sample share the same JIT graph (both go
        # through `_run_sample`), so the timed-burnin call already warmed
        # it. We keep a 10-iter pre-warm for parity with the previous bench
        # (and as belt-and-suspenders against shard_map input-spec hash
        # mismatches between the burnin'd state and the initial state).
        warm_out = mala_jaxrun(burnin_state, 10)
        block(warm_out[1])
        out, t_sample = time_call(mala_jaxrun, burnin_state, n_sample)
        _, means, sqmeans, mean_acc = out
        fields["t_sample"] = t_sample
        fields["mean_acc"]           = float(jnp.mean(mean_acc))
        fields["ngradtot_per_chain"] = float(n_sample)

        # --- ESS + classical R-hat ---
        ess, gpe = process_ess(means, sqmeans, N_CHAINS_SAMPLE, n_sample)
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
            means, sqmeans, N_CHAINS_SAMPLE, float(n_sample),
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
        print(f"[bench_3phase_atf_mala] SKIP_ODE -> {before}->{len(names)} models")
    if ONLY_MODELS:
        wanted = [s.strip() for s in ONLY_MODELS.split(",") if s.strip()]
        names = [n for n in names if any(w in n for w in wanted)]
        print(f"[bench_3phase_atf_mala] BENCH_ONLY filter -> {len(names)} models")
    if LIMIT > 0:
        names = names[:LIMIT]
        print(f"[bench_3phase_atf_mala] BENCH_LIMIT={LIMIT} -> {len(names)} models")

    for name in names:
        per_model[name] = run_one(name)
        if "error" not in per_model[name]:
            n_ok += 1
        save_npz(NPZ_PATH, per_model)

    print(f"\nDone. {n_ok}/{len(names)} succeeded. NPZ: {NPZ_PATH}")


if __name__ == "__main__":
    main()
