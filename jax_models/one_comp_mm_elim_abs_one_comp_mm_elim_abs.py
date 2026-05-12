import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import cauchy, norm
from jax.experimental.ode import odeint
from pathlib import Path

script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir / 'one_comp_mm_elim_abs.json', 'r') as f:
        data = json.load(f)
    return {
        't0':    data['t0'],
        'D':     data['D'],
        'V':     data['V'],
        'N_t':   data['N_t'],
        'times': jnp.array(data['times']),
        'C_hat': jnp.array(data['C_hat']),
    }

_DATA = load_data()
# `jax.experimental.ode.odeint` returns y(t) for *every* time in the input
# array, with the first row equal to y(t[0]) — so we have to prepend t0.
_TIMES_WITH_T0 = jnp.concatenate([
    jnp.array([float(_DATA['t0'])]), _DATA['times'],
])
# D and V are constants (per-experiment dose and volume of distribution).
# They MUST be captured in the closure rather than passed as `*args`,
# otherwise the odeint adjoint trips on `float0` tangents for whatever JSON
# numeric type they came in as.
_D_CONST = float(_DATA['D'])
_V_CONST = float(_DATA['V'])

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """k_a + K_m + V_m + sigma = 4."""
    return 4

def unconstrained_dim():
    return 4

# -----------------------------------------------------------------------------
# 3. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """All lower=0; transform x = exp(y)."""
    params_con = jnp.exp(params_unc)
    return {
        "k_a":   params_con[0],
        "K_m":   params_con[1],
        "V_m":   params_con[2],
        "sigma": params_con[3],
    }

def unconstrain_params(params_con):
    return jnp.log(jnp.array([
        params_con['k_a'], params_con['K_m'],
        params_con['V_m'], params_con['sigma'],
    ]))

# -----------------------------------------------------------------------------
# 4. ODE Dynamics
# -----------------------------------------------------------------------------
# Signature for `jax.experimental.ode.odeint`: f(y, t, *args).
# D and V are baked into the closure (see _D_CONST / _V_CONST above).

def vector_field(y, t, k_a, K_m, V_m):
    conc = y[0]
    dose = jnp.exp(-k_a * t) * _D_CONST * k_a / _V_CONST
    elim = (V_m / _V_CONST) * conc / (K_m + conc)
    return jnp.array([dose - elim])

# -----------------------------------------------------------------------------
# 5. ODE solver setup
# -----------------------------------------------------------------------------
# `jax.experimental.ode.odeint` is adaptive Dormand-Prince 5(4) (explicit RK,
# same family as Stan's `integrate_ode_rk45`). Tolerances were bumped from
# 1e-8 to 1e-10 to match the defaults of Stan's `ode_bdf` (rtol = atol =
# 1e-10), which we now use in the Stan version of `one_comp_mm_elim_abs.stan`
# after switching from the modified RK45 form -- this keeps the accuracy
# comparison fully apples-to-apples between BJ and CmdStan.
#
# Earlier benchmarking against a 1e-12 reference showed median rel
# ‖Δgrad‖ ≈ 6e-5 at 1e-6 / 1e-8 tolerances; at 1e-10 we expect ≪ 1e-7 grad
# error, well below sampler noise.
#
# Robustness: the parameters get clamped before the solve to avoid feeding
# Inf/NaN from `exp(huge_value)` into the vector field; if the solve still
# blows up (mxstep exhausted), odeint silently returns NaN, and the
# finiteness check in `_log_posterior` converts that into a large finite
# penalty so PSO/NUTS/MAKLA simply walk away from that region.

_RTOL = 1e-12
_ATOL = 1e-12
_MXSTEP = 200_000
_FAIL_PENALTY = 1e10
# Set so high that no realistic sampler state ever hits the clamp -- it only
# fires at `exp`-overflows-to-Inf (i.e. params_unc > ~460), which is the
# regime that genuinely produces NaN gradients in the ODE vector field.
_PARAM_CEIL = 1e200


def _solve_ode(k_a, K_m, V_m, y0):
    ys = odeint(vector_field, y0, _TIMES_WITH_T0,
                k_a, K_m, V_m,
                rtol=_RTOL, atol=_ATOL, mxstep=_MXSTEP)
    return ys[1:]   # drop t0 row

# -----------------------------------------------------------------------------
# 6. Negative Log Posterior
# -----------------------------------------------------------------------------

def _log_posterior(params_unc):
    # 1. Transform & Jacobian (x = exp(y), log|J| = sum y).
    params_con = jnp.exp(params_unc)
    log_jac    = jnp.sum(params_unc)

    k_a   = params_con[0]
    K_m   = params_con[1]
    V_m   = params_con[2]
    sigma = params_con[3]

    # 2. Priors: half-cauchy(0, 1) on the constrained scale (matches Stan).
    log_prior = jnp.sum(cauchy.logpdf(params_con, loc=0.0, scale=1.0))

    # 3. ODE solve. Clamp ODE-bound params so the vector field never sees
    # Inf/NaN; record `blown_up` so we can bail out via the fail-penalty
    # branch after the solve.
    blown_up = jnp.any(~jnp.isfinite(params_con)) | (jnp.max(params_con) > _PARAM_CEIL)
    k_a_s = jnp.clip(k_a, 0.0,    _PARAM_CEIL)
    K_m_s = jnp.clip(K_m, 1e-30,  _PARAM_CEIL)   # appears in 1/(K_m + y)
    V_m_s = jnp.clip(V_m, 0.0,    _PARAM_CEIL)
    y0    = jnp.array([0.0])
    ys    = _solve_ode(k_a_s, K_m_s, V_m_s, y0)

    # Guard log(C_pred) against underflow / non-positive concentrations.
    C_pred = ys[:, 0]
    C_safe = jnp.where(jnp.isfinite(C_pred) & (C_pred > 0.0), C_pred, 1.0)

    # 4. Likelihood: C_hat ~ lognormal(log(C_pred), sigma).
    # The lognormal pdf is  p(y) = (1/y) · normal_pdf(log(y); μ, σ),  so
    #   log p(y) = log normal_pdf(log y; μ, σ)  −  log(y).
    # The trailing `-log(C_hat)` is constant in the parameters but matters
    # for matching Stan's `propto=False, jacobian=True` log-density (it
    # changes lp by a constant of ~47.82 here). Including it keeps absolute
    # log-density values aligned across the two backends.
    log_lik = jnp.sum(
        norm.logpdf(jnp.log(_DATA['C_hat']), loc=jnp.log(C_safe), scale=sigma)
        - jnp.log(_DATA['C_hat']))

    total = log_prior + log_lik + log_jac
    sane  = (~blown_up) & jnp.all(jnp.isfinite(ys)) & jnp.isfinite(total)
    return jnp.where(sane, total, -_FAIL_PENALTY)


@jax.jit
def nlp(params_unc):
    """Negative log posterior. Returns -log p(theta | data)."""
    return -_log_posterior(params_unc)


# `bench_common.load_model` picks up this attribute as a per-model override
# of the default `jax.hessian`. Required here because `jax.experimental.ode.odeint`
# defines its adjoint via `custom_vjp` and does not support forward-mode
# autodiff (which `jax.hessian` = `jacfwd∘jacrev` needs).
hess_nlp = jax.jit(jax.jacrev(jax.jacrev(nlp)))


# Backwards-compatible alias used by some callers.
nlp_adjoint = nlp
