import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.experimental.ode import odeint
from pathlib import Path

script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir / 'hudson_lynx_hare.json', 'r') as f:
        data = json.load(f)
    return {
        'N':      data['N'],
        'ts':     jnp.array(data['ts'], dtype=float),
        'y_init': jnp.array(data['y_init'], dtype=float),
        'y':      jnp.array(data['y'], dtype=float),
    }

_DATA = load_data()
# `jax.experimental.ode.odeint` returns y(t) for *every* time in the input
# array, with the first row equal to y(t[0]) — so we have to prepend t0=0.
_TS_WITH_T0 = jnp.concatenate([jnp.array([0.0]), _DATA['ts']])

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """theta (4) + z_init (2) + sigma (2) = 8."""
    return 8

def unconstrained_dim():
    return 8

# -----------------------------------------------------------------------------
# 3. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """All lower=0; transform x = exp(y)."""
    params_con_vec = jnp.exp(params_unc)
    return {
        "theta":  params_con_vec[0:4],
        "z_init": params_con_vec[4:6],
        "sigma":  params_con_vec[6:8],
    }

def unconstrain_params(params_con):
    con_vec = jnp.concatenate([
        params_con["theta"], params_con["z_init"], params_con["sigma"],
    ])
    return jnp.log(con_vec)

# -----------------------------------------------------------------------------
# 4. ODE System (Lotka-Volterra)
# -----------------------------------------------------------------------------
# Signature for `jax.experimental.ode.odeint`: f(y, t, *args).

def dz_dt(z, t, alpha, beta, gamma, delta):
    u = z[0]
    v = z[1]
    return jnp.stack([(alpha - beta * v) * u,
                      (-gamma + delta * u) * v])

# -----------------------------------------------------------------------------
# 5. ODE solve helpers
# -----------------------------------------------------------------------------
# Both Stan (`integrate_ode_rk45`) and `jax.experimental.ode.odeint` use
# adaptive Dormand-Prince 5(4); rtol/atol = 1e-6 matches the original Diffrax
# settings. Earlier benchmarking against a 1e-12 reference showed median rel
# ‖Δgrad‖ ≈ 3e-5 — same accuracy class as Diffrax at these tolerances.
#
# Failure mode: if the adaptive controller exhausts `mxstep` (e.g. parameters
# the optimizer pushed into a near-singular region), odeint silently returns
# NaN. The finiteness check below converts that into a large finite penalty
# so PSO/NUTS/MAKLA simply walk away from that region.

_RTOL = 1e-6
_ATOL = 1e-6
_MXSTEP = 200_000
_FAIL_PENALTY = 1e10


def _solve_ode(theta, z_init):
    ys = odeint(dz_dt, z_init, _TS_WITH_T0,
                theta[0], theta[1], theta[2], theta[3],
                rtol=_RTOL, atol=_ATOL, mxstep=_MXSTEP)
    return ys[1:]   # drop t0 row

# -----------------------------------------------------------------------------
# 6. Negative Log Posterior
# -----------------------------------------------------------------------------

def _log_posterior(params_unc):
    # 1. Transform parameters and Jacobian (x = exp(y), log|J| = sum y).
    params_con = jnp.exp(params_unc)
    log_jac    = jnp.sum(params_unc)

    theta  = params_con[0:4]      # [alpha, beta, gamma, delta]
    z_init = params_con[4:6]
    sigma  = params_con[6:8]

    # 2. Priors on the constrained scale (matches the Stan model).
    log_prior = (
        norm.logpdf(theta[0], 1.0, 0.5)
        + norm.logpdf(theta[2], 1.0, 0.5)
        + norm.logpdf(theta[1], 0.05, 0.05)
        + norm.logpdf(theta[3], 0.05, 0.05)
        + jnp.sum(norm.logpdf(jnp.log(sigma), -1.0, 1.0) - jnp.log(sigma))
        + jnp.sum(norm.logpdf(jnp.log(z_init), jnp.log(10.0), 1.0)
                  - jnp.log(z_init))
    )

    # 3. ODE solve.
    z_sol = _solve_ode(theta, z_init)

    # Guard log(z_sol): the ODE can underflow / produce non-positive values
    # at extreme parameter values during search.
    z_safe = jnp.where(jnp.isfinite(z_sol) & (z_sol > 0.0), z_sol, 1.0)

    # 4. Likelihood.
    y_init_obs = _DATA['y_init']
    y_obs      = _DATA['y']

    log_lik_init = jnp.sum(
        norm.logpdf(jnp.log(y_init_obs), loc=jnp.log(z_init), scale=sigma)
        - jnp.log(y_init_obs))
    log_lik_traj = jnp.sum(
        norm.logpdf(jnp.log(y_obs), loc=jnp.log(z_safe), scale=sigma[None, :])
        - jnp.log(y_obs))

    total_log_prob = log_prior + log_lik_init + log_lik_traj + log_jac

    # If the solve produced NaN/Inf (e.g. mxstep exhausted) hand back a large
    # finite penalty so the optimizer/sampler can step away from this region
    # without NaN-poisoning the gradient.
    sane = jnp.all(jnp.isfinite(z_sol)) & jnp.isfinite(total_log_prob)
    return jnp.where(sane, total_log_prob, -_FAIL_PENALTY)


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
