import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm, gamma, poisson
from pathlib import Path
script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'gp_pois_regr.json', 'r') as f:
        data = json.load(f)
    return {
        'N': data['N'],
        'x': jnp.array(data['x'], dtype=float),
        'k': jnp.array(data['k'], dtype=int) # The stan model uses 'k' as the count data
    }

_DATA = load_data()

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """
    Returns the total number of scalar parameters in the constrained space.
    rho (1) + alpha (1) + f_tilde (N)
    """
    N = _DATA['N']
    return 1 + 1 + N

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    rho (1) + alpha (1) + f_tilde (N)
    """
    N = _DATA['N']
    return 1 + 1 + N

# -----------------------------------------------------------------------------
# 3. Helper Functions (Model Specific)
# -----------------------------------------------------------------------------

def gp_exp_quad_cov(x, alpha, rho):
    """
    Computes the exponentiated quadratic covariance matrix.
    K_ij = alpha^2 * exp( - (x_i - x_j)^2 / (2 * rho^2) )
    """
    # Use broadcasting to compute squared euclidean distances
    # x is shape (N,)
    dist_sq = jnp.square(x[:, None] - x[None, :])
    K = jnp.square(alpha) * jnp.exp(-dist_sq / (2 * jnp.square(rho)))
    return K

# -----------------------------------------------------------------------------
# 4. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to a dictionary of 
    constrained parameters.
    
    Mapping:
    0: rho (lower=0) -> exp transform
    1: alpha (lower=0) -> exp transform
    2..N+1: f_tilde (unconstrained) -> identity
    """
    N = _DATA['N']
    
    rho_unc = params_unc[0]
    alpha_unc = params_unc[1]
    f_tilde_unc = params_unc[2:]
    
    rho = jnp.exp(rho_unc)
    alpha = jnp.exp(alpha_unc)
    f_tilde = f_tilde_unc
    
    return {
        "rho": rho,
        "alpha": alpha,
        "f_tilde": f_tilde
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    rho = params_con["rho"]
    alpha = params_con["alpha"]
    f_tilde = params_con["f_tilde"]
    
    return jnp.concatenate([
        jnp.array([jnp.log(rho)]),
        jnp.array([jnp.log(alpha)]),
        f_tilde
    ])

# -----------------------------------------------------------------------------
# 5. Negative Log Posterior (NLP)
# -----------------------------------------------------------------------------

def nlp(params_unc):
    """
    Computes the negative log posterior density.
    Returns: - (log_prior + log_likelihood + log_jacobian)
    """
    # 1. Transform Parameters & Jacobian
    # ---------------------------------------------------
    rho_unc = params_unc[0]
    alpha_unc = params_unc[1]
    f_tilde = params_unc[2:]
    
    # Transform rho (lower=0)
    rho = jnp.exp(rho_unc)
    log_jac_rho = rho_unc # log|d(exp(y))/dy| = log(exp(y)) = y
    
    # Transform alpha (lower=0)
    alpha = jnp.exp(alpha_unc)
    log_jac_alpha = alpha_unc
    
    log_jac = log_jac_rho + log_jac_alpha
    
    # 2. Priors
    # ---------------------------------------------------
    log_prior = 0.0
    
    # rho ~ gamma(25, 4) -> shape=25, rate=4 => scale=1/4
    # JAX gamma uses arguments (x, a, loc=0, scale=1) where a is shape.
    log_prior += gamma.logpdf(rho, a=25, scale=1.0/4.0)
    
    # alpha ~ normal(0, 2)
    log_prior += norm.logpdf(alpha, loc=0, scale=2)
    
    # f_tilde ~ normal(0, 1)
    log_prior += jnp.sum(norm.logpdf(f_tilde, loc=0, scale=1))
    
    # 3. Model / Likelihood
    # ---------------------------------------------------
    N = _DATA['N']
    x = _DATA['x']
    k = _DATA['k']
    
    # Transformed parameter: f
    # cov = gp_exp_quad_cov(...) + diag(1e-10)
    cov = gp_exp_quad_cov(x, alpha, rho) + jnp.eye(N) * 1e-10
    
    # L_cov = cholesky_decompose(cov)
    L_cov = jax.scipy.linalg.cholesky(cov, lower=True)
    
    # f = L_cov * f_tilde
    f = jnp.dot(L_cov, f_tilde)
    
    # Likelihood: k ~ poisson_log(f)
    # poisson_log means the rate lambda = exp(f). 
    # Stan's poisson_log_lpmf(k | f) corresponds to JAX's poisson.logpmf(k, mu=exp(f))
    log_lik = jnp.sum(poisson.logpmf(k, jnp.exp(f)))
    
    # 4. Total Probability
    # ---------------------------------------------------
    total_log_prob = log_prior + log_lik + log_jac
    
    return -total_log_prob