import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm, gamma, multivariate_normal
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
        'y': jnp.array(data['y'], dtype=float)
    }

_DATA = load_data()

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    rho (1) + alpha (1) + sigma (1) = 3
    """
    return 3

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    rho (1) + alpha (1) + sigma (1) = 3
    """
    return 3

# -----------------------------------------------------------------------------
# 3. Helper Functions (Model Specific)
# -----------------------------------------------------------------------------

def gp_exp_quad_cov(x, alpha, rho):
    """
    Computes the exponentiated quadratic covariance matrix.
    K_ij = alpha^2 * exp( - (x_i - x_j)^2 / (2 * rho^2) )
    """
    # x is shape (N,)
    # squared euclidean distance matrix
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
    2: sigma (lower=0) -> exp transform
    """
    rho_unc = params_unc[0]
    alpha_unc = params_unc[1]
    sigma_unc = params_unc[2]
    
    rho = jnp.exp(rho_unc)
    alpha = jnp.exp(alpha_unc)
    sigma = jnp.exp(sigma_unc)
    
    return {
        "rho": rho,
        "alpha": alpha,
        "sigma": sigma
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    rho = params_con["rho"]
    alpha = params_con["alpha"]
    sigma = params_con["sigma"]
    
    return jnp.array([
        jnp.log(rho),
        jnp.log(alpha),
        jnp.log(sigma)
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
    sigma_unc = params_unc[2]
    
    rho = jnp.exp(rho_unc)
    alpha = jnp.exp(alpha_unc)
    sigma = jnp.exp(sigma_unc)
    
    # Log Jacobians for exp transforms: log(exp(y)) = y
    log_jac = rho_unc + alpha_unc + sigma_unc
    
    # 2. Priors
    # ---------------------------------------------------
    log_prior = 0.0
    
    # rho ~ gamma(25, 4) -> shape=25, rate=4 => scale=1/4
    log_prior += gamma.logpdf(rho, a=25, scale=1.0/4.0)
    
    # alpha ~ normal(0, 2)
    log_prior += norm.logpdf(alpha, loc=0, scale=2)
    
    # sigma ~ normal(0, 1)
    log_prior += norm.logpdf(sigma, loc=0, scale=1)
    
    # 3. Likelihood / Model
    # ---------------------------------------------------
    N = _DATA['N']
    x = _DATA['x']
    y = _DATA['y']
    
    # Covariance matrix
    # cov = gp_exp_quad_cov(x, alpha, rho) + diag(sigma)
    # Note: Stan code has diag_matrix(rep_vector(sigma, N)), which is diag(sigma, sigma, ..., sigma).
    # This differs from standard GP noise usually being sigma^2 * I.
    # The Stan model adds 'sigma' to the diagonal, assuming sigma is the variance itself?
    # No, usually gp_exp_quad_cov + diag_matrix(rep_vector(sigma, N)) implies 
    # the noise variance is sigma, or sigma is being used as the variance term on the diagonal.
    # Wait, usually it's sigma^2 for variance.
    # Stan code: `cov = ... + diag_matrix(rep_vector(sigma, N))`
    # If sigma is standard deviation, it should be square(sigma).
    # However, I must follow the provided Stan code exactly.
    # The Stan code adds `sigma` to the diagonal elements.
    
    K = gp_exp_quad_cov(x, alpha, rho)
    # Add sigma to diagonal
    cov = K + jnp.eye(N) * sigma
    
    # Likelihood: y ~ multi_normal(0, cov)
    # Use robust Multivariate Normal implementation
    log_lik = multivariate_normal.logpdf(y, mean=jnp.zeros(N), cov=cov)
    
    # 4. Total Probability
    # ---------------------------------------------------
    total_log_prob = log_prior + log_lik + log_jac
    
    return -total_log_prob