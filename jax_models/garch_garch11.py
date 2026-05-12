import json
import jax
import jax.numpy as jnp
from jax.scipy.special import logit, expit
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'garch.json', 'r') as f:
        data = json.load(f)
    # Convert lists to jax arrays where appropriate
    return {
        'T': data['T'],
        'y': jnp.array(data['y']),
        'sigma1': data['sigma1']
    }

# Load data globally to be accessible by nlp (or pass it explicitly)
_DATA = load_data()

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    mu (1) + alpha0 (1) + alpha1 (1) + beta1 (1) = 4
    """
    return 4

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    Same as constrained for scalar params, just transformed.
    """
    return 4

# -----------------------------------------------------------------------------
# 3. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to a dictionary of 
    constrained parameters.
    
    Mapping:
    0: mu (unconstrained)
    1: alpha0 (lower=0) -> exp transform
    2: alpha1 (lower=0, upper=1) -> expit transform
    3: beta1 (lower=0, upper=1-alpha1) -> scaled expit transform
    """
    mu_unc = params_unc[0]
    alpha0_unc = params_unc[1]
    alpha1_unc = params_unc[2]
    beta1_unc = params_unc[3]
    
    mu = mu_unc
    alpha0 = jnp.exp(alpha0_unc)
    alpha1 = expit(alpha1_unc)
    
    # beta1 upper bound depends on alpha1
    beta1_upper = 1.0 - alpha1
    beta1 = beta1_upper * expit(beta1_unc)
    
    return {
        "mu": mu,
        "alpha0": alpha0,
        "alpha1": alpha1,
        "beta1": beta1
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    mu = params_con["mu"]
    alpha0 = params_con["alpha0"]
    alpha1 = params_con["alpha1"]
    beta1 = params_con["beta1"]
    
    # mu: identity
    mu_unc = mu
    
    # alpha0: log
    alpha0_unc = jnp.log(alpha0)
    
    # alpha1: logit (bounds 0, 1)
    # x = expit(y) => y = logit(x)
    alpha1_unc = logit(alpha1)
    
    # beta1: logit with variable upper bound
    # x = U * expit(y) => x/U = expit(y) => y = logit(x/U)
    # U = 1 - alpha1
    beta1_upper = 1.0 - alpha1
    beta1_unc = logit(beta1 / beta1_upper)
    
    return jnp.array([mu_unc, alpha0_unc, alpha1_unc, beta1_unc])

# -----------------------------------------------------------------------------
# 4. Negative Log Posterior (NLP)
# -----------------------------------------------------------------------------

def nlp(params_unc):
    """
    Computes the negative log posterior density.
    Returns: - (log_prior + log_likelihood + log_jacobian)
    """
    # 1. Transform Parameters & Jacobian
    # ---------------------------------------------------
    mu = params_unc[0]
    alpha0_unc = params_unc[1]
    alpha1_unc = params_unc[2]
    beta1_unc = params_unc[3]
    
    # alpha0 transform: exp
    alpha0 = jnp.exp(alpha0_unc)
    # log|J| = log(exp(y)) = y
    log_jac_alpha0 = alpha0_unc
    
    # alpha1 transform: expit (0, 1)
    # x = expit(y)
    # log|J| = log(x(1-x)) = log(x) + log(1-x)
    alpha1 = expit(alpha1_unc)
    log_jac_alpha1 = jnp.log(alpha1) + jnp.log(1.0 - alpha1)
    
    # beta1 transform: scaled expit (0, 1-alpha1)
    # U = 1 - alpha1
    # x = U * expit(y)
    # dx/dy = U * expit(y) * (1 - expit(y))
    # log|J| = log(U) + log(prob) + log(1-prob)
    beta1_upper = 1.0 - alpha1
    beta1_prob = expit(beta1_unc)
    beta1 = beta1_upper * beta1_prob
    
    log_jac_beta1 = jnp.log(beta1_upper) + jnp.log(beta1_prob) + jnp.log(1.0 - beta1_prob)
    
    # Total Jacobian
    log_jac = log_jac_alpha0 + log_jac_alpha1 + log_jac_beta1
    
    # 2. Model & Likelihood
    # ---------------------------------------------------
    T = _DATA['T']
    y = _DATA['y']
    sigma1 = _DATA['sigma1']
    
    # Initialize sigma array
    # sigma[1] = sigma1 (Given)
    
    # Recursion: sigma[t] = sqrt(alpha0 + alpha1 * (y[t-1] - mu)^2 + beta1 * sigma[t-1]^2)
    # We use jax.lax.scan for efficient loop
    
    # Inputs sequence: y[0]...y[T-2] (indices correspond to t-1 where t goes 2..T)
    # In Python 0-indexing: t=2 corresponds to index 1. t-1 is index 0.
    # We need y values from index 0 to T-2.
    y_prev_seq = y[:-1] 
    
    def scan_step(sigma_prev, y_prev):
        # Calculate next sigma
        term1 = alpha0
        term2 = alpha1 * jnp.square(y_prev - mu)
        term3 = beta1 * jnp.square(sigma_prev)
        sigma_curr = jnp.sqrt(term1 + term2 + term3)
        return sigma_curr, sigma_curr

    # Run scan
    # Initial carry is sigma1
    _, sigma_rest = jax.lax.scan(scan_step, sigma1, y_prev_seq)
    
    # Full sigma vector: [sigma1, sigma_rest...]
    sigma_vec = jnp.concatenate([jnp.array([sigma1]), sigma_rest])
    
    # Likelihood: y ~ normal(mu, sigma)
    # Sum of log pdfs
    log_lik = jnp.sum(norm.logpdf(y, loc=mu, scale=sigma_vec))
    
    # 3. Priors
    # ---------------------------------------------------
    # The Stan model does not specify explicit priors for parameters.
    # This implies uniform priors on the constrained supports.
    # log_prior = 0.
    log_prior = 0.0
    
    # 4. Total Probability
    # ---------------------------------------------------
    total_log_prob = log_prior + log_lik + log_jac
    
    return -total_log_prob