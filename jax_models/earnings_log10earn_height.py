import json
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

# Load the data from the attached json file
try:
    with open(script_dir/'earnings.json', 'r') as f:
        raw_data = json.load(f)
except FileNotFoundError:
    raise FileNotFoundError("The file 'earnings.json' was not found.")

# Prepare data as JAX arrays
# Data block
N = raw_data['N']
earn = jnp.array(raw_data['earn'], dtype=jnp.float32)
height = jnp.array(raw_data['height'], dtype=jnp.float32)
# Note: The 'male' vector is present in the JSON but not used in this specific Stan model.

# Transformed data block
# log10 transformation
# log10_earn = log10(earn)
log10_earn = jnp.log10(earn)

def constrained_dim():
    """
    Outputs the dimension of the constrained parameters.
    beta is vector[2] + sigma is real (1) = 3.
    """
    return 3

def unconstrained_dim():
    """
    Outputs the dimension of the unconstrained parameters.
    beta (2) + log(sigma) (1) = 3.
    """
    return 3

def constrain_params(unconstrained_params):
    """
    Converts unconstrained parameters into constrained ones.
    
    Transforms:
    - beta: Identity transform (no constraints).
    - sigma: Exponential transform (lower=0 constraint).
    
    Args:
        unconstrained_params: A flat JAX array of shape (3,).
                              [beta[0], beta[1], sigma_unc]
                              
    Returns:
        dict: Dictionary containing the constrained parameters.
              {'beta': array([2]), 'sigma': scalar}
    """
    # Extract unconstrained values
    # beta corresponds to the first 2 elements
    beta_unc = unconstrained_params[:2]
    # sigma corresponds to the last element
    sigma_unc = unconstrained_params[2]
    
    # Apply constraints
    beta = beta_unc
    # Lower bound 0 constraint: y = exp(x)
    sigma = jnp.exp(sigma_unc)
    
    return {'beta': beta, 'sigma': sigma}

def unconstrain_params(constrained_params):
    """
    Converts constrained parameters into unconstrained ones.
    
    Transforms:
    - beta: Identity transform.
    - sigma: Log transform.
    
    Args:
        constrained_params: dict {'beta': array([2]), 'sigma': scalar}
        
    Returns:
        jnp.array: A flat JAX array of shape (3,).
    """
    beta = constrained_params['beta']
    sigma = constrained_params['sigma']
    
    # Inverse constraints
    beta_unc = beta
    # Inverse of lower bound 0: x = log(y)
    sigma_unc = jnp.log(sigma)
    
    # Concatenate into a single flat vector
    return jnp.concatenate([beta_unc, jnp.atleast_1d(sigma_unc)])

def nlp(unconstrained_params):
    """
    Negative Log Posterior (NLP) for the log10-earnings height model.
    
    Calculates -log_prob(data | params) - log_jacobian_adjustment.
    """
    # 1. Transform parameters (Unconstrained -> Constrained)
    beta = unconstrained_params[:2]
    sigma_unc = unconstrained_params[2]
    sigma = jnp.exp(sigma_unc)
    
    # 2. Linear Predictor
    # Stan model: beta[1] + beta[2] * height
    # Python 0-indexing mapping:
    # beta[1] -> beta[0] (Intercept)
    # beta[2] -> beta[1] (Coefficient for height)
    mu = beta[0] + beta[1] * height
    
    # 3. Log Likelihood
    # log10_earn ~ normal(mu, sigma)
    log_likelihood = jnp.sum(norm.logpdf(log10_earn, loc=mu, scale=sigma))
    
    # 4. Jacobian Adjustment
    # For sigma = exp(sigma_unc), log|J| = sigma_unc
    log_jacobian = sigma_unc
    
    # Total Log Posterior
    log_posterior = log_likelihood + log_jacobian
    
    # Return Negative Log Posterior
    return -log_posterior