import json
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

# Load the data from the attached json file
try:
    with open(script_dir/'mesquite.json', 'r') as f:
        raw_data = json.load(f)
except FileNotFoundError:
    raise FileNotFoundError("The file 'mesquite.json' was not found.")

# Prepare data as JAX arrays
# Data block:
# int<lower=0> N;
# vector[N] weight;
# vector[N] diam1;
# vector[N] diam2;
# vector[N] canopy_height;
N = raw_data['N']
weight = jnp.array(raw_data['weight'], dtype=jnp.float32)
diam1 = jnp.array(raw_data['diam1'], dtype=jnp.float32)
diam2 = jnp.array(raw_data['diam2'], dtype=jnp.float32)
canopy_height = jnp.array(raw_data['canopy_height'], dtype=jnp.float32)

# Transformed data block:
# log_weight = log(weight);
# log_canopy_volume = log(diam1 .* diam2 .* canopy_height);
log_weight = jnp.log(weight)
log_canopy_volume = jnp.log(diam1 * diam2 * canopy_height)

def constrained_dim():
    """
    Outputs the dimension of the constrained parameters.
    beta is vector[2] (size 2) + sigma is real (size 1) = 3.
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
    Negative Log Posterior (NLP) for the logmesquite_logvolume model.
    
    Calculates - (log_likelihood + log_jacobian_adjustment).
    Note: No explicit priors are defined in the Stan model, implying uniform priors on the constrained scale.
    """
    # 1. Transform parameters (Unconstrained -> Constrained)
    beta = unconstrained_params[:2]
    sigma_unc = unconstrained_params[2]
    
    # Apply constraint transform for sigma
    sigma = jnp.exp(sigma_unc)
    
    # 2. Linear Predictor
    # Stan model: beta[1] + beta[2] * log_canopy_volume
    # Python 0-indexing mapping:
    # beta[1] -> beta[0] (Intercept)
    # beta[2] -> beta[1] (Coefficient for log_canopy_volume)
    mu = beta[0] + beta[1] * log_canopy_volume
    
    # 3. Log Likelihood
    # log_weight ~ normal(mu, sigma)
    log_likelihood = jnp.sum(norm.logpdf(log_weight, loc=mu, scale=sigma))
    
    # 4. Jacobian Adjustment
    # For the lower bound constraint sigma = exp(sigma_unc), 
    # the log absolute Jacobian determinant is sigma_unc.
    log_jacobian = sigma_unc
    
    # Total Log Posterior
    # P(params_unc | data) propto P(data | params) * |Jacobian|
    log_posterior = log_likelihood + log_jacobian
    
    # Return Negative Log Posterior (minimization target)
    return -log_posterior