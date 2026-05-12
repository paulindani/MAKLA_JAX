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
# vector[N] weight; ... (other vectors)
N = raw_data['N']
weight = jnp.array(raw_data['weight'], dtype=jnp.float32)
diam1 = jnp.array(raw_data['diam1'], dtype=jnp.float32)
diam2 = jnp.array(raw_data['diam2'], dtype=jnp.float32)
canopy_height = jnp.array(raw_data['canopy_height'], dtype=jnp.float32)
total_height = jnp.array(raw_data['total_height'], dtype=jnp.float32)
density = jnp.array(raw_data['density'], dtype=jnp.float32)
group = jnp.array(raw_data['group'], dtype=jnp.float32)

# Transformed data block:
# log_weight = log(weight);
# log_canopy_volume = log(diam1 .* diam2 .* canopy_height);
# log_canopy_area = log(diam1 .* diam2);
# log_canopy_shape = log(diam1 ./ diam2);
# log_total_height = log(total_height);
# log_density = log(density);
log_weight = jnp.log(weight)
log_canopy_volume = jnp.log(diam1 * diam2 * canopy_height)
log_canopy_area = jnp.log(diam1 * diam2)
log_canopy_shape = jnp.log(diam1 / diam2)
log_total_height = jnp.log(total_height)
log_density = jnp.log(density)

def constrained_dim():
    """
    Outputs the dimension of the constrained parameters.
    beta is vector[7] (size 7) + sigma is real (size 1) = 8.
    """
    return 8

def unconstrained_dim():
    """
    Outputs the dimension of the unconstrained parameters.
    beta (7) + log(sigma) (1) = 8.
    """
    return 8

def constrain_params(unconstrained_params):
    """
    Converts unconstrained parameters into constrained ones.
    
    Transforms:
    - beta: Identity transform (no constraints).
    - sigma: Exponential transform (lower=0 constraint).
    
    Args:
        unconstrained_params: A flat JAX array of shape (8,).
                              [beta[0]...beta[6], sigma_unc]
                              
    Returns:
        dict: Dictionary containing the constrained parameters.
              {'beta': array([7]), 'sigma': scalar}
    """
    # Extract unconstrained values
    # beta corresponds to the first 7 elements
    beta_unc = unconstrained_params[:7]
    # sigma corresponds to the last element
    sigma_unc = unconstrained_params[7]
    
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
        constrained_params: dict {'beta': array([7]), 'sigma': scalar}
        
    Returns:
        jnp.array: A flat JAX array of shape (8,).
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
    Negative Log Posterior (NLP) for the logmesquite_logvas model.
    
    Calculates - (log_likelihood + log_jacobian_adjustment).
    Note: No explicit priors are defined in the Stan model, implying uniform priors on the constrained scale.
    """
    # 1. Transform parameters (Unconstrained -> Constrained)
    beta = unconstrained_params[:7]
    sigma_unc = unconstrained_params[7]
    
    # Apply constraint transform for sigma
    sigma = jnp.exp(sigma_unc)
    
    # 2. Linear Predictor
    # Stan model: 
    # beta[1] + beta[2]*log_canopy_volume + beta[3]*log_canopy_area + 
    # beta[4]*log_canopy_shape + beta[5]*log_total_height + 
    # beta[6]*log_density + beta[7]*group
    #
    # Python 0-indexing mapping:
    # beta[0] -> Intercept
    # beta[1] -> log_canopy_volume
    # beta[2] -> log_canopy_area
    # beta[3] -> log_canopy_shape
    # beta[4] -> log_total_height
    # beta[5] -> log_density
    # beta[6] -> group
    mu = (beta[0] + 
          beta[1] * log_canopy_volume + 
          beta[2] * log_canopy_area + 
          beta[3] * log_canopy_shape + 
          beta[4] * log_total_height + 
          beta[5] * log_density + 
          beta[6] * group)
    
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