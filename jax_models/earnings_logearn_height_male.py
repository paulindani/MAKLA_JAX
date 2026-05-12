import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent
# Load the data from the attached json file
try:
    with open(script_dir/'earnings.json', 'r') as f:
        raw_data = json.load(f)
except FileNotFoundError:
    # Fallback if file is not physically present in the execution environment
    # (Raising error as per standard script behavior)
    raise FileNotFoundError("The file 'earnings.json' was not found.")

# Prepare data as JAX arrays
# Note: Stan's 'int' types generally map to integer arrays, but for calculation 
# purposes in JAX (like gradients), floats are often preferred unless used for indexing.
N = raw_data['N']
earn = jnp.array(raw_data['earn'], dtype=jnp.float32)
height = jnp.array(raw_data['height'], dtype=jnp.float32)
male = jnp.array(raw_data['male'], dtype=jnp.float32)

# Transformed data block
log_earn = jnp.log(earn)

def constrained_dim():
    """
    Outputs the dimension of the constrained parameters.
    beta is vector[3] (size 3) + sigma is real (size 1) = 4.
    """
    return 4

def unconstrained_dim():
    """
    Outputs the dimension of the unconstrained parameters.
    beta (3) + log(sigma) (1) = 4.
    """
    return 4

def constrain_params(unconstrained_params):
    """
    Converts unconstrained parameters into constrained ones.
    
    Transforms:
    - beta: Identity transform.
    - sigma: Exponential transform (lower=0 constraint).
    
    Args:
        unconstrained_params: A flat JAX array of shape (4,).
                              [beta[0], beta[1], beta[2], sigma_unc]
                              
    Returns:
        dict: Dictionary containing the constrained parameters 
              {'beta': array([3]), 'sigma': scalar}
    """
    # Extract unconstrained values
    beta_unc = unconstrained_params[:3]
    sigma_unc = unconstrained_params[3]
    
    # Apply constraints
    # beta has no constraints
    beta = beta_unc
    # sigma is lower-bounded at 0: sigma = exp(sigma_unc)
    sigma = jnp.exp(sigma_unc)
    
    return {'beta': beta, 'sigma': sigma}

def unconstrain_params(constrained_params):
    """
    Converts constrained parameters into unconstrained ones.
    
    Transforms:
    - beta: Identity transform.
    - sigma: Log transform.
    
    Args:
        constrained_params: dict {'beta': array([3]), 'sigma': scalar}
        
    Returns:
        jnp.array: A flat JAX array of shape (4,).
    """
    beta = constrained_params['beta']
    sigma = constrained_params['sigma']
    
    # Inverse constraints
    beta_unc = beta
    sigma_unc = jnp.log(sigma)
    
    # Concatenate into a single flat vector
    # We ensure sigma_unc is treated as a 1D array for concatenation
    return jnp.concatenate([beta_unc, jnp.atleast_1d(sigma_unc)])

def nlp(unconstrained_params):
    """
    Negative Log Posterior (NLP).
    
    Calculates -log_prob(data | params) - log_jacobian_adjustment.
    Since Stan assumes uniform priors on constrained parameters if unspecified,
    only the likelihood and the Jacobian of the constraint transform are needed.
    """
    # 1. Transform parameters (Unconstrained -> Constrained)
    beta = unconstrained_params[:3]
    sigma_unc = unconstrained_params[3]
    sigma = jnp.exp(sigma_unc)
    
    # 2. Linear Predictor
    # Stan model: beta[1] + beta[2] * height + beta[3] * male
    # Python 0-indexing: beta[0] + beta[1] * height + beta[2] * male
    mu = beta[0] + beta[1] * height + beta[2] * male
    
    # 3. Log Likelihood
    # log_earn ~ normal(mu, sigma)
    log_likelihood = jnp.sum(norm.logpdf(log_earn, loc=mu, scale=sigma))
    
    # 4. Jacobian Adjustment
    # For a lower bound constraint (y = exp(x)), the log absolute Jacobian 
    # determinant is x (which is sigma_unc).
    # We add this to the log probability to account for the change of variables.
    log_jacobian = sigma_unc
    
    # Total Log Posterior
    log_posterior = log_likelihood + log_jacobian
    
    # Return Negative Log Posterior
    return -log_posterior