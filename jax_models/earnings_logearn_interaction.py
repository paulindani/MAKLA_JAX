import json
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

# Load the data
try:
    with open(script_dir/'earnings.json', 'r') as f:
        raw_data = json.load(f)
except FileNotFoundError:
    raise FileNotFoundError("The file 'earnings.json' was not found.")

# Prepare data as JAX arrays
N = raw_data['N']
earn = jnp.array(raw_data['earn'], dtype=jnp.float32)
height = jnp.array(raw_data['height'], dtype=jnp.float32)
male = jnp.array(raw_data['male'], dtype=jnp.float32)

# Transformed data block from Stan model
# log_earn = log(earn);
# inter = height .* male;
log_earn = jnp.log(earn)
inter = height * male

def constrained_dim():
    """
    Outputs the dimension of the constrained parameters.
    beta is vector[4] + sigma is real (1) = 5.
    """
    return 5

def unconstrained_dim():
    """
    Outputs the dimension of the unconstrained parameters.
    beta (4) + log(sigma) (1) = 5.
    """
    return 5

def constrain_params(unconstrained_params):
    """
    Converts unconstrained parameters into constrained ones.
    
    Transforms:
    - beta: Identity transform (size 4).
    - sigma: Exponential transform (lower=0 constraint).
    
    Args:
        unconstrained_params: A flat JAX array of shape (5,).
                              [beta[0], beta[1], beta[2], beta[3], sigma_unc]
                              
    Returns:
        dict: Dictionary containing the constrained parameters.
    """
    # Extract unconstrained values
    # beta is vector[4]
    beta_unc = unconstrained_params[:4]
    sigma_unc = unconstrained_params[4]
    
    # Apply constraints
    beta = beta_unc
    sigma = jnp.exp(sigma_unc)
    
    return {'beta': beta, 'sigma': sigma}

def unconstrain_params(constrained_params):
    """
    Converts constrained parameters into unconstrained ones.
    
    Args:
        constrained_params: dict {'beta': array([4]), 'sigma': scalar}
        
    Returns:
        jnp.array: A flat JAX array of shape (5,).
    """
    beta = constrained_params['beta']
    sigma = constrained_params['sigma']
    
    # Inverse constraints
    beta_unc = beta
    sigma_unc = jnp.log(sigma)
    
    # Concatenate into a single flat vector
    return jnp.concatenate([beta_unc, jnp.atleast_1d(sigma_unc)])

def nlp(unconstrained_params):
    """
    Negative Log Posterior (NLP) for the interaction model.
    """
    # 1. Transform parameters (Unconstrained -> Constrained)
    beta = unconstrained_params[:4]
    sigma_unc = unconstrained_params[4]
    sigma = jnp.exp(sigma_unc)
    
    # 2. Linear Predictor
    # Stan model: beta[1] + beta[2] * height + beta[3] * male + beta[4] * inter
    # Python 0-indexing:
    # beta[0] -> Intercept
    # beta[1] -> Coeff for height
    # beta[2] -> Coeff for male
    # beta[3] -> Coeff for inter
    mu = beta[0] + beta[1] * height + beta[2] * male + beta[3] * inter
    
    # 3. Log Likelihood
    # log_earn ~ normal(mu, sigma)
    log_likelihood = jnp.sum(norm.logpdf(log_earn, loc=mu, scale=sigma))
    
    # 4. Jacobian Adjustment
    # For sigma = exp(sigma_unc), log|J| = sigma_unc
    log_jacobian = sigma_unc
    
    # Total Log Posterior
    log_posterior = log_likelihood + log_jacobian
    
    # Return Negative Log Posterior
    return -log_posterior