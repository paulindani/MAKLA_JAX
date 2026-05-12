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
# [cite_start]Data block [cite: 8]
N = raw_data['N']
earn = jnp.array(raw_data['earn'], dtype=jnp.float32)
height = jnp.array(raw_data['height'], dtype=jnp.float32)
male = jnp.array(raw_data['male'], dtype=jnp.float32)

# [cite_start]Transformed data block [cite: 9, 10]
# log_earn = log(earn);
log_earn = jnp.log(earn)

# z_height = (height - mean(height)) / sd(height);
# Note: Stan's sd() is sample standard deviation (ddof=1)
height_mean = jnp.mean(height)
height_sd = jnp.std(height, ddof=1)
z_height = (height - height_mean) / height_sd

# inter = z_height .* male;
inter = z_height * male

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
    
    Transforms according to Stan reference manual:
    - [cite_start]beta: Identity transform (no constraints)[cite: 11].
    - [cite_start]sigma: Exponential transform (lower=0 constraint)[cite: 11].
    
    Args:
        unconstrained_params: A flat JAX array of shape (5,).
                              [beta[0], beta[1], beta[2], beta[3], sigma_unc]
                              
    Returns:
        dict: Dictionary containing the constrained parameters.
              {'beta': array([4]), 'sigma': scalar}
    """
    # Extract unconstrained values
    # beta corresponds to the first 4 elements
    beta_unc = unconstrained_params[:4]
    # sigma corresponds to the last element
    sigma_unc = unconstrained_params[4]
    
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
    - sigma: Log transform (inverse of exp).
    
    Args:
        constrained_params: dict {'beta': array([4]), 'sigma': scalar}
        
    Returns:
        jnp.array: A flat JAX array of shape (5,).
    """
    beta = constrained_params['beta']
    sigma = constrained_params['sigma']
    
    # Inverse constraints
    beta_unc = beta
    # Inverse of lower bound 0: x = log(y)
    sigma_unc = jnp.log(sigma)
    
    # Concatenate into a single flat vector
    # jnp.atleast_1d ensures the scalar sigma_unc can be concatenated
    return jnp.concatenate([beta_unc, jnp.atleast_1d(sigma_unc)])

def nlp(unconstrained_params):
    """
    Negative Log Posterior (NLP) for the interaction model with standardization.
    
    Calculates -log_prob(data | params) - log_jacobian_adjustment.
    """
    # 1. Transform parameters (Unconstrained -> Constrained)
    beta = unconstrained_params[:4]
    sigma_unc = unconstrained_params[4]
    sigma = jnp.exp(sigma_unc)
    
    # [cite_start]2. Linear Predictor [cite: 12]
    # Stan model: beta[1] + beta[2] * z_height + beta[3] * male + beta[4] * inter
    # Python 0-indexing mapping:
    # beta[1] -> beta[0] (Intercept)
    # beta[2] -> beta[1] (Coefficient for z_height)
    # beta[3] -> beta[2] (Coefficient for male)
    # beta[4] -> beta[3] (Coefficient for inter)
    mu = beta[0] + beta[1] * z_height + beta[2] * male + beta[3] * inter
    
    # 3. Log Likelihood
    # [cite_start]log_earn ~ normal(mu, sigma) [cite: 12]
    log_likelihood = jnp.sum(norm.logpdf(log_earn, loc=mu, scale=sigma))
    
    # 4. Jacobian Adjustment
    # For the lower bound constraint sigma = exp(sigma_unc), 
    # the log absolute Jacobian determinant is sigma_unc.
    log_jacobian = sigma_unc
    
    # Total Log Posterior
    log_posterior = log_likelihood + log_jacobian
    
    # Return Negative Log Posterior (minimization target)
    return -log_posterior