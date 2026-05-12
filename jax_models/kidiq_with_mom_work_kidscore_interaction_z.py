import json
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

# Load the data from the attached json file
try:
    with open(script_dir/'kidiq_with_mom_work.json', 'r') as f:
        raw_data = json.load(f)
except FileNotFoundError:
    raise FileNotFoundError("The file 'kidiq_with_mom_work.json' was not found.")

# Prepare data as JAX arrays
# Data block
N = raw_data['N']
kid_score = jnp.array(raw_data['kid_score'], dtype=jnp.float32)
mom_hs = jnp.array(raw_data['mom_hs'], dtype=jnp.float32)
mom_iq = jnp.array(raw_data['mom_iq'], dtype=jnp.float32)

# Transformed data block
# z_mom_hs = (mom_hs - mean(mom_hs)) / (2 * sd(mom_hs));
# z_mom_iq = (mom_iq - mean(mom_iq)) / (2 * sd(mom_iq));
# inter = z_mom_hs .* z_mom_iq;

# Note: Stan's sd() is sample standard deviation (ddof=1)
mom_hs_mean = jnp.mean(mom_hs)
mom_hs_sd = jnp.std(mom_hs, ddof=1)
z_mom_hs = (mom_hs - mom_hs_mean) / (2 * mom_hs_sd)

mom_iq_mean = jnp.mean(mom_iq)
mom_iq_sd = jnp.std(mom_iq, ddof=1)
z_mom_iq = (mom_iq - mom_iq_mean) / (2 * mom_iq_sd)

inter = z_mom_hs * z_mom_iq

def constrained_dim():
    """
    Outputs the dimension of the constrained parameters.
    beta is vector[4] (size 4) + sigma is real (size 1) = 5.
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
    - beta: Identity transform (no constraints).
    - sigma: Exponential transform (lower=0 constraint).
    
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
    - sigma: Log transform.
    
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
    return jnp.concatenate([beta_unc, jnp.atleast_1d(sigma_unc)])

def nlp(unconstrained_params):
    """
    Negative Log Posterior (NLP) for the kidscore_interaction_z model.
    
    Calculates - (log_likelihood + log_jacobian_adjustment).
    Note: No explicit priors are defined in the Stan model, implying uniform priors.
    """
    # 1. Transform parameters (Unconstrained -> Constrained)
    beta = unconstrained_params[:4]
    sigma_unc = unconstrained_params[4]
    
    # Apply constraint transform for sigma
    sigma = jnp.exp(sigma_unc)
    
    # 2. Linear Predictor
    # Stan model: beta[1] + beta[2] * z_mom_hs + beta[3] * z_mom_iq + beta[4] * inter
    # Python 0-indexing mapping:
    # beta[1] -> beta[0] (Intercept)
    # beta[2] -> beta[1] (Coefficient for z_mom_hs)
    # beta[3] -> beta[2] (Coefficient for z_mom_iq)
    # beta[4] -> beta[3] (Coefficient for inter)
    mu = beta[0] + beta[1] * z_mom_hs + beta[2] * z_mom_iq + beta[3] * inter
    
    # 3. Log Likelihood
    # kid_score ~ normal(mu, sigma)
    log_likelihood = jnp.sum(norm.logpdf(kid_score, loc=mu, scale=sigma))
    
    # 4. Jacobian Adjustment
    # For the lower bound constraint sigma = exp(sigma_unc), 
    # the log absolute Jacobian determinant is sigma_unc.
    log_jacobian = sigma_unc
    
    # Total Log Posterior
    # P(params_unc | data) propto P(data | params) * |Jacobian|
    log_posterior = log_likelihood + log_jacobian
    
    # Return Negative Log Posterior (minimization target)
    return -log_posterior