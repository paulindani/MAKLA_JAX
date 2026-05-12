import json
import jax.numpy as jnp
from jax.scipy.stats import norm, cauchy
from pathlib import Path
script_dir = Path(__file__).parent

# Load the data from the attached json file
try:
    with open(script_dir/'kidiq.json', 'r') as f:
        raw_data = json.load(f)
except FileNotFoundError:
    raise FileNotFoundError("The file 'kidiq.json' was not found.")

# Prepare data as JAX arrays
# Data block:
# int<lower=0> N;
# vector<lower=0, upper=200>[N] kid_score;
# vector<lower=0, upper=200>[N] mom_iq;
N = raw_data['N']
kid_score = jnp.array(raw_data['kid_score'], dtype=jnp.float32)
mom_iq = jnp.array(raw_data['mom_iq'], dtype=jnp.float32)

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
    Negative Log Posterior (NLP) for the kidscore_momiq model.
    
    Calculates - (log_likelihood + log_prior + log_jacobian_adjustment).
    """
    # 1. Transform parameters (Unconstrained -> Constrained)
    beta = unconstrained_params[:2]
    sigma_unc = unconstrained_params[2]
    
    # Apply constraint transform for sigma
    sigma = jnp.exp(sigma_unc)
    
    # 2. Linear Predictor
    # Stan model: beta[1] + beta[2] * mom_iq
    # Python 0-indexing mapping:
    # beta[1] -> beta[0] (Intercept)
    # beta[2] -> beta[1] (Coefficient for mom_iq)
    mu = beta[0] + beta[1] * mom_iq
    
    # 3. Log Likelihood
    # kid_score ~ normal(mu, sigma)
    log_likelihood = jnp.sum(norm.logpdf(kid_score, loc=mu, scale=sigma))
    
    # 4. Log Prior
    # Stan model: sigma ~ cauchy(0, 2.5)
    # Note: Stan adds the log pdf of the prior on the constrained parameter.
    log_prior = cauchy.logpdf(sigma, loc=0, scale=2.5)
    
    # 5. Jacobian Adjustment
    # For the lower bound constraint sigma = exp(sigma_unc), 
    # the log absolute Jacobian determinant is sigma_unc.
    # This adjusts the probability density for the change of variables.
    log_jacobian = sigma_unc
    
    # Total Log Posterior
    # P(params_unc | data) propto P(data | params) * P(params) * |Jacobian|
    log_posterior = log_likelihood + log_prior + log_jacobian
    
    # Return Negative Log Posterior (minimization target)
    return -log_posterior