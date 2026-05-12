import json
import jax.numpy as jnp
from jax import scipy as jsp
from pathlib import Path
script_dir = Path(__file__).parent
# --- Load and Preprocess Data ---

with open(script_dir/'earnings.json', 'r') as f:
    data = json.load(f)

# Extract raw data matching the Stan 'data' block
# N is provided in the JSON
N = data['N']
earn = jnp.array(data['earn'])
# height is vector[N]
height = jnp.array(data['height'])

# Replicate the 'transformed data' block from Stan
# vector[N] log_earn;
# log_earn = log(earn);
log_earn = jnp.log(earn)


# --- Dimension Functions ---

def constrained_dim():
    """
    Outputs the dimension of the constrained parameters.
    beta (vector[2]) + sigma (real) = 3 parameters.
    """
    return 3

def unconstrained_dim():
    """
    Outputs the dimension of the unconstrained parameters.
    beta (2) + log(sigma) (1) = 3 parameters.
    """
    return 3


# --- Transform Functions ---
# Parameters from Stan model:
#   beta: vector[2] (unconstrained)
#   sigma: real<lower=0> (constrained, transform = log)

def unconstrain_params(constrained_params):
    """
    Converts constrained parameters into unconstrained ones.
    
    Args:
        constrained_params (dict): Dictionary containing:
            'beta': array-like of shape (2,)
            'sigma': scalar or array-like of shape (1,)
            
    Returns:
        jnp.array: Flat array of unconstrained parameters.
    """
    beta = jnp.array(constrained_params['beta'])
    sigma = jnp.array(constrained_params['sigma'])
    
    # Transform for lower bound 0: y = log(x)
    # Reference: https://mc-stan.org/docs/reference-manual/transforms.html
    log_sigma = jnp.log(sigma)
    
    # Ensure log_sigma is 1D for concatenation if it's a scalar
    if log_sigma.ndim == 0:
        log_sigma = jnp.expand_dims(log_sigma, 0)
        
    return jnp.concatenate([beta, log_sigma])

def constrain_params(unconstrained_params):
    """
    Converts unconstrained parameters into constrained ones.
    
    Args:
        unconstrained_params (jnp.array): Flat array of shape (3,).
        
    Returns:
        dict: Dictionary with keys 'beta' and 'sigma'.
    """
    # Slice the flat vector
    # beta corresponds to the first 2 elements
    beta = unconstrained_params[:2]
    
    # log_sigma is the last element
    log_sigma = unconstrained_params[2]
    
    # Inverse transform for lower bound 0: x = exp(y)
    sigma = jnp.exp(log_sigma)
    
    return {
        'beta': beta,
        'sigma': sigma
    }


# --- Negative Log Posterior ---

def nlp(unconstrained_params):
    """
    Calculates the Negative Log Posterior (NLP) on the unconstrained space.
    This includes the log-likelihood of the data and the log-Jacobian determinant
    of the inverse parameter transformation.
    
    Args:
        unconstrained_params (jnp.array): Flat array of dimension unconstrained_dim().
        
    Returns:
        float: The negative log posterior value.
    """
    # 1. Unpack parameters (Constrain)
    # beta is unconstrained
    beta = unconstrained_params[:2]
    
    # log_sigma is the unconstrained parameter for sigma
    log_sigma = unconstrained_params[2]
    
    # Transform back to constrained space for the model
    sigma = jnp.exp(log_sigma)
    
    # 2. Reconstruct the linear model (mu)
    # Model: log_earn ~ normal(beta[1] + beta[2] * height, sigma);
    # Python 0-based indexing:
    # beta[0] -> Intercept
    # beta[1] -> Coefficient for height
    mu = beta[0] + beta[1] * height
    
    # 3. Calculate Log Likelihood
    # sum( log( p(y | theta) ) )
    # Note: Target is log_earn
    log_lik = jnp.sum(jsp.stats.norm.logpdf(log_earn, loc=mu, scale=sigma))
    
    # 4. Calculate Log Jacobian Adjustment
    # For sigma = exp(log_sigma), Jacobian dx/dy = exp(log_sigma) = sigma.
    # Log Jacobian = log(sigma) = log_sigma.
    log_jacobian = log_sigma
    
    # Total Log Probability = Log Likelihood + Log Jacobian
    # (Assuming flat priors on beta and sigma in constrained space)
    total_log_prob = log_lik + log_jacobian
    
    # Return Negative Log Posterior
    return -total_log_prob