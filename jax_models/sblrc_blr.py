import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'sblrc.json', 'r') as f:
        data = json.load(f)
    
    # Handle cases where N or D might be missing but implied by array shapes
    if 'y' in data:
        y = jnp.array(data['y'])
        N = len(y)
    else:
        raise ValueError("Key 'y' not found in JSON data")
        
    if 'X' in data:
        X = jnp.array(data['X'])
        # X should be N x D
        if len(X.shape) == 2:
            D = X.shape[1]
        else:
            # Handle edge case if X is somehow flat or D=1 not represented as 2D list
            D = 1 
            X = X.reshape(N, D)
    else:
        raise ValueError("Key 'X' not found in JSON data")
        
    # If N and D are explicit in JSON, use them (or check consistency)
    if 'N' in data:
        N = data['N']
    if 'D' in data:
        D = data['D']
        
    return {
        'N': N,
        'D': D,
        'X': X,
        'y': y
    }

# Load data globally for easy access in nlp
_DATA = load_data()

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    beta (D) + sigma (1)
    """
    return _DATA['D'] + 1

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    beta (D) + sigma (1)
    """
    return _DATA['D'] + 1

# -----------------------------------------------------------------------------
# 3. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to a dictionary of 
    constrained parameters.
    
    Mapping:
    0..D-1: beta (unconstrained) -> identity
    D:      sigma (lower=0) -> exp transform
    """
    D = _DATA['D']
    
    beta = params_unc[:D]
    sigma_unc = params_unc[D]
    
    # sigma is constrained lower=0, so unconstrained is log(sigma)
    sigma = jnp.exp(sigma_unc)
    
    return {
        "beta": beta,
        "sigma": sigma
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    beta = params_con["beta"]
    sigma = params_con["sigma"]
    
    # Inverse transform for sigma is log
    return jnp.concatenate([beta, jnp.array([jnp.log(sigma)])])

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
    D = _DATA['D']
    
    beta = params_unc[:D]
    sigma_unc = params_unc[D]
    
    sigma = jnp.exp(sigma_unc)
    
    # Log Jacobian for exp transform (y = log(x) -> x = exp(y)): 
    # J = dx/dy = exp(y) = x. 
    # log|J| = log(x) = y = sigma_unc.
    log_jac = sigma_unc
    
    # 2. Priors
    # ---------------------------------------------------
    log_prior = 0.0
    
    # beta ~ normal(0, 10)
    log_prior += jnp.sum(norm.logpdf(beta, loc=0.0, scale=10.0))
    
    # sigma ~ normal(0, 10)
    log_prior += norm.logpdf(sigma, loc=0.0, scale=10.0)
    
    # 3. Likelihood / Model
    # ---------------------------------------------------
    X = _DATA['X']
    y = _DATA['y']
    
    # y ~ normal(X * beta, sigma)
    mu = jnp.dot(X, beta)
    log_lik = jnp.sum(norm.logpdf(y, loc=mu, scale=sigma))
    
    # 4. Total Probability
    # ---------------------------------------------------
    total_log_prob = log_prior + log_lik + log_jac
    
    return -total_log_prob