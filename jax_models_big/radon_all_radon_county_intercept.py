import jax.numpy as jnp
from jax.scipy.stats import norm
import zipfile
import json
import os
from pathlib import Path
script_dir = Path(__file__).parent

# --- 1. Load Data ---
def load_radon_data(json_filename='radon_all.json'):

    # Load JSON
    with open(script_dir/json_filename, 'r') as f:
        raw_data = json.load(f)
        
    # Convert lists to JAX arrays and ensure correct types
    data = {
        'N': raw_data['N'],
        'J': raw_data['J'],
        'county_idx': jnp.array(raw_data['county_idx'], dtype=int),
        'floor_measure': jnp.array(raw_data['floor_measure']),
        'log_radon': jnp.array(raw_data['log_radon'])
    }
    return data

# Load the data
# Note: Ensure 'radon_all.json.zip' is in the current directory
data = load_radon_data()

# --- 2. Dimension Functions ---
def constrained_dim():
    """
    Outputs the dimension of the constrained parameters (flattened).
    alpha (J) + beta (1) + sigma_y (1)
    """
    return data['J'] + 2

def unconstrained_dim():
    """
    Outputs the dimension of the unconstrained parameters.
    The <lower=0> constraint maps 1-to-1 to the real line, so dimension is preserved.
    """
    return data['J'] + 2

# --- 3. Transform Functions ---
def constrain_params(params_unc):
    """
    Converts unconstrained parameters (vector) into constrained ones (dict).
    
    Mapping:
    - alpha: Identity
    - beta: Identity
    - sigma_y: exp(y) (inverse of log transform for lower=0)
    """
    J = data['J']
    
    # Slice the vector
    # alpha takes the first J elements
    alpha = params_unc[:J]
    # beta is the next element
    beta = params_unc[J]
    # sigma_y_unc is the last element
    sigma_y_unc = params_unc[J+1]
    
    # Apply constraint transform: exp() for lower=0
    sigma_y = jnp.exp(sigma_y_unc)
    
    return {
        'alpha': alpha,
        'beta': beta,
        'sigma_y': sigma_y
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameters (dict) into unconstrained ones (vector).
    
    Mapping:
    - alpha: Identity
    - beta: Identity
    - sigma_y: log(x) (transform for lower=0)
    """
    alpha = params_con['alpha']
    beta = params_con['beta']
    sigma_y = params_con['sigma_y']
    
    # Apply inverse constraint transform: log() for lower=0
    sigma_y_unc = jnp.log(sigma_y)
    
    # Concatenate into a single vector
    # jnp.atleast_1d ensures scalars are treated as 1-element vectors for concatenation
    return jnp.concatenate([
        alpha,
        jnp.atleast_1d(beta),
        jnp.atleast_1d(sigma_y_unc)
    ])

# --- 4. Negative Log Posterior (NLP) ---
def nlp(params_unc):
    """
    Calculates the negative log posterior for the unconstrained parameters.
    Includes the log Jacobian adjustment for the constraint transforms.
    """
    J = data['J']
    
    # --- Extract and Transform Parameters ---
    alpha = params_unc[:J]
    beta = params_unc[J]
    sigma_y_unc = params_unc[J+1]
    
    # Transform sigma_y
    sigma_y = jnp.exp(sigma_y_unc)
    
    # --- Jacobian Adjustment ---
    # For transform x = exp(y), Jacobian is exp(y) = x.
    # Log Jacobian is log(x) = y (i.e., sigma_y_unc).
    log_jac = sigma_y_unc
    
    # --- Log Priors ---
    # sigma_y ~ normal(0, 1)
    lp_sigma = norm.logpdf(sigma_y, 0.0, 1.0)
    
    # alpha ~ normal(0, 10)
    lp_alpha = jnp.sum(norm.logpdf(alpha, 0.0, 10.0))
    
    # beta ~ normal(0, 10)
    lp_beta = norm.logpdf(beta, 0.0, 10.0)
    
    # --- Log Likelihood ---
    # Model: log_radon ~ normal(mu, sigma_y)
    # mu[n] = alpha[county_idx[n]] + beta * floor_measure[n]
    
    # Note: Stan uses 1-based indexing for county_idx, so we subtract 1 for Python/JAX
    county_indices = data['county_idx'] - 1
    mu = alpha[county_indices] + beta * data['floor_measure']
    
    lp_likelihood = jnp.sum(norm.logpdf(data['log_radon'], mu, sigma_y))
    
    # --- Total Log Posterior ---
    log_posterior = lp_sigma + lp_alpha + lp_beta + lp_likelihood + log_jac
    
    # Return Negative Log Posterior
    return -log_posterior