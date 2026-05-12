import json
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

def load_radon_data(filename='radon_all.json'):
    """
    Loads the data from the json file and prepares it for JAX.
    """
    with open(script_dir/filename, 'r') as f:
        raw_data = json.load(f)
    
    data = {
        'N': raw_data['N'],
        'J': raw_data['J'],
        # Convert 1-based Stan indices to 0-based Python indices
        'county_idx': jnp.array(raw_data['county_idx'], dtype=int) - 1,
        'floor_measure': jnp.array(raw_data['floor_measure']),
        'log_radon': jnp.array(raw_data['log_radon'])
    }
    return data

data=load_radon_data()

def constrained_dim():
    """
    Returns the total number of scalar elements in the constrained parameters.
    alpha(1) + beta_raw(J) + mu_beta(1) + sigma_beta(1) + sigma_y(1) = J + 4
    """
    return data['J'] + 4

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    The <lower=0> constraints map 1-to-1 to the real line, so the dimension 
    matches the constrained dimension.
    """
    return data['J'] + 4

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) into constrained ones (dictionary).
    
    Transforms:
    - alpha: Identity
    - beta_raw: Identity
    - mu_beta: Identity
    - sigma_beta: exp(y) (inverse of log for lower=0)
    - sigma_y: exp(y) (inverse of log for lower=0)
    """
    J = data['J']
    
    # Slice the flat vector
    alpha = params_unc[0]
    beta_raw = params_unc[1:1+J]
    mu_beta = params_unc[1+J]
    sigma_beta_unc = params_unc[1+J+1]
    sigma_y_unc = params_unc[1+J+2]
    
    # Apply constraint transforms
    sigma_beta = jnp.exp(sigma_beta_unc)
    sigma_y = jnp.exp(sigma_y_unc)
    
    return {
        'alpha': alpha,
        'beta_raw': beta_raw,
        'mu_beta': mu_beta,
        'sigma_beta': sigma_beta,
        'sigma_y': sigma_y
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameters (dictionary) into unconstrained ones (flat vector).
    
    Transforms:
    - sigma_beta: log(x)
    - sigma_y: log(x)
    """
    alpha = params_con['alpha']
    beta_raw = params_con['beta_raw']
    mu_beta = params_con['mu_beta']
    sigma_beta = params_con['sigma_beta']
    sigma_y = params_con['sigma_y']
    
    # Apply inverse transforms
    sigma_beta_unc = jnp.log(sigma_beta)
    sigma_y_unc = jnp.log(sigma_y)
    
    # Flatten and concatenate
    return jnp.concatenate([
        jnp.atleast_1d(alpha),
        beta_raw,
        jnp.atleast_1d(mu_beta),
        jnp.atleast_1d(sigma_beta_unc),
        jnp.atleast_1d(sigma_y_unc)
    ])

def nlp(params_unc):
    """
    Calculates the Negative Log Posterior (NLP) for the unconstrained parameters.
    """
    J = data['J']
    
    # --- 1. Extract Unconstrained Parameters ---
    alpha = params_unc[0]
    beta_raw = params_unc[1:1+J]
    mu_beta = params_unc[1+J]
    sigma_beta_unc = params_unc[1+J+1]
    sigma_y_unc = params_unc[1+J+2]
    
    # --- 2. Transform to Constrained Space ---
    sigma_beta = jnp.exp(sigma_beta_unc)
    sigma_y = jnp.exp(sigma_y_unc)
    
    # --- 3. Transformed Parameter (Non-centered) ---
    # beta = mu_beta + sigma_beta * beta_raw
    beta = mu_beta + sigma_beta * beta_raw
    
    # --- 4. Jacobian Adjustment ---
    # For transform x = exp(y), log|dx/dy| = y.
    log_jac = sigma_beta_unc + sigma_y_unc
    
    # --- 5. Log Priors ---
    # sigma_y ~ normal(0, 1)
    lp_sigma_y = norm.logpdf(sigma_y, 0, 1)
    
    # sigma_beta ~ normal(0, 1)
    lp_sigma_beta = norm.logpdf(sigma_beta, 0, 1)
    
    # mu_beta ~ normal(0, 10)
    lp_mu_beta = norm.logpdf(mu_beta, 0, 10)
    
    # alpha ~ normal(0, 10)
    lp_alpha = norm.logpdf(alpha, 0, 10)
    
    # beta_raw ~ normal(0, 1)
    lp_beta_raw = jnp.sum(norm.logpdf(beta_raw, 0, 1))
    
    # --- 6. Log Likelihood ---
    # Model: log_radon ~ normal(mu, sigma_y)
    # mu[n] = alpha + floor_measure[n] * beta[county_idx[n]]
    
    mu = alpha + data['floor_measure'] * beta[data['county_idx']]
    
    lp_likelihood = jnp.sum(norm.logpdf(data['log_radon'], mu, sigma_y))
    
    # --- 7. Total Log Posterior ---
    total_lp = (lp_sigma_y + lp_sigma_beta + lp_mu_beta + 
                lp_alpha + lp_beta_raw + lp_likelihood + log_jac)
    
    return -total_lp

# --- Example Usage ---
# data = load_radon_data('radon_all.json')
# print(f"Unconstrained Dimension: {unconstrained_dim(data)}")