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
    alpha_raw(J) + beta(1) + mu_alpha(1) + sigma_alpha(1) + sigma_y(1) = J + 4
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
    - alpha_raw: Identity
    - beta: Identity
    - mu_alpha: Identity
    - sigma_alpha: exp(y) (inverse of log for lower=0)
    - sigma_y: exp(y) (inverse of log for lower=0)
    """
    J = data['J']
    
    # Slice the flat vector
    alpha_raw = params_unc[:J]
    beta = params_unc[J]
    mu_alpha = params_unc[J+1]
    sigma_alpha_unc = params_unc[J+2]
    sigma_y_unc = params_unc[J+3]
    
    # Apply constraint transforms
    sigma_alpha = jnp.exp(sigma_alpha_unc)
    sigma_y = jnp.exp(sigma_y_unc)
    
    return {
        'alpha_raw': alpha_raw,
        'beta': beta,
        'mu_alpha': mu_alpha,
        'sigma_alpha': sigma_alpha,
        'sigma_y': sigma_y
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameters (dictionary) into unconstrained ones (flat vector).
    
    Transforms:
    - sigma_alpha: log(x)
    - sigma_y: log(x)
    """
    alpha_raw = params_con['alpha_raw']
    beta = params_con['beta']
    mu_alpha = params_con['mu_alpha']
    sigma_alpha = params_con['sigma_alpha']
    sigma_y = params_con['sigma_y']
    
    # Apply inverse transforms
    sigma_alpha_unc = jnp.log(sigma_alpha)
    sigma_y_unc = jnp.log(sigma_y)
    
    # Flatten and concatenate
    # jnp.atleast_1d ensures scalars are treated as arrays for concatenation
    return jnp.concatenate([
        alpha_raw,
        jnp.atleast_1d(beta),
        jnp.atleast_1d(mu_alpha),
        jnp.atleast_1d(sigma_alpha_unc),
        jnp.atleast_1d(sigma_y_unc)
    ])

def nlp(params_unc):
    """
    Calculates the Negative Log Posterior (NLP) for the unconstrained parameters.
    """
    J = data['J']
    
    # --- 1. Extract Unconstrained Parameters ---
    alpha_raw = params_unc[:J]
    beta = params_unc[J]
    mu_alpha = params_unc[J+1]
    sigma_alpha_unc = params_unc[J+2]
    sigma_y_unc = params_unc[J+3]
    
    # --- 2. Transform to Constrained Space ---
    sigma_alpha = jnp.exp(sigma_alpha_unc)
    sigma_y = jnp.exp(sigma_y_unc)
    
    # --- 3. Transformed Parameter (Non-centered) ---
    # alpha = mu_alpha + sigma_alpha * alpha_raw
    alpha = mu_alpha + sigma_alpha * alpha_raw
    
    # --- 4. Jacobian Adjustment ---
    # For transform x = exp(y), log|dx/dy| = y.
    log_jac = sigma_alpha_unc + sigma_y_unc
    
    # --- 5. Log Priors ---
    # sigma_y ~ normal(0, 1)
    lp_sigma_y = norm.logpdf(sigma_y, 0, 1)
    
    # sigma_alpha ~ normal(0, 1)
    lp_sigma_alpha = norm.logpdf(sigma_alpha, 0, 1)
    
    # mu_alpha ~ normal(0, 10)
    lp_mu_alpha = norm.logpdf(mu_alpha, 0, 10)
    
    # beta ~ normal(0, 10)
    lp_beta = norm.logpdf(beta, 0, 10)
    
    # alpha_raw ~ normal(0, 1)
    lp_alpha_raw = jnp.sum(norm.logpdf(alpha_raw, 0, 1))
    
    # --- 6. Log Likelihood ---
    # Model: log_radon ~ normal(alpha[county_idx] + floor_measure * beta, sigma_y)
    
    mu = alpha[data['county_idx']] + data['floor_measure'] * beta
    
    lp_likelihood = jnp.sum(norm.logpdf(data['log_radon'], mu, sigma_y))
    
    # --- 7. Total Log Posterior ---
    total_lp = (lp_sigma_y + lp_sigma_alpha + lp_mu_alpha + 
                lp_beta + lp_alpha_raw + lp_likelihood + log_jac)
    
    return -total_lp

# --- Example Usage ---
# data = load_radon_data('radon_all.json')
# print(f"Unconstrained Dimension: {unconstrained_dim(data)}")