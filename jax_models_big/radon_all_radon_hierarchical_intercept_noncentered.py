import json
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

def load_radon_data(filename='radon_all.json'):
    """
    Loads the data from the json file.
    Note: If the file is zipped, it should be unzipped first or handled via zipfile.
    Based on the prompt, we assume the file is accessible as 'radon_all.json'.
    """
    with open(script_dir/filename, 'r') as f:
        raw_data = json.load(f)
    
    # Convert to JAX arrays and adjust indices to 0-based
    data = {
        'N': raw_data['N'],
        'J': raw_data['J'],
        'county_idx': jnp.array(raw_data['county_idx'], dtype=int) - 1, # Adjust to 0-based
        'log_uppm': jnp.array(raw_data['log_uppm']),
        'floor_measure': jnp.array(raw_data['floor_measure']),
        'log_radon': jnp.array(raw_data['log_radon'])
    }
    return data

data=load_radon_data()

def constrained_dim():
    """
    Dimensions of constrained parameters:
    alpha_raw (J) + beta (2) + mu_alpha (1) + sigma_alpha (1) + sigma_y (1)
    Total = J + 5
    """
    return data['J'] + 5

def unconstrained_dim():
    """
    Dimensions of unconstrained parameters.
    The constraints (positive) map 1-to-1 to the real line (via log).
    Total = J + 5
    """
    return data['J'] + 5

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to constrained parameters (dict).
    
    Transforms:
    - alpha_raw: Identity
    - beta: Identity
    - mu_alpha: Identity
    - sigma_alpha: exp (for lower=0)
    - sigma_y: exp (for lower=0)
    """
    J = data['J']
    
    # Slice the flat vector
    # Order matches the 'parameters' block in Stan
    alpha_raw = params_unc[:J]
    beta = params_unc[J:J+2]
    mu_alpha = params_unc[J+2]
    sigma_alpha_unc = params_unc[J+3]
    sigma_y_unc = params_unc[J+4]
    
    # Apply constraints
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
    Converts constrained parameters (dict) to unconstrained parameters (flat vector).
    
    Transforms:
    - sigma_alpha: log
    - sigma_y: log
    """
    alpha_raw = params_con['alpha_raw']
    beta = params_con['beta']
    mu_alpha = params_con['mu_alpha']
    sigma_alpha = params_con['sigma_alpha']
    sigma_y = params_con['sigma_y']
    
    # Inverse constraints
    sigma_alpha_unc = jnp.log(sigma_alpha)
    sigma_y_unc = jnp.log(sigma_y)
    
    # Flatten and concatenate
    return jnp.concatenate([
        alpha_raw,
        beta,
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
    beta = params_unc[J:J+2]
    mu_alpha = params_unc[J+2]
    sigma_alpha_unc = params_unc[J+3]
    sigma_y_unc = params_unc[J+4]
    
    # --- 2. Transform to Constrained Space ---
    sigma_alpha = jnp.exp(sigma_alpha_unc)
    sigma_y = jnp.exp(sigma_y_unc)
    
    # --- 3. Transformed Parameters (from Stan block) ---
    # alpha = mu_alpha + sigma_alpha * alpha_raw
    alpha = mu_alpha + sigma_alpha * alpha_raw
    
    # --- 4. Jacobian Adjustment ---
    # For x = exp(y), log|dx/dy| = y.
    log_jac = sigma_alpha_unc + sigma_y_unc
    
    # --- 5. Log Priors ---
    # sigma_alpha ~ normal(0, 1)
    lp_sigma_alpha = norm.logpdf(sigma_alpha, 0, 1)
    
    # sigma_y ~ normal(0, 1)
    lp_sigma_y = norm.logpdf(sigma_y, 0, 1)
    
    # mu_alpha ~ normal(0, 10)
    lp_mu_alpha = norm.logpdf(mu_alpha, 0, 10)
    
    # beta ~ normal(0, 10)
    lp_beta = jnp.sum(norm.logpdf(beta, 0, 10))
    
    # alpha_raw ~ normal(0, 1)
    lp_alpha_raw = jnp.sum(norm.logpdf(alpha_raw, 0, 1))
    
    # --- 6. Log Likelihood ---
    # Stan: muj[n] = alpha[county_idx[n]] + log_uppm[n] * beta[1]
    #       mu[n] = muj[n] + floor_measure[n] * beta[2]
    # Python (0-based indexing for beta):
    #       beta[0] corresponds to Stan beta[1]
    #       beta[1] corresponds to Stan beta[2]
    
    mu = (alpha[data['county_idx']] + 
          data['log_uppm'] * beta[0] + 
          data['floor_measure'] * beta[1])
    
    lp_likelihood = jnp.sum(norm.logpdf(data['log_radon'], mu, sigma_y))
    
    # --- 7. Total Log Posterior ---
    total_lp = (lp_sigma_alpha + lp_sigma_y + lp_mu_alpha + 
                lp_beta + lp_alpha_raw + lp_likelihood + log_jac)
    
    return -total_lp

# --- Example Usage ---
# data = load_radon_data('radon_all.json')
# print(f"Unconstrained Dimension: {unconstrained_dim(data)}")