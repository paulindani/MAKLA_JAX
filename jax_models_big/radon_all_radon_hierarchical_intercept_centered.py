import json
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

def load_radon_data(filename='radon_all.json'):
    """Loads the data from the json file and converts lists to JAX arrays."""
    with open(script_dir/filename, 'r') as f:
        raw_data = json.load(f)
    
    data = {
        'N': raw_data['N'],
        'J': raw_data['J'],
        'county_idx': jnp.array(raw_data['county_idx'], dtype=int),
        'log_uppm': jnp.array(raw_data['log_uppm']),
        'floor_measure': jnp.array(raw_data['floor_measure']),
        'log_radon': jnp.array(raw_data['log_radon'])
    }
    return data

data=load_radon_data()

def constrained_dim():
    """
    Outputs the total number of scalar elements in the constrained parameters.
    alpha(J) + beta(2) + mu_alpha(1) + sigma_alpha(1) + sigma_y(1) = J + 5
    """
    return data['J'] + 5

def unconstrained_dim():
    """
    Outputs the dimension of the unconstrained parameter vector.
    The constraints (positive) map 1-to-1 with the real line, so the dimension is J + 5.
    """
    return data['J'] + 5

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) into constrained ones (dictionary).
    """
    J = data['J']
    
    # Slice the flat vector
    # 1. alpha (vector[J])
    alpha = params_unc[:J]
    
    # 2. beta (vector[2])
    beta = params_unc[J:J+2]
    
    # 3. mu_alpha (real)
    mu_alpha = params_unc[J+2]
    
    # 4. sigma_alpha (real<lower=0>) -> transform: exp
    sigma_alpha_unc = params_unc[J+3]
    sigma_alpha = jnp.exp(sigma_alpha_unc)
    
    # 5. sigma_y (real<lower=0>) -> transform: exp
    sigma_y_unc = params_unc[J+4]
    sigma_y = jnp.exp(sigma_y_unc)
    
    return {
        'alpha': alpha,
        'beta': beta,
        'mu_alpha': mu_alpha,
        'sigma_alpha': sigma_alpha,
        'sigma_y': sigma_y
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameters (dictionary) into unconstrained ones (flat vector).
    """
    alpha = params_con['alpha']
    beta = params_con['beta']
    mu_alpha = params_con['mu_alpha']
    sigma_alpha = params_con['sigma_alpha']
    sigma_y = params_con['sigma_y']
    
    # Inverse transforms
    # for <lower=0>, unconstrained = log(constrained)
    sigma_alpha_unc = jnp.log(sigma_alpha)
    sigma_y_unc = jnp.log(sigma_y)
    
    # Flatten and concatenate
    # Ensure scalars are 1D for concatenation
    return jnp.concatenate([
        alpha,
        beta,
        jnp.atleast_1d(mu_alpha),
        jnp.atleast_1d(sigma_alpha_unc),
        jnp.atleast_1d(sigma_y_unc)
    ])

def nlp(params_unc):
    """
    Calculates the Negative Log Posterior (NLP) for the unconstrained parameters.
    Includes the Jacobian adjustment for the constraint transforms.
    """
    J = data['J']
    
    # --- Extract Parameters ---
    alpha = params_unc[:J]
    beta = params_unc[J:J+2]
    mu_alpha = params_unc[J+2]
    sigma_alpha_unc = params_unc[J+3]
    sigma_y_unc = params_unc[J+4]
    
    # --- Transform Constrained Parameters ---
    sigma_alpha = jnp.exp(sigma_alpha_unc)
    sigma_y = jnp.exp(sigma_y_unc)
    
    # --- Jacobian Adjustment ---
    # For transform x = exp(y), Jacobian is exp(y) = x.
    # Log Jacobian is log(x) = y (the unconstrained value).
    log_jac = sigma_alpha_unc + sigma_y_unc
    
    # --- Log Priors ---
    # sigma_alpha ~ normal(0, 1)
    lp_sigma_alpha = norm.logpdf(sigma_alpha, 0, 1)
    
    # sigma_y ~ normal(0, 1)
    lp_sigma_y = norm.logpdf(sigma_y, 0, 1)
    
    # mu_alpha ~ normal(0, 10)
    lp_mu_alpha = norm.logpdf(mu_alpha, 0, 10)
    
    # beta ~ normal(0, 10)
    # beta is a vector, so we sum the logpdfs
    lp_beta = jnp.sum(norm.logpdf(beta, 0, 10))
    
    # alpha ~ normal(mu_alpha, sigma_alpha)
    lp_alpha = jnp.sum(norm.logpdf(alpha, mu_alpha, sigma_alpha))
    
    # --- Log Likelihood ---
    # Stan Model:
    # muj[n] = alpha[county_idx[n]] + log_uppm[n] * beta[1];
    # mu[n] = muj[n] + floor_measure[n] * beta[2];
    # Note: Stan indices are 1-based, Python are 0-based.
    # beta[1] (Stan) -> beta[0] (Python)
    # beta[2] (Stan) -> beta[1] (Python)
    
    county_indices = data['county_idx'] - 1
    
    # Vectorized calculation of mu
    mu = (alpha[county_indices] + 
          data['log_uppm'] * beta[0] + 
          data['floor_measure'] * beta[1])
    
    lp_likelihood = jnp.sum(norm.logpdf(data['log_radon'], mu, sigma_y))
    
    # --- Total Log Posterior ---
    total_lp = (lp_sigma_alpha + lp_sigma_y + lp_mu_alpha + 
                lp_beta + lp_alpha + lp_likelihood + log_jac)
    
    return -total_lp

# # --- Execution ---
# # Load the data
# data = load_radon_data('radon_all.json')

# # Print dimensions
# print(f"Constrained Dimension: {constrained_dim(data)}")
# print(f"Unconstrained Dimension: {unconstrained_dim(data)}")