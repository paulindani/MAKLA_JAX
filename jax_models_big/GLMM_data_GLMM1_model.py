import json
import jax.numpy as jnp
import jax
from jax.scipy.stats import norm, poisson
from pathlib import Path
script_dir = Path(__file__).parent

# --- Load Data ---
with open(script_dir/'GLMM_data.json', 'r') as f:
    raw_data = json.load(f)

# Convert to JAX arrays and adjust indices to 0-based
# Stan uses 1-based indexing, Python uses 0-based.
data = {
    'nobs': raw_data['nobs'],
    'nmis': raw_data['nmis'],
    'nyear': raw_data['nyear'],
    'nsite': raw_data['nsite'],
    'obs': jnp.array(raw_data['obs']),
    'obsyear': jnp.array(raw_data['obsyear']) - 1,
    'obssite': jnp.array(raw_data['obssite']) - 1,
    # Missing data indices are not needed for the posterior of parameters,
    # but we load them for completeness if needed later.
    'misyear': jnp.array(raw_data['misyear']) - 1,
    'missite': jnp.array(raw_data['missite']) - 1
}

# --- Dimension Functions ---

def constrained_dim():
    """
    Returns the total number of scalar elements in the constrained parameters.
    alpha(nsite) + mu_alpha(1) + sd_alpha(1)
    """
    return data['nsite'] + 2

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    The <lower=0, upper=5> constraint maps 1-to-1 to the real line, 
    so the dimension matches the constrained dimension.
    """
    return data['nsite'] + 2

# --- Parameter Transforms ---

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) into constrained ones (dictionary).
    
    Transforms:
    - alpha: Identity
    - mu_alpha: Identity
    - sd_alpha: Scaled sigmoid (lower=0, upper=5)
      x = 0 + (5 - 0) * sigmoid(y)
    """
    nsite = data['nsite']
    
    # Slice the flat vector
    # Order matches Stan 'parameters' block: alpha, mu_alpha, sd_alpha
    alpha = params_unc[:nsite]
    mu_alpha = params_unc[nsite]
    sd_alpha_unc = params_unc[nsite+1]
    
    # Apply constraint transforms
    # sd_alpha: lower=0, upper=5
    sd_alpha = 5.0 * jax.nn.sigmoid(sd_alpha_unc)
    
    return {
        'alpha': alpha,
        'mu_alpha': mu_alpha,
        'sd_alpha': sd_alpha
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameters (dictionary) into unconstrained ones (flat vector).
    
    Transforms:
    - sd_alpha: logit(x / 5)
    """
    alpha = params_con['alpha']
    mu_alpha = params_con['mu_alpha']
    sd_alpha = params_con['sd_alpha']
    
    # Apply inverse transforms
    # y = logit((x - L) / (U - L)) -> logit(sd_alpha / 5.0)
    sd_alpha_unc = jax.scipy.special.logit(sd_alpha / 5.0)
    
    # Flatten and concatenate
    return jnp.concatenate([
        alpha,
        jnp.atleast_1d(mu_alpha),
        jnp.atleast_1d(sd_alpha_unc)
    ])

# --- Negative Log Posterior ---

def nlp(params_unc):
    """
    Calculates the Negative Log Posterior (NLP) for the unconstrained parameters.
    """
    nsite = data['nsite']
    
    # --- 1. Extract Unconstrained Parameters ---
    alpha = params_unc[:nsite]
    mu_alpha = params_unc[nsite]
    sd_alpha_unc = params_unc[nsite+1]
    
    # --- 2. Transform to Constrained Space ---
    # sd_alpha = 5 * sigmoid(sd_alpha_unc)
    sd_alpha = 5.0 * jax.nn.sigmoid(sd_alpha_unc)
    
    # --- 3. Jacobian Adjustment ---
    # For transform x = L + (U - L) * sigmoid(y)
    # log|dx/dy| = log(U-L) + log_sigmoid(y) + log_sigmoid(-y)
    log_jac = (jnp.log(5.0) + 
               jax.nn.log_sigmoid(sd_alpha_unc) + 
               jax.nn.log_sigmoid(-sd_alpha_unc))
    
    # --- 4. Log Priors ---
    
    # mu_alpha ~ normal(0, 10)
    lp_mu_alpha = norm.logpdf(mu_alpha, 0, 10)
    
    # sd_alpha ~ uniform(0, 5) (Implicit)
    # logpdf = log(1/(5-0)) = -log(5)
    lp_sd_alpha = -jnp.log(5.0)
    
    # alpha ~ normal(mu_alpha, sd_alpha)
    lp_alpha = jnp.sum(norm.logpdf(alpha, mu_alpha, sd_alpha))
    
    # --- 5. Log Likelihood ---
    # Model: obs[i] ~ poisson_log(log_lambda[obsyear[i], obssite[i]])
    # Transformed param: log_lambda = rep_matrix(alpha', nyear)
    # This implies log_lambda[t, s] = alpha[s] for all t.
    # Therefore, log_lambda[obsyear[i], obssite[i]] simplifies to alpha[obssite[i]].
    
    # Map alpha to the sites observed in the data
    log_lambda_obs = alpha[data['obssite']]
    
    # Poisson Log Likelihood
    # poisson_log_lpmf(k | lambda_log)
    # In JAX/Scipy, poisson.logpmf takes mu (exp(log_lambda)). 
    # To use log_lambda directly, we use x * log_lambda - exp(log_lambda) - log_factorial(x)
    # Or simply poisson.logpmf(k, jnp.exp(log_lambda))
    
    lp_likelihood = jnp.sum(poisson.logpmf(data['obs'], jnp.exp(log_lambda_obs)))
    
    # --- 6. Total Log Posterior ---
    total_lp = (lp_mu_alpha + lp_sd_alpha + lp_alpha + 
                lp_likelihood + log_jac)
    
    return -total_lp