import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

def load_radon_data(filename='radon_mod.json'):
    """
    Loads the data from the json file and prepares it for JAX.
    """
    with open(script_dir/filename, 'r') as f:
        raw_data = json.load(f)
    
    data = {
        'N': raw_data['N'],
        'J': raw_data['J'],
        # Convert 1-based Stan indices to 0-based Python indices
        'county': jnp.array(raw_data['county'], dtype=int) - 1, # 'county' in json corresponds to 'county' in Stan
        'y': jnp.array(raw_data['y']) # 'y' in json corresponds to 'y' in Stan
    }
    return data

data=load_radon_data()

def constrained_dim():
    """
    Returns the total number of scalar elements in the constrained parameters.
    a(J) + mu_a(1) + sigma_a(1) + sigma_y(1) = J + 3
    """
    return data['J'] + 3

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    The constraints map 1-to-1 to the real line, so the dimension 
    matches the constrained dimension.
    """
    return data['J'] + 3

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) into constrained ones (dictionary).
    
    Transforms:
    - a: Identity
    - mu_a: Identity
    - sigma_a: logit transform scaled to [0, 100]
      (Stan: lower=L, upper=U -> x = L + (U-L) * inv_logit(y))
    - sigma_y: logit transform scaled to [0, 100]
    """
    J = data['J']
    
    # Slice the flat vector
    a = params_unc[:J]
    mu_a = params_unc[J]
    sigma_a_unc = params_unc[J+1]
    sigma_y_unc = params_unc[J+2]
    
    # Apply constraint transforms (lower=0, upper=100)
    # x = 0 + (100 - 0) * inv_logit(y) = 100 * sigmoid(y)
    sigma_a = 100.0 * jax.nn.sigmoid(sigma_a_unc)
    sigma_y = 100.0 * jax.nn.sigmoid(sigma_y_unc)
    
    return {
        'a': a,
        'mu_a': mu_a,
        'sigma_a': sigma_a,
        'sigma_y': sigma_y
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameters (dictionary) into unconstrained ones (flat vector).
    
    Transforms:
    - sigma_a: logit((x - L) / (U - L))
    - sigma_y: logit((x - L) / (U - L))
    """
    a = params_con['a']
    mu_a = params_con['mu_a']
    sigma_a = params_con['sigma_a']
    sigma_y = params_con['sigma_y']
    
    # Apply inverse transforms (lower=0, upper=100)
    # y = logit(x / 100)
    sigma_a_unc = jax.scipy.special.logit(sigma_a / 100.0)
    sigma_y_unc = jax.scipy.special.logit(sigma_y / 100.0)
    
    # Flatten and concatenate
    return jnp.concatenate([
        a,
        jnp.atleast_1d(mu_a),
        jnp.atleast_1d(sigma_a_unc),
        jnp.atleast_1d(sigma_y_unc)
    ])

def nlp(params_unc):
    """
    Calculates the Negative Log Posterior (NLP) for the unconstrained parameters.
    """
    J = data['J']
    
    # --- 1. Extract Unconstrained Parameters ---
    a = params_unc[:J]
    mu_a = params_unc[J]
    sigma_a_unc = params_unc[J+1]
    sigma_y_unc = params_unc[J+2]
    
    # --- 2. Transform to Constrained Space ---
    # sigma_a = 100 * sigmoid(sigma_a_unc)
    sigma_a = 100.0 * jax.nn.sigmoid(sigma_a_unc)
    sigma_y = 100.0 * jax.nn.sigmoid(sigma_y_unc)
    
    # --- 3. Jacobian Adjustment ---
    # For transform x = L + (U - L) * inv_logit(y)
    # log|dx/dy| = log(U-L) + log(inv_logit(y)) + log(1 - inv_logit(y))
    #            = log(U-L) + log_sigmoid(y) + log_sigmoid(-y)
    
    log_jac_sigma_a = (jnp.log(100.0) + 
                       jax.nn.log_sigmoid(sigma_a_unc) + 
                       jax.nn.log_sigmoid(-sigma_a_unc))
                       
    log_jac_sigma_y = (jnp.log(100.0) + 
                       jax.nn.log_sigmoid(sigma_y_unc) + 
                       jax.nn.log_sigmoid(-sigma_y_unc))
                       
    log_jac = log_jac_sigma_a + log_jac_sigma_y
    
    # --- 4. Log Priors ---
    # mu_a ~ normal(0, 1)
    lp_mu_a = norm.logpdf(mu_a, 0, 1)
    
    # Stan model doesn't specify explicit priors for sigma_a and sigma_y inside the 'model' block
    # other than the constraints <lower=0, upper=100>.
    # Implicitly, this is a uniform prior on [0, 100].
    # log(1/100) for each. This is a constant, but we can include it or drop it.
    # We'll drop constant additive terms often, but for correctness with Stan's target:
    lp_sigma_a = -jnp.log(100.0) 
    lp_sigma_y = -jnp.log(100.0)
    
    # a ~ normal(mu_a, sigma_a)
    lp_a = jnp.sum(norm.logpdf(a, mu_a, sigma_a))
    
    # --- 5. Log Likelihood ---
    # y ~ normal(y_hat, sigma_y)
    # y_hat[i] = a[county[i]]
    
    y_hat = a[data['county']]
    lp_likelihood = jnp.sum(norm.logpdf(data['y'], y_hat, sigma_y))
    
    # --- 6. Total Log Posterior ---
    total_lp = (lp_mu_a + lp_sigma_a + lp_sigma_y + 
                lp_a + lp_likelihood + log_jac)
    
    return -total_lp

# --- Example Usage ---
# import jax
# data = load_radon_data('radon_mod.json')
# print(f"Unconstrained Dimension: {unconstrained_dim(data)}")