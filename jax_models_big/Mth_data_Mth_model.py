import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.scipy.special import logit, expit, logsumexp
from pathlib import Path
script_dir = Path(__file__).parent

# --- 1. Load Data into Global Variable ---
with open(script_dir/'Mth_data.json', 'r') as f:
    data = json.load(f)

# The json contains 'y'. We derive M and T.
data['y'] = jnp.array(data['y']) # Shape [M, T]
data['M'] = data['y'].shape[0]
data['T'] = data['y'].shape[1]

# --- 2. Dimension Functions ---

def constrained_dim():
    """
    Returns the total number of scalar elements in the constrained parameters.
    omega(1) + mean_p(T) + sigma(1) + eps_raw(M)
    """
    return 1 + data['T'] + 1 + data['M']

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    Constraints are bounds (lower, upper), so dimension is preserved.
    """
    return 1 + data['T'] + 1 + data['M']

# --- 3. Transform Functions ---

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) into constrained ones (dictionary).
    
    Transforms:
    - omega (0, 1): sigmoid(x)
    - mean_p (0, 1) vector[T]: sigmoid(x)
    - sigma (0, 5): 5 * sigmoid(x)
    - eps_raw: Identity
    """
    M = data['M']
    T = data['T']
    
    idx = 0
    
    # omega
    omega_unc = params_unc[idx]
    idx += 1
    
    # mean_p (vector T)
    mean_p_unc = params_unc[idx : idx+T]
    idx += T
    
    # sigma
    sigma_unc = params_unc[idx]
    idx += 1
    
    # eps_raw (vector M)
    eps_raw = params_unc[idx : idx+M]
    idx += M
    
    # Apply transforms
    omega = jax.nn.sigmoid(omega_unc)
    mean_p = jax.nn.sigmoid(mean_p_unc)
    sigma = 5.0 * jax.nn.sigmoid(sigma_unc)
    
    return {
        'omega': omega,
        'mean_p': mean_p,
        'sigma': sigma,
        'eps_raw': eps_raw
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameters (dictionary) into unconstrained ones (flat vector).
    
    Transforms:
    - omega: logit(x)
    - mean_p: logit(x)
    - sigma: logit(x / 5)
    """
    omega = params_con['omega']
    mean_p = params_con['mean_p']
    sigma = params_con['sigma']
    eps_raw = params_con['eps_raw']
    
    # Inverse transforms
    omega_unc = logit(omega)
    mean_p_unc = logit(mean_p)
    sigma_unc = logit(sigma / 5.0)
    
    # Concatenate
    return jnp.concatenate([
        jnp.atleast_1d(omega_unc),
        mean_p_unc,
        jnp.atleast_1d(sigma_unc),
        eps_raw
    ])

# --- 4. Negative Log Posterior (NLP) ---

def nlp(params_unc):
    """
    Calculates the Negative Log Posterior (NLP) for the unconstrained parameters.
    Uses global 'data'.
    """
    M = data['M']
    T = data['T']
    y_data = data['y'] # Shape [M, T]
    
    # --- Extract Unconstrained Parameters ---
    idx = 0
    omega_unc = params_unc[idx]; idx += 1
    mean_p_unc = params_unc[idx : idx+T]; idx += T
    sigma_unc = params_unc[idx]; idx += 1
    eps_raw = params_unc[idx : idx+M]; idx += M
    
    # --- Transform to Constrained Space & Jacobian ---
    # 1. omega ~ Uniform(0, 1) -> logit
    omega = jax.nn.sigmoid(omega_unc)
    # log|dx/dy| = log_sigmoid(y) + log_sigmoid(-y)
    log_jac_omega = jax.nn.log_sigmoid(omega_unc) + jax.nn.log_sigmoid(-omega_unc)
    
    # 2. mean_p ~ Uniform(0, 1) -> logit (Vector T)
    # mean_p = sigmoid(mean_p_unc)
    # Stan uses transformed parameter mean_lp = logit(mean_p).
    # logit(sigmoid(x)) = x. So mean_lp is just mean_p_unc.
    mean_lp = mean_p_unc
    # Jacobian for mean_p transform
    log_jac_mean_p = jnp.sum(jax.nn.log_sigmoid(mean_p_unc) + jax.nn.log_sigmoid(-mean_p_unc))
    
    # 3. sigma ~ Uniform(0, 5) -> logit scaled
    sigma = 5.0 * jax.nn.sigmoid(sigma_unc)
    # log|dx/dy| = log(5) + log_sigmoid(y) + log_sigmoid(-y)
    log_jac_sigma = jnp.log(5.0) + jax.nn.log_sigmoid(sigma_unc) + jax.nn.log_sigmoid(-sigma_unc)
    
    # Total Jacobian
    log_jac = log_jac_omega + log_jac_mean_p + log_jac_sigma
    
    # --- Transformed Parameters ---
    # eps = sigma * eps_raw (Vector M)
    eps = sigma * eps_raw
    
    # logit_p[i, j] = mean_lp[j] + eps[i]
    # Broadcasting: mean_lp [T], eps [M] -> [M, T]
    # logit_p = mean_lp[None, :] + eps[:, None]
    logit_p = mean_lp[None, :] + eps[:, None]
    
    # --- Log Priors ---
    # eps_raw ~ normal(0, 1)
    lp_eps_raw = jnp.sum(norm.logpdf(eps_raw, 0, 1))
    
    # Implicit priors for bounds:
    # omega ~ U(0,1) -> 0
    # mean_p ~ U(0,1) -> 0
    # sigma ~ U(0,5) -> log(1/5) = -log(5)
    lp_priors_const = -jnp.log(5.0)
    
    # --- Log Likelihood ---
    
    # Compute log probability of the capture history y[i] given parameters
    # sum over occasions j: bernoulli_logit_lpmf(y[i,j] | logit_p[i,j])
    
    # Element-wise log probabilities
    # log(p) if y=1, log(1-p) if y=0
    log_prob_elements = (y_data * jax.nn.log_sigmoid(logit_p) + 
                         (1 - y_data) * jax.nn.log_sigmoid(-logit_p))
    
    # Sum over T columns to get history probability per individual
    log_lik_history = jnp.sum(log_prob_elements, axis=1) # Shape [M]
    
    # Check if observed (sum(y[i]) > 0)
    s = jnp.sum(y_data, axis=1)
    is_observed = s > 0
    
    # Case 1: z[i] = 1 (Animal exists in population)
    # log(omega) + P(y | exists)
    ll_z1 = jnp.log(omega) + log_lik_history
    
    # Case 2: z[i] = 0 (Animal does not exist)
    # log(1 - omega)
    # This is only possible if y is all zeros. If y has any 1s, z MUST be 1.
    ll_z0 = jnp.log(1.0 - omega)
    
    # Mixture:
    # If observed: contribution is ll_z1
    # If unobserved (y=000): contribution is log_sum_exp(ll_z1, ll_z0)
    
    ll_unobserved_mixture = jnp.logaddexp(ll_z1, ll_z0)
    
    # Select using mask
    # jnp.where(condition, x, y)
    log_lik_per_individual = jnp.where(is_observed, ll_z1, ll_unobserved_mixture)
    
    lp_likelihood = jnp.sum(log_lik_per_individual)
    
    # --- Total Log Posterior ---
    total_lp = (lp_eps_raw + lp_priors_const + 
                lp_likelihood + log_jac)
    
    return -total_lp