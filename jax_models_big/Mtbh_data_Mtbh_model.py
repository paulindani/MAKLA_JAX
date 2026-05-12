import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.scipy.special import logit, expit, logsumexp
from pathlib import Path
script_dir = Path(__file__).parent
# --- 1. Load Data into Global Variable ---
with open(script_dir/'Mtbh_data.json', 'r') as f:
    data = json.load(f)

# Convert list data to JAX arrays
# y is [M, T]
data['y'] = jnp.array(data['y'])

# --- 2. Dimension Functions ---
def constrained_dim():
    """
    Returns the total number of scalar elements in the constrained parameters.
    omega(1) + mean_p(T) + gamma(1) + sigma(1) + eps_raw(M)
    """
    return 1 + data['T'] + 1 + 1 + data['M']

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    Constraints are bounds (lower, upper), so dimension is preserved.
    """
    return 1 + data['T'] + 1 + 1 + data['M']

# --- 3. Transform Functions ---
def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) into constrained ones (dictionary).
    
    Transforms:
    - omega (0, 1): sigmoid(x)
    - mean_p (0, 1): sigmoid(x)
    - gamma: Identity
    - sigma (0, 3): 3 * sigmoid(x)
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
    
    # gamma
    gamma = params_unc[idx]
    idx += 1
    
    # sigma
    sigma_unc = params_unc[idx]
    idx += 1
    
    # eps_raw (vector M)
    eps_raw = params_unc[idx : idx+M]
    idx += M
    
    # Apply transforms
    omega = jax.nn.sigmoid(omega_unc)
    mean_p = jax.nn.sigmoid(mean_p_unc)
    sigma = 3.0 * jax.nn.sigmoid(sigma_unc)
    
    return {
        'omega': omega,
        'mean_p': mean_p,
        'gamma': gamma,
        'sigma': sigma,
        'eps_raw': eps_raw
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameters (dictionary) into unconstrained ones (flat vector).
    
    Transforms:
    - omega: logit(x)
    - mean_p: logit(x)
    - sigma: logit(x / 3)
    """
    omega = params_con['omega']
    mean_p = params_con['mean_p']
    gamma = params_con['gamma']
    sigma = params_con['sigma']
    eps_raw = params_con['eps_raw']
    
    # Inverse transforms
    omega_unc = logit(omega)
    mean_p_unc = logit(mean_p)
    sigma_unc = logit(sigma / 3.0)
    
    # Concatenate
    return jnp.concatenate([
        jnp.atleast_1d(omega_unc),
        mean_p_unc,
        jnp.atleast_1d(gamma),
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
    gamma = params_unc[idx]; idx += 1
    sigma_unc = params_unc[idx]; idx += 1
    eps_raw = params_unc[idx : idx+M]; idx += M
    
    # --- Transform to Constrained Space ---
    omega = jax.nn.sigmoid(omega_unc)
    mean_p = jax.nn.sigmoid(mean_p_unc) # Used? Stan uses logit(mean_p) which is mean_p_unc
    sigma = 3.0 * jax.nn.sigmoid(sigma_unc)
    
    # --- Jacobian Adjustment ---
    # log|dx/dy| for logistic based transforms
    
    # omega (0, 1)
    log_jac = jax.nn.log_sigmoid(omega_unc) + jax.nn.log_sigmoid(-omega_unc)
    
    # mean_p (0, 1) vector
    log_jac += jnp.sum(jax.nn.log_sigmoid(mean_p_unc) + jax.nn.log_sigmoid(-mean_p_unc))
    
    # sigma (0, 3)
    log_jac += jnp.log(3.0) + jax.nn.log_sigmoid(sigma_unc) + jax.nn.log_sigmoid(-sigma_unc)
    
    # --- Transformed Parameters ---
    # eps = sigma * eps_raw
    eps = sigma * eps_raw
    
    # alpha = logit(mean_p)
    # Since mean_p = sigmoid(mean_p_unc), alpha is just mean_p_unc.
    alpha = mean_p_unc
    
    # Construct logit_p matrix [M, T]
    # Stan logic:
    # logit_p[ : , 1] = alpha[1] + eps;  (Stan index 1 -> Python 0)
    # logit_p[i, j] = alpha[j] + eps[i] + gamma * y[i, j - 1]; (Stan j>1 -> Python j>0)
    
    # We can vectorize this construction.
    # Base term: alpha broadcasted + eps broadcasted
    # alpha: [T], eps: [M] -> [M, T]
    logit_base = alpha[None, :] + eps[:, None]
    
    # Gamma term:
    # For t=0: 0
    # For t>0: gamma * y[:, t-1]
    # Create shifted y array padding left with 0
    # y_data is [M, T]
    y_shifted = jnp.pad(y_data, ((0, 0), (1, 0)), mode='constant')[:, :-1]
    
    logit_p = logit_base + gamma * y_shifted
    
    # --- Log Priors ---
    # gamma ~ normal(0, 10)
    lp_gamma = norm.logpdf(gamma, 0, 10)
    
    # eps_raw ~ normal(0, 1)
    lp_eps_raw = jnp.sum(norm.logpdf(eps_raw, 0, 1))
    
    # Implicit uniforms for omega, mean_p, sigma. 
    # sigma ~ U(0, 3) -> log(1/3). Others log(1)=0.
    lp_priors_const = -jnp.log(3.0)
    
    # --- Log Likelihood ---
    # Calculate log prob of capture history given model
    # bernoulli_logit_lpmf(y | logit_p) summed over T columns
    
    # Element-wise log probabilities
    # log(p) if y=1, log(1-p) if y=0
    # using log_sigmoid for stability
    log_prob_elements = (y_data * jax.nn.log_sigmoid(logit_p) + 
                         (1 - y_data) * jax.nn.log_sigmoid(-logit_p))
    
    # Sum over T to get log prob of the full history for each species i
    log_lik_history = jnp.sum(log_prob_elements, axis=1) # Shape [M]
    
    # Determine if species was observed (s[i] > 0)
    s = jnp.sum(y_data, axis=1)
    observed = s > 0
    
    # If observed: log(omega) + log_lik_history
    # If unobserved: log_sum_exp( log(omega) + log_lik_history, log(1-omega) )
    
    # Term for z=1 (exists)
    ll_z1 = jnp.log(omega) + log_lik_history
    
    # Term for z=0 (does not exist, only possible if history is all zeros)
    # The Stan code adds log_sum_exp(...) only if s[i] == 0.
    # If s[i] > 0, z must be 1.
    
    # Logic:
    # target += observed ? ll_z1 : log_sum_exp(ll_z1, log(1-omega))
    
    ll_obs = ll_z1
    ll_unobs = jnp.logaddexp(ll_z1, jnp.log(1.0 - omega))
    
    # Select based on observation status
    # Note: jnp.where or multiplication by mask
    lp_likelihood = jnp.sum(jnp.where(observed, ll_obs, ll_unobs))
    
    # --- Total Log Posterior ---
    total_lp = (lp_gamma + lp_eps_raw + lp_priors_const + 
                lp_likelihood + log_jac)
    
    return -total_lp