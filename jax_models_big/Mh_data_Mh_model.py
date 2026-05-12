import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm, binom
from jax.scipy.special import logit, expit, logsumexp
from pathlib import Path
script_dir = Path(__file__).parent
# --- 1. Load Data into Global Variable ---
with open(script_dir/'Mh_data.json', 'r') as f:
    data = json.load(f)

# Convert list data to JAX arrays
data['y'] = jnp.array(data['y'])

# --- 2. Dimension Functions ---
def constrained_dim():
    """
    Returns the total number of scalar elements in the constrained parameters.
    omega(1) + mean_p(1) + sigma(1) + eps_raw(M)
    """
    return 1 + 1 + 1 + data['M']

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    Constraints are bounds (lower, upper), so dimension is preserved.
    """
    return 1 + 1 + 1 + data['M']

# --- 3. Transform Functions ---
def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) into constrained ones (dictionary).
    
    Transforms:
    - omega (0, 1): sigmoid(x)
    - mean_p (0, 1): sigmoid(x)
    - sigma (0, 5): 5 * sigmoid(x)
    - eps_raw: Identity
    """
    M = data['M']
    
    # Extract parameters
    omega_unc = params_unc[0]
    mean_p_unc = params_unc[1]
    sigma_unc = params_unc[2]
    eps_raw = params_unc[3 : 3+M]
    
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
        jnp.atleast_1d(mean_p_unc),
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
    y_data = data['y']
    
    # --- Extract Unconstrained Parameters ---
    omega_unc = params_unc[0]
    mean_p_unc = params_unc[1]
    sigma_unc = params_unc[2]
    eps_raw = params_unc[3 : 3+M]
    
    # --- Transform to Constrained Space ---
    omega = jax.nn.sigmoid(omega_unc)
    mean_p = jax.nn.sigmoid(mean_p_unc)
    sigma = 5.0 * jax.nn.sigmoid(sigma_unc)
    
    # --- Jacobian Adjustment ---
    # For x = L + (U - L) * sigmoid(y):
    # log|dx/dy| = log(U-L) + log_sigmoid(y) + log_sigmoid(-y)
    
    # omega (0, 1): log(1) + ...
    log_jac_omega = (jax.nn.log_sigmoid(omega_unc) + 
                     jax.nn.log_sigmoid(-omega_unc))
    
    # mean_p (0, 1): log(1) + ...
    log_jac_mean_p = (jax.nn.log_sigmoid(mean_p_unc) + 
                      jax.nn.log_sigmoid(-mean_p_unc))
    
    # sigma (0, 5): log(5) + ...
    log_jac_sigma = (jnp.log(5.0) + 
                     jax.nn.log_sigmoid(sigma_unc) + 
                     jax.nn.log_sigmoid(-sigma_unc))
    
    log_jac = log_jac_omega + log_jac_mean_p + log_jac_sigma
    
    # --- Transformed Parameters ---
    # eps = logit(mean_p) + sigma * eps_raw
    # Note: logit(mean_p) is exactly mean_p_unc? Only if mean_p was unconstrained directly from mean_p.
    # But here mean_p_unc -> sigmoid -> mean_p -> logit. Yes, logit(sigmoid(x)) = x.
    # So we can use mean_p_unc directly for efficiency/stability.
    eps = mean_p_unc + sigma * eps_raw
    
    # --- Log Priors ---
    # eps_raw ~ normal(0, 1)
    lp_eps_raw = jnp.sum(norm.logpdf(eps_raw, 0, 1))
    
    # Implicit uniform priors for omega, mean_p, sigma.
    # omega ~ uniform(0, 1) -> log(1) = 0
    # mean_p ~ uniform(0, 1) -> log(1) = 0
    # sigma ~ uniform(0, 5) -> log(1/5) = -log(5)
    lp_priors_implicit = -jnp.log(5.0)
    
    # --- Log Likelihood ---
    # Vectorized logic for the loop over M
    
    # Compute terms for all i
    # Term 1: z[i] == 1 (animal present)
    # log(omega) + binomial_logit(y | T, eps)
    # binomial_logit(k | n, alpha) = log_comb + k*log_sig(alpha) + (n-k)*log_sig(-alpha)
    # We use binom.logpmf with probability sigmoid(eps)
    
    p_eps = jax.nn.sigmoid(eps)
    log_lik_z1 = jnp.log(omega) + binom.logpmf(y_data, T, p_eps)
    
    # Term 2: z[i] == 0 (animal not present)
    # This only happens if y[i] == 0.
    # log(1 - omega)
    log_lik_z0 = jnp.log(1.0 - omega)
    
    # Combine using log_sum_exp for y[i] == 0
    # If y[i] > 0, we only take Term 1.
    # If y[i] == 0, we take log_sum_exp(Term 1 (with y=0), Term 2)
    
    # Mask for capture
    is_captured = y_data > 0
    
    # For captured (y > 0): contribution is log_lik_z1
    ll_captured = jnp.sum(log_lik_z1 * is_captured)
    
    # For not captured (y == 0): contribution is log_sum_exp(log_lik_z1, log_lik_z0)
    # We compute LSE for all, then mask.
    # Note: jnp.logaddexp is element-wise log_sum_exp(a, b)
    lse_zeros = jnp.logaddexp(log_lik_z1, log_lik_z0)
    ll_zeros = jnp.sum(lse_zeros * (1.0 - is_captured))
    
    lp_likelihood = ll_captured + ll_zeros
    
    # --- Total Log Posterior ---
    total_lp = (lp_eps_raw + lp_priors_implicit + 
                lp_likelihood + log_jac)
    
    return -total_lp