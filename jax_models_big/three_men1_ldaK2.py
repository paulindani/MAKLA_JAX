import json
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp, logit, expit
from pathlib import Path
script_dir = Path(__file__).parent


# --- 1. Load Data ---
with open(script_dir/'three_men1.json', 'r') as f:
    data = json.load(f)

# Convert to JAX arrays and adjust indices to 0-based
data['w'] = jnp.array(data['w']) - 1
data['doc'] = jnp.array(data['doc']) - 1
# K is hardcoded to 2 in the Stan file
data['K'] = 2

# --- 2. Dimension Functions ---

def constrained_dim():
    """
    Returns the total number of scalar elements in the constrained parameters.
    theta: array[M] simplex[K] -> M * K
    phi: array[K] simplex[V] -> K * V
    """
    M = data['M']
    V = data['V']
    K = data['K']
    return M * K + K * V

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    Simplex of size N has N-1 unconstrained degrees of freedom.
    theta: M * (K - 1)
    phi: K * (V - 1)
    """
    M = data['M']
    V = data['V']
    K = data['K']
    return M * (K - 1) + K * (V - 1)

# --- 3. Helper Functions for Simplex Transform (Stick-breaking) ---

def simplex_constrain_transform(y):
    """
    Maps unconstrained vector y (length K-1) to simplex x (length K).
    Stan Transform:
    z_k = inv_logit(y_k + log(1 / (K - k)))
    x_k = (1 - sum(x_{1:k-1})) * z_k
    """
    K_minus_1 = y.shape[-1]
    K = K_minus_1 + 1
    
    # Create an index vector k = 1...K-1 (using 0-based indexing i = 0...K-2)
    # y index i corresponds to Stan index k = i + 1
    # offset = log(1 / (K - (i + 1))) = -log(K - i - 1)
    i = jnp.arange(K_minus_1)
    offset = -jnp.log(K - i - 1)
    
    z = jax.nn.sigmoid(y + offset)
    
    # Recursive calculation of x
    # x_0 = z_0
    # x_1 = (1 - x_0) * z_1
    # x_i = (1 - sum(x_{0:i-1})) * z_i
    # This is equivalent to: x_i = z_i * product_{j=0}^{i-1} (1 - z_j)
    
    # We can compute the cumulative product of (1-z)
    # shift it to align with z for the multiplication
    one_minus_z = 1.0 - z
    
    # cumprod_term[i] = product_{j=0}^{i} (1 - z_j)
    cumprod_term = jnp.cumprod(one_minus_z, axis=-1)
    
    # We need product_{j=0}^{i-1} (1 - z_j)
    # Prepend 1.0 for the first element
    if y.ndim == 1:
        stick_remaining = jnp.concatenate([jnp.array([1.0]), cumprod_term[:-1]])
    else:
        ones = jnp.ones((y.shape[0], 1))
        stick_remaining = jnp.concatenate([ones, cumprod_term[:, :-1]], axis=-1)
        
    x_first_K_minus_1 = z * stick_remaining
    
    # The final element is the remaining stick
    if y.ndim == 1:
        x_final = jnp.array([cumprod_term[-1]])
        return jnp.concatenate([x_first_K_minus_1, x_final])
    else:
        x_final = cumprod_term[:, -1:]
        return jnp.concatenate([x_first_K_minus_1, x_final], axis=-1)

def simplex_jacobian_term(y):
    """
    Computes log absolute determinant of the Jacobian for the simplex transform.
    log |det J| = sum( log(z_k * (1 - z_k) * remaining_stick_k) )
    """
    K_minus_1 = y.shape[-1]
    K = K_minus_1 + 1
    i = jnp.arange(K_minus_1)
    offset = -jnp.log(K - i - 1)
    
    z = jax.nn.sigmoid(y + offset)
    
    # Stick remaining calculation (same as constrain)
    one_minus_z = 1.0 - z
    cumprod_term = jnp.cumprod(one_minus_z, axis=-1)
    
    if y.ndim == 1:
        stick_remaining = jnp.concatenate([jnp.array([1.0]), cumprod_term[:-1]])
    else:
        ones = jnp.ones((y.shape[0], 1))
        stick_remaining = jnp.concatenate([ones, cumprod_term[:, :-1]], axis=-1)
    
    # Derivative of z wrt y is z * (1 - z)
    # Derivative of x wrt y involves the stick term.
    # The Jacobian is triangular, so determinant is product of diagonals.
    # diag_k = stick_remaining_k * z_k * (1 - z_k)
    
    log_diag = jnp.log(stick_remaining) + jnp.log(z) + jnp.log(1.0 - z)
    return jnp.sum(log_diag, axis=-1)

def simplex_unconstrain_transform(x):
    """
    Maps simplex x (length K) to unconstrained vector y (length K-1).
    Inverse of stick breaking.
    z_k = x_k / (1 - sum(x_{0:k-1}))
    y_k = logit(z_k) - log(1 / (K - k))
    """
    K = x.shape[-1]
    K_minus_1 = K - 1
    
    # Slice x to first K-1 elements
    x_k = x[..., :-1]
    
    # Calculate denominator: 1 - sum(x_{0:k-1})
    # This is equivalent to sum(x_{k:K}) (sum of current and future elements)
    # We can use reverse cumsum
    x_reversed = jnp.flip(x, axis=-1)
    cumsum_reversed = jnp.cumsum(x_reversed, axis=-1)
    sum_remaining = jnp.flip(cumsum_reversed, axis=-1)
    
    # sum_remaining[i] contains sum(x[i:])
    # For z_i, we need sum(x[i:]) which is sum_remaining[i]
    # z_i = x_i / sum_remaining[i]
    
    denom = sum_remaining[..., :-1] # Drop the last element (which is just x_final)
    
    z = x_k / denom
    
    # Clip z for numerical stability in logit
    z = jnp.clip(z, 1e-10, 1.0 - 1e-10)
    
    i = jnp.arange(K_minus_1)
    offset = -jnp.log(K - i - 1)
    
    y = logit(z) - offset
    return y

# --- 4. Main Transform Functions ---

def constrain_params(params_unc):
    """
    Converts unconstrained parameters into constrained ones.
    params_unc: flat vector
    Returns: dict {'theta': ..., 'phi': ...}
    """
    M = data['M']
    V = data['V']
    K = data['K']
    
    # Calculate split points
    theta_size = M * (K - 1)
    phi_size = K * (V - 1)
    
    theta_unc_flat = params_unc[:theta_size]
    phi_unc_flat = params_unc[theta_size : theta_size + phi_size]
    
    # Reshape
    theta_unc = theta_unc_flat.reshape(M, K - 1)
    phi_unc = phi_unc_flat.reshape(K, V - 1)
    
    # Transform
    theta = simplex_constrain_transform(theta_unc)
    phi = simplex_constrain_transform(phi_unc)
    
    return {'theta': theta, 'phi': phi}

def unconstrain_params(params_con):
    """
    Converts constrained parameters into unconstrained ones.
    params_con: dict
    Returns: flat vector
    """
    theta = params_con['theta']
    phi = params_con['phi']
    
    # Transform
    theta_unc = simplex_unconstrain_transform(theta)
    phi_unc = simplex_unconstrain_transform(phi)
    
    # Flatten and concatenate
    return jnp.concatenate([theta_unc.flatten(), phi_unc.flatten()])

# --- 5. Negative Log Posterior (NLP) ---

def nlp(params_unc):
    """
    Calculates the Negative Log Posterior.
    """
    M = data['M']
    V = data['V']
    K = data['K']
    doc_idx = data['doc'] # length N
    w_idx = data['w']     # length N
    
    # --- 1. Extract and Transform ---
    theta_size = M * (K - 1)
    phi_size = K * (V - 1)
    
    theta_unc = params_unc[:theta_size].reshape(M, K - 1)
    phi_unc = params_unc[theta_size:].reshape(K, V - 1)
    
    theta = simplex_constrain_transform(theta_unc) # (M, K)
    phi = simplex_constrain_transform(phi_unc)     # (K, V)
    
    # --- 2. Jacobian ---
    # Sum of log determinant of Jacobians for all simplices
    log_jac_theta = jnp.sum(simplex_jacobian_term(theta_unc))
    log_jac_phi = jnp.sum(simplex_jacobian_term(phi_unc))
    log_jac = log_jac_theta + log_jac_phi
    
    # --- 3. Priors ---
    # theta[m] ~ dirichlet(alpha=1). Density is proportional to 1.
    # phi[k] ~ dirichlet(beta=1). Density is proportional to 1.
    # Log priors are 0 (up to constant).
    # The constraints and Jacobian handle the mapping from unconstrained R to Simplex.
    lp_prior = 0.0
    
    # --- 4. Likelihood ---
    # log_sum_exp(log(theta[doc[n], k]) + log(phi[k, w[n]]))
    
    # Compute log probabilities safely
    log_theta = jnp.log(theta)
    log_phi = jnp.log(phi)
    
    # Vectorized gathering
    # theta for each word instance: (N, K)
    log_theta_n = log_theta[doc_idx, :] 
    
    # phi for each word instance: (K, N) -> transpose to (N, K) for broadcasting
    # We want phi[k, w[n]].
    # log_phi is (K, V).
    # log_phi[:, w_idx] gives shape (K, N)
    log_phi_n = log_phi[:, w_idx].T
    
    # Compute gamma terms: log_theta + log_phi
    gamma = log_theta_n + log_phi_n # Shape (N, K)
    
    # LogSumExp across K topics
    lse_gamma = logsumexp(gamma, axis=1) # Shape (N,)
    
    # Sum over all word instances
    lp_likelihood = jnp.sum(lse_gamma)
    
    # --- 5. Total ---
    # Target = prior + likelihood + jacobian adjustment
    total_lp = lp_prior + lp_likelihood + log_jac
    
    return -total_lp