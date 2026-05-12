import json
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp, logit
from pathlib import Path
script_dir = Path(__file__).parent


# --- 1. Load Data into Global Variable ---
with open(script_dir/'three_men2.json', 'r') as f:
    data = json.load(f)

# Preprocess data
# Stan uses 1-based indexing, Python uses 0-based.
data['w'] = jnp.array(data['w']) - 1
data['doc'] = jnp.array(data['doc']) - 1
data['K'] = 2 # Fixed in Stan file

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
    A simplex of size S has S-1 unconstrained degrees of freedom.
    theta: M * (K - 1)
    phi: K * (V - 1)
    """
    M = data['M']
    V = data['V']
    K = data['K']
    return M * (K - 1) + K * (V - 1)

# --- 3. Simplex Transform Helper Functions ---

def simplex_constrain_transform(y):
    """
    Maps unconstrained vector y (length K-1) to simplex x (length K)
    using the stick-breaking construction.
    
    Stan Reference:
    z_k = inv_logit(y_k - log(K - k))  <-- Note: Stan doc says y_k + log(1/(K-k)) which is y_k - log(K-k)
    x_1 = z_1
    x_k = (1 - sum_{j=1}^{k-1} x_j) * z_k
    x_K = 1 - sum_{j=1}^{K-1} x_j
    """
    # y shape: (..., K-1)
    K_minus_1 = y.shape[-1]
    K = K_minus_1 + 1
    
    # Offsets: log(1 / (K - k)) for k in 1...K-1
    # Python k (index) runs 0...K-2
    # Stan k runs 1...K-1
    # Term is log(1 / (K - (idx + 1))) = -log(K - idx - 1)
    k_idx = jnp.arange(K_minus_1)
    offset = -jnp.log(K - k_idx - 1)
    
    # z = sigmoid(y + offset)
    z = jax.nn.sigmoid(y + offset)
    
    # Calculate x values recursively (conceptually) or via cumulative product.
    # remaining_stick_0 = 1
    # x_0 = remaining_stick_0 * z_0
    # remaining_stick_1 = remaining_stick_0 * (1 - z_0)
    # x_1 = remaining_stick_1 * z_1
    # ...
    # remaining_stick_i = product_{j=0}^{i-1} (1 - z_j)
    
    one_minus_z = 1.0 - z
    
    # cumprod_term[i] = product_{j=0}^{i} (1 - z_j)
    cumprod_term = jnp.cumprod(one_minus_z, axis=-1)
    
    # For index i, we need cumprod up to i-1.
    # Shift cumprod right and insert 1.0 at the beginning.
    
    if y.ndim == 1:
        stick_remaining = jnp.concatenate([jnp.array([1.0]), cumprod_term[:-1]])
    else:
        # Batch dimension handling
        ones = jnp.ones((y.shape[0], 1))
        stick_remaining = jnp.concatenate([ones, cumprod_term[:, :-1]], axis=-1)
        
    x_first = z * stick_remaining
    
    # The last element is the remaining stick after K-1 steps
    # x_last = 1 - sum(x_first) = product_{j=0}^{K-2} (1 - z_j) = cumprod_term[-1]
    if y.ndim == 1:
        x_last = jnp.array([cumprod_term[-1]])
        return jnp.concatenate([x_first, x_last])
    else:
        x_last = cumprod_term[:, -1:]
        return jnp.concatenate([x_first, x_last], axis=-1)

def simplex_jacobian(y):
    """
    Computes log absolute determinant of the Jacobian for the simplex transform.
    log |det J| = sum_{k=1}^{K-1} [ log(z_k) + log(1 - z_k) + log(remaining_stick_k) ]
    """
    K_minus_1 = y.shape[-1]
    K = K_minus_1 + 1
    k_idx = jnp.arange(K_minus_1)
    offset = -jnp.log(K - k_idx - 1)
    
    z = jax.nn.sigmoid(y + offset)
    
    # Stick remaining
    one_minus_z = 1.0 - z
    cumprod_term = jnp.cumprod(one_minus_z, axis=-1)
    
    if y.ndim == 1:
        stick_remaining = jnp.concatenate([jnp.array([1.0]), cumprod_term[:-1]])
    else:
        ones = jnp.ones((y.shape[0], 1))
        stick_remaining = jnp.concatenate([ones, cumprod_term[:, :-1]], axis=-1)
        
    # Log derivative components
    # d(logit_inv(u))/du = z * (1-z)
    # The transform is triangular, so determinant is product of diagonal terms.
    # Diagonal term k: remaining_stick_k * (dz_k/dy_k)
    
    log_diag = jnp.log(stick_remaining) + jnp.log(z) + jnp.log(1.0 - z)
    
    return jnp.sum(log_diag, axis=-1)

def simplex_unconstrain_transform(x):
    """
    Maps simplex x (length K) to unconstrained vector y (length K-1).
    Inverse of stick-breaking.
    z_k = x_k / (1 - sum_{j=1}^{k-1} x_j)
    y_k = logit(z_k) - log(1 / (K - k))
    """
    # x shape: (..., K)
    K = x.shape[-1]
    K_minus_1 = K - 1
    
    # Slice to get first K-1 elements
    x_k = x[..., :-1]
    
    # Calculate denominator (remaining stick)
    # 1 - sum_{j=0}^{k-1} x_j
    # This is equivalent to sum_{j=k}^{K-1} x_j
    # We can use a reverse cumsum
    x_flip = jnp.flip(x, axis=-1)
    cumsum_flip = jnp.cumsum(x_flip, axis=-1)
    sum_remaining_flip = jnp.flip(cumsum_flip, axis=-1)
    
    # sum_remaining[i] = sum(x[i:])
    # We need sum_remaining[i] for denominators of z_i
    # Note: sum_remaining[0] is sum(x) = 1.
    
    denom = sum_remaining_flip[..., :-1] # Drop the last one (which corresponds to x_last)
    
    # To avoid division by zero if x is exactly on boundary (unlikely in sampling but possible)
    z = x_k / (denom + 1e-15)
    
    # Clip z to (0, 1) to avoid infs in logit
    z = jnp.clip(z, 1e-15, 1.0 - 1e-15)
    
    k_idx = jnp.arange(K_minus_1)
    offset = -jnp.log(K - k_idx - 1)
    
    y = logit(z) - offset
    return y

# --- 4. Main Transform Functions ---

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) into constrained ones (dictionary).
    """
    M = data['M']
    V = data['V']
    K = data['K']
    
    theta_dim_unc = M * (K - 1)
    
    # Extract
    theta_unc_flat = params_unc[:theta_dim_unc]
    phi_unc_flat = params_unc[theta_dim_unc:]
    
    # Reshape
    theta_unc = theta_unc_flat.reshape(M, K - 1)
    phi_unc = phi_unc_flat.reshape(K, V - 1)
    
    # Transform
    theta = simplex_constrain_transform(theta_unc)
    phi = simplex_constrain_transform(phi_unc)
    
    return {
        'theta': theta,
        'phi': phi
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameters (dictionary) into unconstrained ones (flat vector).
    """
    theta = params_con['theta']
    phi = params_con['phi']
    
    # Transform
    theta_unc = simplex_unconstrain_transform(theta)
    phi_unc = simplex_unconstrain_transform(phi)
    
    # Flatten and Concatenate
    return jnp.concatenate([theta_unc.flatten(), phi_unc.flatten()])

# --- 5. Negative Log Posterior (NLP) ---

def nlp(params_unc):
    """
    Calculates the Negative Log Posterior (NLP).
    """
    M = data['M']
    V = data['V']
    K = data['K']
    doc = data['doc'] # length N
    w = data['w']     # length N
    
    # --- 1. Extract and Transform ---
    theta_dim_unc = M * (K - 1)
    theta_unc = params_unc[:theta_dim_unc].reshape(M, K - 1)
    phi_unc = params_unc[theta_dim_unc:].reshape(K, V - 1)
    
    theta = simplex_constrain_transform(theta_unc)
    phi = simplex_constrain_transform(phi_unc)
    
    # --- 2. Jacobian Adjustment ---
    # Sum log Jacobian over all independent simplex transforms
    log_jac_theta = jnp.sum(simplex_jacobian(theta_unc))
    log_jac_phi = jnp.sum(simplex_jacobian(phi_unc))
    log_jac = log_jac_theta + log_jac_phi
    
    # --- 3. Log Priors ---
    # theta[m] ~ dirichlet(alpha=1). Log prob is const.
    # phi[k] ~ dirichlet(beta=1). Log prob is const.
    lp_prior = 0.0
    
    # --- 4. Log Likelihood ---
    # Model:
    # gamma[k] = log(theta[doc[n], k]) + log(phi[k, w[n]])
    # target += log_sum_exp(gamma)
    
    log_theta = jnp.log(theta)
    log_phi = jnp.log(phi)
    
    # Vectorized indexing
    # log_theta[doc[n], :] -> Shape (N, K)
    # log_phi[:, w[n]]     -> Shape (K, N) -> Transpose to (N, K)
    
    term1 = log_theta[doc, :]         # (N, K)
    term2 = log_phi[:, w].T           # (N, K)
    
    gamma = term1 + term2             # (N, K)
    
    # LogSumExp over topics (axis 1)
    # Sum over all words (axis 0)
    lp_likelihood = jnp.sum(logsumexp(gamma, axis=1))
    
    # --- 5. Total ---
    total_lp = lp_prior + lp_likelihood + log_jac
    
    return -total_lp