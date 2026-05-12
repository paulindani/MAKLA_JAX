import json
import jax
import jax.numpy as jnp
from jax.scipy.special import logit, expit, logsumexp
from pathlib import Path
script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Parameter Transformations (Stan Reference Manual Specs)
# -----------------------------------------------------------------------------

def simplex_constrain(y):
    """
    Transforms unconstrained vector y (length K-1) to simplex x (length K).
    Follows Stan's stick-breaking transform.
    """
    K = y.shape[0] + 1
    x = []
    remaining = 1.0
    
    for k in range(K - 1):
        # Stan uses a centered stick-breaking process:
        # z_k = logit^{-1}(y_k + log(1 / (K - k)))
        # x_k = remaining * z_k
        log_offset = jnp.log(1.0 / (K - 1 - k))
        z_k = expit(y[k] + log_offset)
        x_k = remaining * z_k
        x.append(x_k)
        remaining -= x_k
        
    x.append(remaining)
    return jnp.array(x)

def simplex_unconstrain(x):
    """
    Transforms simplex x (length K) to unconstrained vector y (length K-1).
    """
    K = x.shape[0]
    y = []
    remaining = 1.0
    
    for k in range(K - 1):
        # z_k = x_k / remaining
        z_k = x[k] / remaining
        log_offset = jnp.log(1.0 / (K - 1 - k))
        # y_k = logit(z_k) - log_offset
        y_k = logit(z_k) - log_offset
        y.append(y_k)
        remaining -= x[k]
        
    return jnp.array(y)

def simplex_log_jacobian(y):
    """
    Computes log absolute determinant of Jacobian for simplex_constrain(y).
    """
    K = y.shape[0] + 1
    ljd = 0.0
    remaining = 1.0
    
    for k in range(K - 1):
        log_offset = jnp.log(1.0 / (K - 1 - k))
        y_shifted = y[k] + log_offset
        z_k = expit(y_shifted)
        # Jacobian term for step k: log(remaining) + log(z_k) + log(1-z_k)
        ljd += jnp.log(remaining) + jnp.log(z_k) + jnp.log(1.0 - z_k)
        remaining -= (remaining * z_k)
        
    return ljd

def positive_ordered_constrain(y):
    """
    Transforms unconstrained vector y (length K) to positive ordered x (length K).
    x[0] = exp(y[0])
    x[k] = x[k-1] + exp(y[k])
    """
    return jnp.cumsum(jnp.exp(y))

def positive_ordered_unconstrain(x):
    """
    Transforms positive ordered x (length K) to unconstrained vector y (length K).
    y[0] = log(x[0])
    y[k] = log(x[k] - x[k-1])
    """
    x_shifted = jnp.concatenate([jnp.array([0.0]), x[:-1]])
    return jnp.log(x - x_shifted)

def positive_ordered_log_jacobian(y):
    """
    Computes log absolute determinant of Jacobian for positive_ordered_constrain(y).
    The transform is x = cumsum(exp(y)). 
    The Jacobian is lower triangular with diagonal elements exp(y_k).
    Log det is sum(y).
    """
    return jnp.sum(y)

# -----------------------------------------------------------------------------
# 2. Data Loading and Dimensions
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'hmm_example.json', 'r') as f:
        data = json.load(f)
    return {
        'N': data['N'],
        'K': data['K'],
        'y': jnp.array(data['y'])
    }

# Load data globally
_DATA = load_data()
_K = _DATA['K']

def unconstrained_dim():
    """
    Calculates dimension of the unconstrained parameter vector.
    theta1: simplex[K] -> size K-1
    theta2: simplex[K] -> size K-1
    mu: positive_ordered[K] -> size K
    """
    return 2 * (_K - 1) + _K

def constrained_dim():
    """
    Calculates dimension of the constrained parameters (if flattened).
    theta1 (K) + theta2 (K) + mu (K)
    """
    return 3 * _K

# -----------------------------------------------------------------------------
# 3. Param Conversion Functions
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained flat vector to dictionary of constrained parameters.
    """
    idx = 0
    
    # theta1: Simplex
    len_simplex_unc = _K - 1
    theta1_unc = params_unc[idx : idx + len_simplex_unc]
    theta1 = simplex_constrain(theta1_unc)
    idx += len_simplex_unc
    
    # theta2: Simplex
    theta2_unc = params_unc[idx : idx + len_simplex_unc]
    theta2 = simplex_constrain(theta2_unc)
    idx += len_simplex_unc
    
    # mu: Positive Ordered
    len_mu_unc = _K
    mu_unc = params_unc[idx : idx + len_mu_unc]
    mu = positive_ordered_constrain(mu_unc)
    idx += len_mu_unc
    
    return {
        "theta1": theta1,
        "theta2": theta2,
        "mu": mu
    }

def unconstrain_params(params_con):
    """
    Converts dictionary of constrained parameters to unconstrained flat vector.
    """
    t1 = simplex_unconstrain(params_con['theta1'])
    t2 = simplex_unconstrain(params_con['theta2'])
    m = positive_ordered_unconstrain(params_con['mu'])
    
    return jnp.concatenate([t1, t2, m])

# -----------------------------------------------------------------------------
# 4. Model Probabilities (NLP)
# -----------------------------------------------------------------------------

def normal_lpdf(y, mu, sigma):
    """Normal log PDF."""
    return -0.5 * jnp.log(2 * jnp.pi) - jnp.log(sigma) - 0.5 * ((y - mu) / sigma)**2

def nlp(params_unc):
    """
    Negative Log Posterior.
    """
    # 1. Unconstrain and Accumulate Jacobian
    # --------------------------------------
    idx = 0
    ljd = 0.0
    
    # theta1
    len_simplex = _K - 1
    theta1_unc = params_unc[idx : idx + len_simplex]
    theta1 = simplex_constrain(theta1_unc)
    ljd += simplex_log_jacobian(theta1_unc)
    idx += len_simplex
    
    # theta2
    theta2_unc = params_unc[idx : idx + len_simplex]
    theta2 = simplex_constrain(theta2_unc)
    ljd += simplex_log_jacobian(theta2_unc)
    idx += len_simplex
    
    # mu
    len_mu = _K
    mu_unc = params_unc[idx : idx + len_mu]
    mu = positive_ordered_constrain(mu_unc)
    ljd += positive_ordered_log_jacobian(mu_unc)
    idx += len_mu
    
    # Combine theta into a transition matrix [K, K]
    # theta[1] = theta1, theta[2] = theta2
    theta = jnp.stack([theta1, theta2]) 

    # 2. Priors
    # --------------------------------------
    log_prior = 0.0
    
    # target += normal_lpdf(mu[1] | 3, 1);
    log_prior += normal_lpdf(mu[0], 3.0, 1.0) # mu[1] in Stan is mu[0] in Python
    
    # target += normal_lpdf(mu[2] | 10, 1);
    log_prior += normal_lpdf(mu[1], 10.0, 1.0) # mu[2] in Stan is mu[1] in Python
    
    # 3. Likelihood (Forward Algorithm)
    # --------------------------------------
    y = _DATA['y']
    N = _DATA['N']
    K = _K
    
    # Pre-calculate emissions for all t: log p(y_t | z_t=k)
    # shape: [N, K]
    # broadcast y: [N, 1], mu: [1, K]
    log_emissions = normal_lpdf(y[:, None], mu[None, :], 1.0)
    
    # Initialization (t=1 in Stan 1-based index, t=0 here)
    # Stan code: gamma[1, k] = normal_lpdf(y[1] | mu[k], 1)
    # This implies uniform/improper initial state distribution implicitly, or just the emission prob.
    gamma_init = log_emissions[0]
    
    # Scan function for t = 2...N
    def scan_step(gamma_prev, log_emit_t):
        # gamma_prev: [K]
        # log_emit_t: [K]
        
        # acc[j] = gamma[t-1, j] + log(theta[j, k]) + log_emit[t, k]
        # We need sum over j for each k
        
        # Expand for broadcasting
        # gamma_prev: [K, 1]
        # log(theta): [K, K] (rows j, cols k)
        trans_terms = gamma_prev[:, None] + jnp.log(theta)
        
        # LogSumExp over j (axis 0) -> [K]
        log_trans_prob = logsumexp(trans_terms, axis=0)
        
        # Add emission
        gamma_t = log_trans_prob + log_emit_t
        return gamma_t, None

    # Run scan over the rest of the sequence (t=1 to N-1 in 0-based index)
    gamma_final, _ = jax.lax.scan(scan_step, gamma_init, log_emissions[1:])
    
    # Final log likelihood
    log_lik = logsumexp(gamma_final)
    
    return -(log_prior + log_lik + ljd)