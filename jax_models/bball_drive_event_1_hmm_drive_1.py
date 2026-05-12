import json
import jax
import jax.numpy as jnp
from jax.scipy.special import logit, expit, logsumexp
from functools import partial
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
    x = jnp.zeros(K)
    remaining = 1.0
    
    # We build the simplex elements iteratively
    # Stan uses a centered stick-breaking process
    # z_k = logit^{-1}(y_k + log(1 / (K - k)))
    # x_k = remaining * z_k
    
    # Using a loop here for clarity and correctness matching Stan's sequential definition,
    # though for small K (like 2) this is fast enough. 
    # For fully vectorized JAX efficient implementations of this specific transform, 
    # one would often compute all z_k first.
    
    x_list = []
    
    for k in range(K - 1):
        # Offset matches Stan's transform to keep priors centered
        log_offset = jnp.log(1.0 / (K - 1 - k))   # Stan-correct: K-1-k (was buggy K-k)
        z_k = expit(y[k] + log_offset)
        val = remaining * z_k
        x_list.append(val)
        remaining -= val
        
    x_list.append(remaining)
    return jnp.array(x_list)

def simplex_unconstrain(x):
    """
    Transforms simplex x (length K) to unconstrained vector y (length K-1).
    """
    K = x.shape[0]
    y_list = []
    remaining = 1.0
    
    for k in range(K - 1):
        # x_k = remaining * z_k  => z_k = x_k / remaining
        z_k = x[k] / remaining
        # y_k = logit(z_k) - log(1/(K-k))
        log_offset = jnp.log(1.0 / (K - 1 - k))   # Stan-correct (was buggy K-k)
        # Clip z_k to avoid nans in logit near 0/1 boundaries if necessary, 
        # but pure math assumes valid simplex
        y_val = logit(z_k) - log_offset
        y_list.append(y_val)
        remaining -= x[k]
        
    return jnp.array(y_list)

def simplex_log_jacobian(y):
    """
    Computes log absolute determinant of Jacobian for simplex_constrain(y).
    """
    K = y.shape[0] + 1
    ljd = 0.0
    remaining = 1.0
    
    for k in range(K - 1):
        log_offset = jnp.log(1.0 / (K - 1 - k))   # Stan-correct (was buggy K-k)
        y_k_shifted = y[k] + log_offset
        z_k = expit(y_k_shifted)
        
        # Derivative of x_k wrt y_k involves z_k * (1 - z_k)
        # Jacobian term for this step: log(remaining) + log(z_k) + log(1-z_k)
        ljd += jnp.log(remaining) + jnp.log(z_k) + jnp.log(1.0 - z_k)
        
        remaining -= (remaining * z_k)
        
    return ljd

def ordered_constrain(y):
    """
    Transforms unconstrained vector y (length K) to ordered x (length K).
    x[0] = y[0]
    x[k] = x[k-1] + exp(y[k]) for k > 0
    """
    # y[0] is unconstrained, y[1:] are log-differences
    x_0 = y[0:1]
    x_diffs = jnp.exp(y[1:])
    return jnp.cumsum(jnp.concatenate([x_0, x_diffs]))

def ordered_unconstrain(x):
    """
    Transforms ordered x (length K) to unconstrained vector y (length K).
    """
    y_0 = x[0:1]
    y_diffs = jnp.log(x[1:] - x[:-1])
    return jnp.concatenate([y_0, y_diffs])

def ordered_log_jacobian(y):
    """
    Computes log absolute determinant of Jacobian for ordered_constrain(y).
    This is simply the sum of y[k] for k > 0.
    """
    return jnp.sum(y[1:])

# -----------------------------------------------------------------------------
# 2. Constraints Setup and Helper Functions
# -----------------------------------------------------------------------------

def get_data_dims():
    """Reads K from the data file directly to establish dimensions."""
    with open(script_dir / 'bball_drive_event_1.json', 'r') as f:
        data = json.load(f)
    return data['K']

# Globals needed for dimension calculations
_K = get_data_dims()

def unconstrained_dim():
    """
    Output the dimension of the unconstrained parameters.
    theta1: K-1
    theta2: K-1
    phi: K
    lambda: K
    Total: 2*(K-1) + 2*K
    """
    return 2 * (_K - 1) + 2 * _K

def constrained_dim():
    """
    Output the dimension of the constrained parameters if flattened.
    theta1: K
    theta2: K
    phi: K
    lambda: K
    Total: 4*K
    """
    return 4 * _K

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to constrained dictionary.
    """
    idx = 0
    
    # theta1: Simplex[K] (takes K-1 unconstrained)
    n_theta = _K - 1
    theta1_unc = params_unc[idx : idx + n_theta]
    theta1 = simplex_constrain(theta1_unc)
    idx += n_theta
    
    # theta2: Simplex[K] (takes K-1 unconstrained)
    theta2_unc = params_unc[idx : idx + n_theta]
    theta2 = simplex_constrain(theta2_unc)
    idx += n_theta
    
    # phi: Ordered[K] (takes K unconstrained)
    n_ord = _K
    phi_unc = params_unc[idx : idx + n_ord]
    phi = ordered_constrain(phi_unc)
    idx += n_ord
    
    # lambda: Ordered[K] (takes K unconstrained)
    lambda_unc = params_unc[idx : idx + n_ord]
    lamb = ordered_constrain(lambda_unc)
    idx += n_ord
    
    return {
        "theta1": theta1,
        "theta2": theta2,
        "phi": phi,
        "lambda": lamb
    }

def unconstrain_params(params_con):
    """
    Converts constrained parameter dictionary to unconstrained flat vector.
    """
    t1 = simplex_unconstrain(jnp.array(params_con['theta1']))
    t2 = simplex_unconstrain(jnp.array(params_con['theta2']))
    p = ordered_unconstrain(jnp.array(params_con['phi']))
    l = ordered_unconstrain(jnp.array(params_con['lambda']))
    
    return jnp.concatenate([t1, t2, p, l])

# -----------------------------------------------------------------------------
# 3. Model Logic (Log Posterior)
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'bball_drive_event_1.json', 'r') as f:
        data = json.load(f)
    
    # Convert lists to jax arrays
    return {
        'N': data['N'],
        'K': data['K'],
        'u': jnp.array(data['u']),
        'v': jnp.array(data['v']),
        'alpha': jnp.array(data['alpha']),
        'tau': data['tau'],
        'rho': data['rho']
    }

_DATA = load_data()

def normal_lpdf(x, mu, sigma):
    """Standard normal log pdf."""
    return -0.5 * jnp.log(2 * jnp.pi) - jnp.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2

def dirichlet_lpdf(x, alpha):
    """Dirichlet log pdf (ignoring constant terms w.r.t parameters if necessary, but Stan includes them)."""
    # lpdf = sum((alpha - 1) * log(x)) - lbeta(alpha)
    # Using jax.scipy.special.betaln? No, multivariate beta is sum(gammaln(a)) - gammaln(sum(a))
    from jax.scipy.special import gammaln
    term1 = jnp.sum((alpha - 1.0) * jnp.log(x))
    term2 = jnp.sum(gammaln(alpha)) - gammaln(jnp.sum(alpha))
    return term1 - term2

def nlp(params_unc):
    """
    Negative Log Posterior.
    Accepts a vector of unconstrained parameters.
    Returns scalar negative log probability.
    """
    
    # 1. Unpack and Transform (tracking Jacobian)
    # -------------------------------------------
    idx = 0
    ljd = 0.0 # Log Jacobian Determinant accumulator
    
    # theta1
    n_theta = _K - 1
    theta1_unc = params_unc[idx : idx + n_theta]
    theta1 = simplex_constrain(theta1_unc)
    ljd += simplex_log_jacobian(theta1_unc)
    idx += n_theta
    
    # theta2
    theta2_unc = params_unc[idx : idx + n_theta]
    theta2 = simplex_constrain(theta2_unc)
    ljd += simplex_log_jacobian(theta2_unc)
    idx += n_theta
    
    # phi
    n_ord = _K
    phi_unc = params_unc[idx : idx + n_ord]
    phi = ordered_constrain(phi_unc)
    ljd += ordered_log_jacobian(phi_unc)
    idx += n_ord
    
    # lambda
    lambda_unc = params_unc[idx : idx + n_ord]
    lamb = ordered_constrain(lambda_unc)
    ljd += ordered_log_jacobian(lambda_unc)
    idx += n_ord
    
    # Combine thetas into a transition matrix [K, K]
    # theta[1] = theta1, theta[2] = theta2
    theta_matrix = jnp.stack([theta1, theta2]) 

    # 2. Priors
    # -------------------------------------------
    log_prior = 0.0
    
    # theta[k] ~ dirichlet(alpha[k])
    # alpha is shape [K, K] in data
    log_prior += dirichlet_lpdf(theta1, _DATA['alpha'][0])
    log_prior += dirichlet_lpdf(theta2, _DATA['alpha'][1])
    
    # phi priors
    log_prior += normal_lpdf(phi[0], 0.0, 1.0)
    log_prior += normal_lpdf(phi[1], 3.0, 1.0)
    
    # lambda priors
    log_prior += normal_lpdf(lamb[0], 0.0, 1.0)
    log_prior += normal_lpdf(lamb[1], 3.0, 1.0)
    
    # 3. Likelihood (Forward Algorithm)
    # -------------------------------------------
    # Data
    u = _DATA['u']
    v = _DATA['v']
    N = _DATA['N']
    tau = _DATA['tau']
    rho = _DATA['rho']
    
    # Precompute log emissions for all t, k to make scan efficient
    # Shape [N, K]
    # emission[t, k] = normal(u[t]|phi[k], tau) + normal(v[t]|lambda[k], rho)
    
    # Vectorized emission calculation:
    # Expand u, v to [N, 1] and phi, lambda to [1, K]
    log_emissions_u = normal_lpdf(u[:, None], phi[None, :], tau)
    log_emissions_v = normal_lpdf(v[:, None], lamb[None, :], rho)
    log_emissions = log_emissions_u + log_emissions_v
    
    # Initialization (t=0, mapped to t=1 in Stan 1-based indexing)
    # Stan model initializes gamma[1, k] directly with emission density. 
    # This implies a uniform (or improper) prior over the initial state 
    # effectively absorbed into the first emission, or P(z_1=k) is uniform?
    # Stan code: gamma[1, k] = normal(...) + normal(...)
    # This assumes log P(z_1=k) = 0 for all k?? (which isn't a probability).
    # Usually HMMs add log(pi[k]). 
    # The provided Stan code does: gamma[1, k] = emission_log_prob.
    # We will follow the Stan code exactly.
    
    gamma_init = log_emissions[0]
    
    def scan_step(gamma_prev, log_emission_t):
        # gamma_prev is [K]
        # log_emission_t is [K] (current time step emissions)
        
        # acc[j] = gamma_prev[j] + log(theta[j, k]) + log_emission_t[k]
        # We need to compute gamma_curr[k] = log_sum_exp_over_j(acc)
        
        # Expand for broadcasting:
        # gamma_prev: [K, 1] (j dimension)
        # log_theta:  [K, K] (j -> k transition)
        # emission:   [1, K] (k dimension)
        
        # broadcasting: [K, K]
        # terms[j, k] = gamma_prev[j] + log(theta[j, k])
        trans_terms = gamma_prev[:, None] + jnp.log(theta_matrix)
        
        # sum over j (previous states) -> result is [K]
        log_prob_transition = logsumexp(trans_terms, axis=0)
        
        # Add emission
        gamma_curr = log_prob_transition + log_emission_t
        
        return gamma_curr, gamma_curr

    # Scan over t = 1 to N-1 (since t=0 is init)
    # inputs to scan are log_emissions[1:]
    _, gamma_rest = jax.lax.scan(scan_step, gamma_init, log_emissions[1:])
    
    # gamma_rest contains gamma for t=2..N. 
    # The final log likelihood is log_sum_exp(gamma[N])
    # Note: gamma_rest includes the full history, but we only need the last step for likelihood.
    # However, scan returns (final_carry, stacked_outputs). final_carry is gamma[N].
    
    log_likelihood = logsumexp(gamma_rest[-1])
    
    # 4. Total Log Probability
    # -------------------------------------------
    total_log_prob = log_prior + log_likelihood + ljd
    
    return -total_log_prob

# if __name__ == "__main__":
#     # Sanity checks
#     print(f"Data Loaded: N={_DATA['N']}, K={_DATA['K']}")
#     print(f"Unconstrained Dim: {unconstrained_dim()}")
#     print(f"Constrained Dim: {constrained_dim()}")
    
#     # Example test
#     key = jax.random.PRNGKey(0)
#     fake_params = jax.random.normal(key, (unconstrained_dim(),))
    
#     val = nlp(fake_params)
#     print(f"Negative Log Posterior value at random init: {val}")
    
#     # Test round trip
#     cons = constrain_params(fake_params)
#     unc_back = unconstrain_params(cons)
#     print(f"Round trip error: {jnp.max(jnp.abs(fake_params - unc_back))}")