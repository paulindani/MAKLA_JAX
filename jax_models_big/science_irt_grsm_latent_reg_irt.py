import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.scipy.special import gammaln, logsumexp
from pathlib import Path
script_dir = Path(__file__).parent

# ==========================================
# 1. Custom Math Functions
# ==========================================

def lognorm_logpdf(x, s, loc=0, scale=1):
    """
    Log of the PDF of the log-normal distribution.
    Calculates log(1 / (s * x * sqrt(2*pi))) - 0.5 * ((log(x) - log(scale)) / s)**2
    """
    # x must be > 0. We use jnp.where to handle invalid inputs safely for gradients,
    # though constraints usually ensure x > 0.
    # Adjust for loc if necessary (standard lognorm usually defines loc=0 for the shift).
    # Scipy: lognorm.pdf(x, s, loc, scale) is f(y)/s where y = (x-loc)/scale is not quite right.
    # Scipy definition: x = loc + scale * exp(Z), where Z ~ N(0, s^2).
    # Thus (x - loc) / scale = exp(Z) -> log((x - loc) / scale) = Z
    # We assume loc=0 as per Stan usage usually implying standard forms.
    
    y = x - loc
    # Protect log(y)
    log_y = jnp.log(jnp.maximum(y, 1e-30)) 
    log_scale = jnp.log(scale)
    
    # Normal logpdf part: -0.5 * log(2pi) - log(s) - 0.5 * ((log_y - log_scale) / s)^2
    log_N = -0.5 * jnp.log(2 * jnp.pi) - jnp.log(s) - 0.5 * ((log_y - log_scale) / s)**2
    
    # Jacobian of log transform: -log(y)
    log_pdf = log_N - log_y
    
    # Mask out-of-domain
    return jnp.where(y > 0, log_pdf, -jnp.inf)

def student_t_logpdf(x, df, loc=0, scale=1):
    """
    Log of the PDF of the Student's t distribution.
    """
    y = (x - loc) / scale
    log_const = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * jnp.log(df * jnp.pi) - jnp.log(scale)
    log_prob = log_const - 0.5 * (df + 1) * jnp.log(1 + y**2 / df)
    return log_prob

# ==========================================
# 2. Data Loading and Preprocessing
# ==========================================

with open(script_dir/'science_irt.json', 'r') as f:
    raw_data = json.load(f)

# Convert to JAX arrays and adjust to 0-based indexing
data = {}
data['I'] = raw_data['I']
data['J'] = raw_data['J']
data['N'] = raw_data['N']
data['K'] = raw_data['K']

# Indices (Stan 1-based -> Python 0-based)
data['ii'] = jnp.array(raw_data['ii']) - 1
data['jj'] = jnp.array(raw_data['jj']) - 1

# Response y. Stan model uses categorical distribution on (y+1).
# This implies y in Stan should be 0-based (0, 1, ..., m).
# JSON data seems to be 1-based (based on snippet [1, 1, ...]).
# We convert to 0-based.
data['y'] = jnp.array(raw_data['y']) - 1

data['W'] = jnp.array(raw_data['W']) # Shape (J, K)

# Derived quantities
data['m'] = int(jnp.max(data['y'])) # Max category index

# Precompute W_adj (Transformed Data block)
# obtain_adjustments implementation
adj_mean = []
adj_scale = []

# First column (Intercept) is special case in Stan code
# adj[1, 1] = 0; adj[2, 1] = 1;
adj_mean.append(0.0)
adj_scale.append(1.0)

# Loop for remaining columns
# Stan loop: for (k in 2 : cols(W))
for k in range(1, data['K']):
    col = data['W'][:, k]
    min_w = jnp.min(col)
    max_w = jnp.max(col)
    
    # Check if binary (takes only min or max values)
    # minmax_count = sum(col == min_w || col == max_w)
    is_binary = jnp.all(jnp.logical_or(col == min_w, col == max_w))
    
    if is_binary:
        adj_mean.append(jnp.mean(col))
        adj_scale.append(max_w - min_w)
    else:
        adj_mean.append(jnp.mean(col))
        # Stan sd() is sample standard deviation
        adj_scale.append(jnp.std(col, ddof=1))

adj_mean = jnp.array(adj_mean)
adj_scale = jnp.array(adj_scale)

# Calculate W_adj
# W_adj[j, k] = (W[j, k] - adj[1, k]) / adj[2, k]
data['W_adj'] = (data['W'] - adj_mean) / adj_scale


# ==========================================
# 3. Dimension Functions
# ==========================================

def constrained_dim():
    """
    Output dimension of constrained parameters.
    alpha: I
    beta_free: I - 1
    kappa_free: m - 1
    theta: J
    lambda_adj: K
    """
    return data['I'] + (data['I'] ) + (data['m'] ) + data['J'] + data['K']

def unconstrained_dim():
    """
    Output dimension of unconstrained parameters.
    alpha (lower=0) -> I
    others unconstrained -> beta and kappa decreases by one
    """
    return constrained_dim()-2

# ==========================================
# 4. Transformation Functions
# ==========================================

def constrain_params(params_unc):
    """
    Convert unconstrained parameters to constrained dictionary.
    """
    I = data['I']
    J = data['J']
    K = data['K']
    m = data['m']
    
    idx = 0
    # alpha: vector<lower=0>[I]
    alpha_unc = params_unc[idx : idx+I]
    idx += I
    
    # beta_free: vector[I - 1]
    beta_free = params_unc[idx : idx+(I-1)]
    idx += (I-1)
    
    # kappa_free: vector[m - 1]
    kappa_free = params_unc[idx : idx+(m-1)]
    idx += (m-1)
    
    # theta: vector[J]
    theta = params_unc[idx : idx+J]
    idx += J
    
    # lambda_adj: vector[K]
    lambda_adj = params_unc[idx : idx+K]
    idx += K
    
    # Apply constraints and transforms
    alpha = jnp.exp(alpha_unc)
    
    # Transformed parameters construction
    # beta = append_row(beta_free, -1 * sum(beta_free))
    beta_last = -jnp.sum(beta_free, keepdims=True)
    beta = jnp.concatenate([beta_free, beta_last])
    
    # kappa = append_row(kappa_free, -1 * sum(kappa_free))
    kappa_last = -jnp.sum(kappa_free, keepdims=True)
    kappa = jnp.concatenate([kappa_free, kappa_last])
    
    return {
        'alpha': alpha,
        'beta': beta,       # Constructed sum-to-zero
        'kappa': kappa,     # Constructed sum-to-zero
        'theta': theta,
        'lambda_adj': lambda_adj,
    }

def unconstrain_params(params_con):
    """
    Convert constrained dictionary to unconstrained vector.
    """
    alpha = params_con['alpha']
    # For beta and kappa, we assume the input dictionary might have the full 
    # constructed vectors (from constrain_params output) or we need logic to extract free parts.
    # The prompt implies round-tripping.
    # If params_con has 'beta', we take first I-1 elements.
    beta = params_con['beta']
    kappa = params_con['kappa']
    theta = params_con['theta']
    lambda_adj = params_con['lambda_adj']
    
    alpha_unc = jnp.log(alpha)
    beta_free = beta[:-1]
    kappa_free = kappa[:-1]
    
    return jnp.concatenate([
        alpha_unc,
        beta_free,
        kappa_free,
        theta,
        lambda_adj
    ])

# ==========================================
# 5. Negative Log Posterior (NLP)
# ==========================================

def nlp(params_unc):
    """
    Negative Log Posterior.
    """
    # Unpack dimensions
    I = data['I']
    J = data['J']
    K = data['K']
    m = data['m']
    
    # --- Parameter Extraction & Transform ---
    idx = 0
    alpha_unc = params_unc[idx : idx+I]; idx += I
    beta_free = params_unc[idx : idx+(I-1)]; idx += (I-1)
    kappa_free = params_unc[idx : idx+(m-1)]; idx += (m-1)
    theta = params_unc[idx : idx+J]; idx += J
    lambda_adj = params_unc[idx : idx+K]; idx += K
    
    # Transform
    alpha = jnp.exp(alpha_unc)
    
    # Construct sum-to-zero vectors
    beta = jnp.concatenate([beta_free, -jnp.sum(beta_free, keepdims=True)])
    kappa = jnp.concatenate([kappa_free, -jnp.sum(kappa_free, keepdims=True)])
    
    # --- Jacobian Adjustment ---
    # Only alpha has a non-linear transform (log -> exp)
    # log |det J| = sum(alpha_unc) or sum(log(alpha))
    log_jac = jnp.sum(alpha_unc)
    
    # --- Priors ---
    
    # alpha ~ lognormal(0, 0.2)
    # Target: log(P(alpha)).
    # We have alpha_unc. 
    # log(P(alpha)) + log_jac = log_prob_normal(alpha_unc, 0, 0.2).
    # We can just sum normal logpdf on alpha_unc.
    lp_alpha = jnp.sum(norm.logpdf(alpha_unc, 0.0, 0.2))
    
    # beta ~ normal(0, 1) [on full vector]
    lp_beta = jnp.sum(norm.logpdf(beta, 0.0, 1.0))
    
    # kappa ~ normal(0, 1) [on full vector]
    lp_kappa = jnp.sum(norm.logpdf(kappa, 0.0, 1.0))
    
    # lambda_adj ~ student_t(3, 0, 1)
    lp_lambda = jnp.sum(student_t_logpdf(lambda_adj, 3.0, 0.0, 1.0))
    
    # theta ~ normal(W_adj * lambda_adj, 1)
    # Latent regression
    mu_theta = jnp.dot(data['W_adj'], lambda_adj)
    lp_theta = jnp.sum(norm.logpdf(theta, mu_theta, 1.0))
    
    # --- Likelihood ---
    
    # Vectorized GRSM
    # Model: P(y) based on unsummed logits.
    # Logic per observation n:
    # unsummed = append_row(0, alpha[i] * (theta[j] - beta[i] - kappa))
    # Note: alpha scales the difference, then kappa is subtracted? 
    # Standard GRSM: alpha_i * (theta_j - beta_i - kappa_k)
    # This distributes as: alpha_i*(theta_j - beta_i) - alpha_i*kappa_k
    
    ii = data['ii'] # indices into I
    jj = data['jj'] # indices into J
    y = data['y']   # observed category 0..m
    
    # Gather parameters for each observation
    a_n = alpha[ii]      # (N,)
    t_n = theta[jj]      # (N,)
    b_n = beta[ii]       # (N,)
    
    # Base difference for the person-item pair
    # (theta - beta)
    diff = t_n - b_n     # (N,)
    
    # Scale by alpha
    diff_scaled = a_n * diff # (N,)
    
    # Kappa term
    # kappa is (m,)
    # We need to scale kappa by alpha for each observation: alpha_n * kappa
    # Outer product for batch: (N, 1) * (1, m) -> (N, m)
    k_scaled = a_n[:, None] * kappa[None, :]
    
    # Steps: diff_scaled - k_scaled
    # Shape (N, m)
    logits_steps = diff_scaled[:, None] - k_scaled
    
    # Prepend 0 for the reference category (cumulative sum logic)
    # Shape becomes (N, m+1)
    # Concatenate along axis 1
    zeros = jnp.zeros((data['N'], 1))
    unsummed = jnp.concatenate([zeros, logits_steps], axis=1)
    
    # Cumulative sum to get the category logits
    # The probability of category k is proportional to exp(sum(unsummed[0...k]))
    logits_cum = jnp.cumsum(unsummed, axis=1) # (N, m+1)
    
    # Log Softmax to normalize
    log_probs = jax.nn.log_softmax(logits_cum, axis=1) # (N, m+1)
    
    # Select the log_prob for the observed y
    # y[n] is the column index for observation n
    # Use JAX advanced indexing
    n_indices = jnp.arange(data['N'])
    lp_likelihood = jnp.sum(log_probs[n_indices, y])
    
    # --- Total Posterior ---
    # Return negative log posterior
    total_lp = lp_alpha + lp_beta + lp_kappa + lp_lambda + lp_theta + lp_likelihood + log_jac
    
    return -total_lp