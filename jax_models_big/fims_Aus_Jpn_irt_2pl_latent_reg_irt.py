import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm, bernoulli
from jax.scipy.special import gammaln, expit
from pathlib import Path
script_dir = Path(__file__).parent

# ==========================================
# 1. Custom Distribution Functions
# ==========================================

def lognorm_logpdf(x, s, loc=0, scale=1):
    """
    Log PDF of the log-normal distribution.
    Matches scipy.stats.lognorm.logpdf(x, s, loc, scale).
    Stan parameterization: lognormal(mu, sigma) -> log(X) ~ N(mu, sigma).
    Scipy parameterization: s=sigma, scale=exp(mu).
    """
    # x must be > 0.
    # y = (x - loc) / scale. log(y) ~ N(0, s).
    # We assume loc=0.
    y = x - loc
    # Protect against non-positive x for gradient safety
    log_y = jnp.log(jnp.maximum(y, 1e-30))
    log_scale = jnp.log(scale)
    
    # log(1 / (s * y * sqrt(2pi))) - 0.5 * ((log_y - 0) / s)^2 / scale?
    # Standard formula: -log(y*s*sqrt(2pi)) - (log(y)-log(scale))^2 / (2s^2)
    
    log_pdf = -jnp.log(y) - jnp.log(s) - 0.5 * jnp.log(2 * jnp.pi) - \
              0.5 * ((log_y - log_scale) / s)**2
              
    return jnp.where(y > 0, log_pdf, -jnp.inf)

def student_t_logpdf(x, df, loc=0, scale=1):
    """
    Log PDF of the Student's t distribution.
    """
    y = (x - loc) / scale
    log_const = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * jnp.log(df * jnp.pi) - jnp.log(scale)
    log_prob = log_const - 0.5 * (df + 1) * jnp.log(1 + y**2 / df)
    return log_prob

# ==========================================
# 2. Data Loading and Preprocessing
# ==========================================

with open(script_dir/'fims_Aus_Jpn_irt.json', 'r') as f:
    raw_data = json.load(f)

data = {}
data['I'] = raw_data['I']
data['J'] = raw_data['J']
data['N'] = raw_data['N']
data['K'] = raw_data['K']

# Indices (Stan 1-based -> Python 0-based)
data['ii'] = jnp.array(raw_data['ii']) - 1
data['jj'] = jnp.array(raw_data['jj']) - 1
data['y'] = jnp.array(raw_data['y'])

data['W'] = jnp.array(raw_data['W']) # Shape (J, K)

# Implement 'obtain_adjustments' logic from Stan
# Stan: adj[1, k] is mean/centering, adj[2, k] is scale.
adj_mean = []
adj_scale = []

# Column 1 (index 0) is intercept
adj_mean.append(0.0)
adj_scale.append(1.0)

# Remaining columns
for k in range(1, data['K']):
    col = data['W'][:, k]
    min_w = jnp.min(col)
    max_w = jnp.max(col)
    
    # Check if binary (takes only min or max values)
    # Stan logic: sum(col == min || col == max) == rows
    is_binary = jnp.all(jnp.logical_or(col == min_w, col == max_w))
    
    if is_binary:
        adj_mean.append(jnp.mean(col))
        adj_scale.append(max_w - min_w)
    else:
        adj_mean.append(jnp.mean(col))
        # Stan sd() is sample std (ddof=1)
        # adj[2, k] = sd(...) * 2
        std_val = jnp.std(col, ddof=1)
        adj_scale.append(std_val * 2)

data['adj_mean'] = jnp.array(adj_mean)
data['adj_scale'] = jnp.array(adj_scale)

# Calculate W_adj
# W_adj[j, k] = (W[j, k] - adj[1, k]) / adj[2, k]
data['W_adj'] = (data['W'] - data['adj_mean']) / data['adj_scale']

# ==========================================
# 3. Dimension Functions
# ==========================================

def constrained_dim():
    """
    alpha (I) + beta_free (I-1) + theta (J) + lambda_adj (K)
    """
    return data['I'] + (data['I'] ) + data['J'] + data['K']

def unconstrained_dim():
    """
    Constraints: alpha > 0 (log transform), sum_i beta_i=0.
    Dimension of beta decreases by 1 due to constraint.
    """
    return constrained_dim()-1

# ==========================================
# 4. Transform Functions
# ==========================================

def constrain_params(params_unc):
    """
    Transforms unconstrained vector to constrained dictionary.
    """
    I = data['I']
    J = data['J']
    K = data['K']
    
    idx = 0
    # alpha: vector<lower=0>[I]
    alpha_unc = params_unc[idx : idx+I]
    idx += I
    
    # beta_free: vector[I - 1]
    beta_free = params_unc[idx : idx+(I-1)]
    idx += (I-1)
    
    # theta: vector[J]
    theta = params_unc[idx : idx+J]
    idx += J
    
    # lambda_adj: vector[K]
    lambda_adj = params_unc[idx : idx+K]
    idx += K
    
    # Apply transforms
    alpha = jnp.exp(alpha_unc)
    
    # Construct beta (sum-to-zero)
    # beta = append_row(beta_free, -1 * sum(beta_free))
    beta_last = -jnp.sum(beta_free, keepdims=True)
    beta = jnp.concatenate([beta_free, beta_last])
    
    return {
        'alpha': alpha,
        'beta': beta,
        'theta': theta,
        'lambda_adj': lambda_adj,
        # Helper for round-tripping
        #'beta_free': beta_free 
    }

def unconstrain_params(params_con):
    """
    Transforms constrained dictionary to unconstrained vector.
    """
    alpha = params_con['alpha']
    # If 'beta' is full length I, extract free part. 
    # If params_con comes from constrain_params, it might have 'beta_free'.
    if 'beta_free' in params_con:
        beta_free = params_con['beta_free']
    else:
        # Assume 'beta' is provided and is length I
        beta_free = params_con['beta'][:-1]
        
    theta = params_con['theta']
    lambda_adj = params_con['lambda_adj']
    
    alpha_unc = jnp.log(alpha)
    
    return jnp.concatenate([
        alpha_unc,
        beta_free,
        theta,
        lambda_adj
    ])

# ==========================================
# 5. Negative Log Posterior (NLP)
# ==========================================

def nlp(params_unc):
    """
    Calculates the Negative Log Posterior.
    """
    I = data['I']
    J = data['J']
    K = data['K']
    
    # --- 1. Extract and Transform ---
    idx = 0
    alpha_unc = params_unc[idx : idx+I]; idx += I
    beta_free = params_unc[idx : idx+(I-1)]; idx += (I-1)
    theta = params_unc[idx : idx+J]; idx += J
    lambda_adj = params_unc[idx : idx+K]; idx += K
    
    alpha = jnp.exp(alpha_unc)
    beta = jnp.concatenate([beta_free, -jnp.sum(beta_free, keepdims=True)])
    
    # --- 2. Jacobian Adjustment ---
    # For alpha = exp(alpha_unc), log|dx/dy| = alpha_unc
    log_jac = jnp.sum(alpha_unc)
    
    # --- 3. Priors ---
    
    # alpha ~ lognormal(0.5, 1)
    # Stan parameterization: log(alpha) ~ Normal(0.5, 1)
    # Scipy/Custom parameterization: s=1, scale=exp(0.5)
    # Note: Using alpha (constrained) for the evaluation + Jacobian
    lp_alpha = jnp.sum(lognorm_logpdf(alpha, s=1.0, scale=jnp.exp(0.5)))
    
    # beta ~ normal(0, 1)
    # Prior is on the transformed parameter beta (vector of size I)
    lp_beta = jnp.sum(norm.logpdf(beta, 0.0, 1.0))
    
    # lambda_adj ~ student_t(3, 0, 1)
    lp_lambda = jnp.sum(student_t_logpdf(lambda_adj, 3.0, 0.0, 1.0))
    
    # theta ~ normal(W_adj * lambda_adj, 1)
    # Latent regression
    mu_theta = jnp.dot(data['W_adj'], lambda_adj)
    lp_theta = jnp.sum(norm.logpdf(theta, mu_theta, 1.0))
    
    # --- 4. Likelihood ---
    
    # y ~ bernoulli_logit(alpha[ii] * (theta[jj] - beta[ii]))
    
    # Vectorized indexing
    ii = data['ii'] # 0-based indices
    jj = data['jj'] # 0-based indices
    y = data['y']
    
    # Gather parameters
    a_n = alpha[ii]
    t_n = theta[jj]
    b_n = beta[ii]
    
    logits = a_n * (t_n - b_n)
    
    # Bernoulli Logit Log Probability
    # log(p) if y=1, log(1-p) if y=0
    # bernoulli_logit_lpmf(y | logits)
    # log_sigmoid(logits) if y=1
    # log_sigmoid(-logits) if y=0
    
    lp_likelihood = jnp.sum(
        y * jax.nn.log_sigmoid(logits) + 
        (1 - y) * jax.nn.log_sigmoid(-logits)
    )
    
    # --- 5. Total ---
    total_lp = lp_alpha + lp_beta + lp_lambda + lp_theta + lp_likelihood + log_jac
    
    return -total_lp