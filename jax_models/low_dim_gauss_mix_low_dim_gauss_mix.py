import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm, beta
from jax.scipy.special import logit, expit, logsumexp
from pathlib import Path
script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Parameter Transformations (Stan Reference Manual Specs)
# -----------------------------------------------------------------------------

def ordered_constrain(y):
    """
    Transforms unconstrained vector y (length K) to ordered x (length K).
    x[0] = y[0]
    x[k] = x[k-1] + exp(y[k]) for k > 0
    """
    K = y.shape[0]
    # y[0] is unconstrained
    # y[1:] are log differences
    x0 = y[0]
    if K > 1:
        diffs = jnp.exp(y[1:])
        # Use cumsum to build the sequence
        x_rest = jnp.cumsum(diffs)
        return jnp.concatenate([jnp.array([x0]), x0 + x_rest])
    return jnp.array([x0])

def ordered_unconstrain(x):
    """
    Transforms ordered x (length K) to unconstrained vector y (length K).
    y[0] = x[0]
    y[k] = log(x[k] - x[k-1]) for k > 0
    """
    K = x.shape[0]
    if K > 1:
        y0 = x[0]
        # Differences: x[1]-x[0], x[2]-x[1], ...
        diffs = x[1:] - x[:-1]
        return jnp.concatenate([jnp.array([y0]), jnp.log(diffs)])
    return x

def ordered_log_jacobian(y):
    """
    Computes log absolute determinant of Jacobian for ordered_constrain(y).
    The transform is x = cumsum([y[0], exp(y[1]), exp(y[2])...]).
    The Jacobian is lower triangular with diagonal elements: 1, exp(y[1]), exp(y[2])...
    Log det is sum(y[1:]).
    """
    if y.shape[0] > 1:
        return jnp.sum(y[1:])
    return 0.0

# -----------------------------------------------------------------------------
# 2. Data Loading and Dimensions
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'low_dim_gauss_mix.json', 'r') as f:
        data = json.load(f)
    return {
        'N': data['N'],
        'y': jnp.array(data['y'])
    }

_DATA = load_data()

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    mu (2) + sigma (2) + theta (1) = 5
    """
    return 5

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    mu (2) + sigma (2) + theta (1) = 5
    """
    return 5

# -----------------------------------------------------------------------------
# 3. Param Conversion Functions
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to a dictionary of 
    constrained parameters.
    
    Mapping:
    0-1: mu (ordered[2]) -> ordered transform
    2-3: sigma (array[2] lower=0) -> exp transform
    4: theta (lower=0, upper=1) -> expit transform
    """
    idx = 0
    
    # mu: ordered[2]
    mu_unc = params_unc[idx : idx + 2]
    mu = ordered_constrain(mu_unc)
    idx += 2
    
    # sigma: array[2] lower=0
    sigma_unc = params_unc[idx : idx + 2]
    sigma = jnp.exp(sigma_unc)
    idx += 2
    
    # theta: lower=0, upper=1
    theta_unc = params_unc[idx]
    theta = expit(theta_unc)
    idx += 1
    
    return {
        "mu": mu,
        "sigma": sigma,
        "theta": theta
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    mu = ordered_unconstrain(params_con['mu'])
    sigma = jnp.log(params_con['sigma'])
    theta = logit(params_con['theta'])
    
    return jnp.concatenate([
        mu,
        sigma,
        jnp.array([theta])
    ])

# -----------------------------------------------------------------------------
# 4. Negative Log Posterior (NLP)
# -----------------------------------------------------------------------------

def log_mix(theta, lp1, lp2):
    """
    Log mixture density: log(theta * exp(lp1) + (1-theta) * exp(lp2))
    = log_sum_exp(log(theta) + lp1, log(1-theta) + lp2)
    """
    log_theta = jnp.log(theta)
    log_one_minus_theta = jnp.log(1.0 - theta)
    return jnp.logaddexp(log_theta + lp1, log_one_minus_theta + lp2)

def nlp(params_unc):
    """
    Computes the negative log posterior density.
    Returns: - (log_prior + log_likelihood + log_jacobian)
    """
    # 1. Transform Parameters & Jacobian
    # ---------------------------------------------------
    idx = 0
    ljd = 0.0
    
    # mu
    mu_unc = params_unc[idx : idx + 2]
    mu = ordered_constrain(mu_unc)
    ljd += ordered_log_jacobian(mu_unc)
    idx += 2
    
    # sigma
    sigma_unc = params_unc[idx : idx + 2]
    sigma = jnp.exp(sigma_unc)
    ljd += jnp.sum(sigma_unc) # log|J| for exp is sum(y)
    idx += 2
    
    # theta
    theta_unc = params_unc[idx]
    theta = expit(theta_unc)
    # log|J| for expit(y) is log(exp(y)/(1+exp(y))^2) = y - 2*log1pexp(y)
    # Or simply log(theta) + log(1-theta)
    ljd += jnp.log(theta) + jnp.log(1.0 - theta)
    idx += 1
    
    # 2. Priors
    # ---------------------------------------------------
    log_prior = 0.0
    
    # sigma ~ normal(0, 2); (vectorized)
    log_prior += jnp.sum(norm.logpdf(sigma, 0.0, 2.0))
    
    # mu ~ normal(0, 2); (vectorized)
    log_prior += jnp.sum(norm.logpdf(mu, 0.0, 2.0))
    
    # theta ~ beta(5, 5);
    # JAX beta logpdf is (a-1)log(x) + (b-1)log(1-x) - lbeta(a,b)
    log_prior += beta.logpdf(theta, 5.0, 5.0)
    
    # 3. Likelihood
    # ---------------------------------------------------
    # target += log_mix(theta, normal_lpdf(y[n] | mu[1], sigma[1]), normal_lpdf(y[n] | mu[2], sigma[2]))
    # Vectorized over N data points
    
    y = _DATA['y']
    
    # Component 1 log likelihoods
    lp1 = norm.logpdf(y, mu[0], sigma[0])
    
    # Component 2 log likelihoods
    lp2 = norm.logpdf(y, mu[1], sigma[1])
    
    # Mixture
    log_lik_per_point = log_mix(theta, lp1, lp2)
    log_lik = jnp.sum(log_lik_per_point)
    
    # 4. Total Probability
    # ---------------------------------------------------
    total_log_prob = log_prior + log_lik + ljd
    
    return -total_log_prob