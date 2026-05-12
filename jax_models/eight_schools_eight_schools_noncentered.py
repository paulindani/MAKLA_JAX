import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm, cauchy
from pathlib import Path
script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'eight_schools.json', 'r') as f:
        data = json.load(f)
    return {
        'J': data['J'],
        'y': jnp.array(data['y']),
        'sigma': jnp.array(data['sigma'])
    }

_DATA = load_data()

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    theta_trans (J) + mu (1) + tau (1)
    """
    return _DATA['J'] + 1 + 1

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    theta_trans (J) + mu (1) + tau (1)
    """
    return _DATA['J'] + 1 + 1

# -----------------------------------------------------------------------------
# 3. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to a dictionary of 
    constrained parameters.
    
    Mapping:
    0..J-1: theta_trans (unconstrained) -> identity
    J:      mu (unconstrained) -> identity
    J+1:    tau (lower=0) -> exp transform
    """
    J = _DATA['J']
    
    theta_trans = params_unc[:J]
    mu = params_unc[J]
    tau_unc = params_unc[J+1]
    
    # tau is constrained lower=0, so unconstrained is log(tau)
    tau = jnp.exp(tau_unc)
    
    return {
        "theta_trans": theta_trans,
        "mu": mu,
        "tau": tau
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    theta_trans = params_con["theta_trans"]
    mu = params_con["mu"]
    tau = params_con["tau"]
    
    # Inverse transform for tau is log
    return jnp.concatenate([
        theta_trans,
        jnp.array([mu]),
        jnp.array([jnp.log(tau)])
    ])

# -----------------------------------------------------------------------------
# 4. Negative Log Posterior (NLP)
# -----------------------------------------------------------------------------

def nlp(params_unc):
    """
    Computes the negative log posterior density.
    Returns: - (log_prior + log_likelihood + log_jacobian)
    """
    # 1. Transform Parameters & Jacobian
    # ---------------------------------------------------
    J = _DATA['J']
    
    theta_trans = params_unc[:J]
    mu = params_unc[J]
    tau_unc = params_unc[J+1]
    
    tau = jnp.exp(tau_unc)
    
    # Log Jacobian for exp transform (y = log(x) -> x = exp(y)): 
    # J = dx/dy = exp(y) = x. 
    # log|J| = log(x) = y = tau_unc.
    log_jac = tau_unc
    
    # 2. Transformed Parameters
    # ---------------------------------------------------
    # theta = theta_trans * tau + mu
    theta = theta_trans * tau + mu
    
    # 3. Priors
    # ---------------------------------------------------
    log_prior = 0.0
    
    # theta_trans ~ normal(0, 1)
    log_prior += jnp.sum(norm.logpdf(theta_trans, loc=0.0, scale=1.0))
    
    # mu ~ normal(0, 5)
    log_prior += norm.logpdf(mu, loc=0.0, scale=5.0)
    
    # tau ~ cauchy(0, 5)
    log_prior += cauchy.logpdf(tau, loc=0.0, scale=5.0)
    
    # 4. Likelihood / Model
    # ---------------------------------------------------
    y = _DATA['y']
    sigma = _DATA['sigma']
    
    # y ~ normal(theta, sigma)
    log_lik = jnp.sum(norm.logpdf(y, loc=theta, scale=sigma))
    
    # 5. Total Probability
    # ---------------------------------------------------
    total_log_prob = log_prior + log_lik + log_jac
    
    return -total_log_prob