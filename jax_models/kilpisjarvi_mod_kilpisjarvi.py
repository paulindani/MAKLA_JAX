import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'kilpisjarvi_mod.json', 'r') as f:
        data = json.load(f)
    return {
        'N': data['N'],
        'x': jnp.array(data['x']),
        'y': jnp.array(data['y']),
        'xpred': data['xpred'],
        # Prior hyperparameters are passed as data in this model.
        'pmualpha': float(data['pmualpha']),
        'psalpha':  float(data['psalpha']),
        'pmubeta':  float(data['pmubeta']),
        'psbeta':   float(data['psbeta']),
    }

_DATA = load_data()

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    alpha (1) + beta (1) + sigma (1) = 3
    """
    return 3

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    alpha (1) + beta (1) + sigma (1) = 3
    """
    return 3

# -----------------------------------------------------------------------------
# 3. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to a dictionary of 
    constrained parameters.
    
    Mapping:
    0: alpha (unconstrained)
    1: beta (unconstrained)
    2: sigma (lower=0) -> exp transform
    """
    alpha = params_unc[0]
    beta = params_unc[1]
    # sigma is constrained lower=0, so unconstrained is log(sigma)
    sigma = jnp.exp(params_unc[2])
    
    return {
        "alpha": alpha,
        "beta": beta,
        "sigma": sigma
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    alpha = params_con["alpha"]
    beta = params_con["beta"]
    sigma = params_con["sigma"]
    
    # Inverse transform for sigma is log
    return jnp.array([alpha, beta, jnp.log(sigma)])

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
    alpha = params_unc[0]
    beta = params_unc[1]
    sigma_unc = params_unc[2]
    
    sigma = jnp.exp(sigma_unc)
    
    # Log Jacobian for exp transform (y = log(x) -> x = exp(y)): 
    # J = dx/dy = exp(y) = x. 
    # log|J| = log(x) = y = sigma_unc.
    log_jac = sigma_unc
    
    # 2. Priors  — match Stan: alpha ~ normal(pmualpha, psalpha),
    #                          beta  ~ normal(pmubeta,  psbeta),
    #                          sigma — NO explicit prior (only the lower=0
    #                          constraint, contributing log_jac = sigma_unc).
    # The earlier hard-coded N(0, 10) priors on all three parameters did not
    # match the Stan model, which is parametric in (pmualpha, psalpha,
    # pmubeta, psbeta) loaded from the data file, and uses an implicit
    # uniform prior for sigma.
    lp_prior  = norm.logpdf(alpha, _DATA['pmualpha'], _DATA['psalpha'])
    lp_prior += norm.logpdf(beta,  _DATA['pmubeta'],  _DATA['psbeta'])
    
    # 3. Likelihood / Model
    # ---------------------------------------------------
    x = _DATA['x']
    y = _DATA['y']
    
    # Transformed parameter mu
    mu = alpha + beta * x
    
    # y ~ normal(mu, sigma)
    lp_lik = jnp.sum(norm.logpdf(y, mu, sigma))
    
    # 4. Total Probability
    # ---------------------------------------------------
    total_log_prob = lp_prior + lp_lik + log_jac
    
    return -total_log_prob