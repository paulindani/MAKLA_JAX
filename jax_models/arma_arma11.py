import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm, cauchy

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------
from pathlib import Path
script_dir = Path(__file__).parent

# Load the data
# We load this globally so it is accessible to the nlp function

def load_data():
    with open(script_dir / 'arma.json', 'r') as f:
        data = json.load(f)
    return {
        'T': data['T'],
        'y': jnp.array(data['y'])
    }

_DATA = load_data()

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    mu (1) + phi (1) + theta (1) + sigma (1) = 4
    """
    return 4

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    mu (1) + phi (1) + theta (1) + sigma (1) = 4
    """
    return 4

# -----------------------------------------------------------------------------
# 3. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to a dictionary of 
    constrained parameters.
    
    Mapping:
    0: mu (unconstrained)
    1: phi (unconstrained)
    2: theta (unconstrained)
    3: sigma (lower=0) -> exp transform
    """
    mu = params_unc[0]
    phi = params_unc[1]
    theta = params_unc[2]
    # sigma is constrained lower=0, so unconstrained is log(sigma)
    sigma = jnp.exp(params_unc[3])
    
    return {
        "mu": mu,
        "phi": phi,
        "theta": theta,
        "sigma": sigma
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    mu = params_con["mu"]
    phi = params_con["phi"]
    theta = params_con["theta"]
    sigma = params_con["sigma"]
    
    # Inverse transform for sigma is log
    return jnp.array([mu, phi, theta, jnp.log(sigma)])

# -----------------------------------------------------------------------------
# 4. Negative Log Posterior (NLP)
# -----------------------------------------------------------------------------

def nlp(params_unc):
    """
    Computes the negative log posterior density.
    Returns: - (log_prior + log_likelihood + log_jacobian)
    """
    # [cite_start]1. Transform Parameters & Jacobian [cite: 53]
    # ---------------------------------------------------
    mu = params_unc[0]
    phi = params_unc[1]
    theta = params_unc[2]
    sigma_unc = params_unc[3]
    
    sigma = jnp.exp(sigma_unc)
    
    # Log Jacobian for exp transform (y = log(x) -> x = exp(y)): 
    # J = dx/dy = exp(y) = x. 
    # log|J| = log(x) = y.
    log_jac = sigma_unc
    
    # [cite_start]2. Priors [cite: 54-55]
    # ---------------------------------------------------
    lp_prior = 0.0
    lp_prior += norm.logpdf(mu, 0.0, 10.0)
    lp_prior += norm.logpdf(phi, 0.0, 2.0)
    lp_prior += norm.logpdf(theta, 0.0, 2.0)
    lp_prior += cauchy.logpdf(sigma, 0.0, 2.5)
    
    # 3. Likelihood / Model
    # ---------------------------------------------------
    y = _DATA['y']
    T = _DATA['T']
    
    # [cite_start]Initial step t=1 (Python index 0) [cite: 56]
    # nu[1] = mu + phi * mu
    nu_0 = mu + phi * mu
    err_0 = y[0] - nu_0
    
    # Log likelihood for the first observation
    lp_lik = norm.logpdf(err_0, 0.0, sigma)
    
    # [cite_start]Recursive step for t=2 to T (Python indices 1 to T-1) [cite: 57-58]
    # nu[t] = mu + phi * y[t-1] + theta * err[t-1]
    # err[t] = y[t] - nu[t]
    
    # We use jax.lax.scan for efficiency
    # Inputs to scan: y_current (y[t]), y_prev (y[t-1])
    # Carry: err_prev (err[t-1])
    
    y_curr_seq = y[1:] # y[1] to y[T-1]
    y_prev_seq = y[:-1] # y[0] to y[T-2]
    
    def scan_step(err_prev, inputs):
        y_curr, y_prev = inputs
        
        # ARMA(1,1) recursion
        nu_t = mu + phi * y_prev + theta * err_prev
        err_t = y_curr - nu_t
        
        # Calculate log density contribution
        log_p = norm.logpdf(err_t, 0.0, sigma)
        
        return err_t, log_p

    # Run scan
    _, log_probs = jax.lax.scan(scan_step, err_0, (y_curr_seq, y_prev_seq))
    
    # Sum up likelihoods
    lp_lik += jnp.sum(log_probs)
    
    # 4. Total Probability
    # ---------------------------------------------------
    total_log_prob = lp_prior + lp_lik + log_jac
    
    return -total_log_prob