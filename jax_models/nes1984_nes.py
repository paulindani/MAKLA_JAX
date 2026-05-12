import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from pathlib import Path
script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Load Data and Transformed Data
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'nes1984.json', 'r') as f:
        data = json.load(f)
    
    N = data['N']
    age_discrete = jnp.array(data['age_discrete'])
    
    # Transformed data calculations (as defined in the Stan model)
    # age30_44 = (age_discrete == 2)
    # age45_64 = (age_discrete == 3)
    # age65up  = (age_discrete == 4)
    # Cast booleans to floats for regression arithmetic
    age30_44 = (age_discrete == 2).astype(float)
    age45_64 = (age_discrete == 3).astype(float)
    age65up = (age_discrete == 4).astype(float)
    
    return {
        'N': N,
        'partyid7': jnp.array(data['partyid7']),
        'real_ideo': jnp.array(data['real_ideo']),
        'race_adj': jnp.array(data['race_adj']),
        'educ1': jnp.array(data['educ1']),
        'gender': jnp.array(data['gender']),
        'income': jnp.array(data['income']),
        'age30_44': age30_44,
        'age45_64': age45_64,
        'age65up': age65up
    }

# Load data globally for use in nlp
_DATA = load_data()

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    beta (vector[9]) + sigma (real)
    """
    return 9 + 1

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    beta (vector[9]) + sigma (real)
    """
    return 9 + 1

# -----------------------------------------------------------------------------
# 3. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to a dictionary of 
    constrained parameters.
    
    Mapping:
    0-8: beta (vector[9], unconstrained) -> identity
    9:   sigma (real, lower=0) -> exp transform
    """
    # beta: indices 0 to 8
    beta = params_unc[0:9]
    
    # sigma: index 9
    sigma_unc = params_unc[9]
    sigma = jnp.exp(sigma_unc)
    
    return {
        "beta": beta,
        "sigma": sigma
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    beta = params_con["beta"]
    sigma = params_con["sigma"]
    
    # Inverse transform for sigma is log
    return jnp.concatenate([beta, jnp.array([jnp.log(sigma)])])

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
    beta = params_unc[0:9]
    sigma_unc = params_unc[9]
    
    sigma = jnp.exp(sigma_unc)
    
    # Log Jacobian for exp transform (y = log(x) -> x = exp(y)): 
    # J = dx/dy = exp(y) = x. 
    # log|J| = log(x) = y = sigma_unc.
    log_jac = sigma_unc
    
    # 2. Priors
    # ---------------------------------------------------
    # The Stan model provided does not explicitly specify priors for beta or sigma.
    # This implies improper flat priors on the *constrained* space.
    # log_prior = 0.0
    log_prior = 0.0
    
    # 3. Likelihood / Model
    # ---------------------------------------------------
    # Model equation:
    # partyid7 ~ normal(beta[1] + beta[2]*real_ideo + ... , sigma)
    # Stan is 1-based, Python is 0-based.
    
    # Data vectors
    partyid7 = _DATA['partyid7']
    real_ideo = _DATA['real_ideo']
    race_adj = _DATA['race_adj']
    educ1 = _DATA['educ1']
    gender = _DATA['gender']
    income = _DATA['income']
    age30_44 = _DATA['age30_44']
    age45_64 = _DATA['age45_64']
    age65up = _DATA['age65up']
    
    # Linear predictor calculation
    # beta[0] is Intercept (beta[1] in Stan)
    mu = (beta[0] + 
          beta[1] * real_ideo + 
          beta[2] * race_adj + 
          beta[3] * age30_44 + 
          beta[4] * age45_64 + 
          beta[5] * age65up + 
          beta[6] * educ1 + 
          beta[7] * gender + 
          beta[8] * income)
    
    # Log likelihood
    log_lik = jnp.sum(norm.logpdf(partyid7, loc=mu, scale=sigma))
    
    # 4. Total Probability
    # ---------------------------------------------------
    total_log_prob = log_prior + log_lik + log_jac
    
    return -total_log_prob