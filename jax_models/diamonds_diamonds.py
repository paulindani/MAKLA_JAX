import json
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm, t as student_t
from pathlib import Path
script_dir = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1. Load Data and Implement Transformed Data
# -----------------------------------------------------------------------------

def load_data():
    with open(script_dir/'diamonds.json', 'r') as f:
        data = json.load(f)
    
    N = data['N']
    K = data['K']
    Y = jnp.array(data['Y'])
    X = jnp.array(data['X']) # Shape (N, K)
    prior_only = data['prior_only']
    
    # Transformed Data Block Implementation
    # int Kc = K - 1;
    # matrix[N, Kc] Xc;
    # vector[Kc] means_X;
    # for (i in 2 : K) { ... }
    
    # Stan uses 1-based indexing. 2:K corresponds to columns 1 to K-1 in Python (0-based).
    # We extract columns 1 through K-1.
    X_sub = X[:, 1:] 
    
    # Calculate means
    means_X = jnp.mean(X_sub, axis=0)
    
    # Center X
    Xc = X_sub - means_X
    
    return {
        'N': N,
        'Y': Y,
        'K': K,
        'Xc': Xc,
        'prior_only': prior_only
    }

_DATA = load_data()
_Kc = _DATA['K'] - 1

# -----------------------------------------------------------------------------
# 2. Dimensions
# -----------------------------------------------------------------------------

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    b (Kc) + Intercept (1) + sigma (1)
    """
    return _Kc + 1 + 1

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    b (Kc) + Intercept (1) + sigma (1)
    """
    return _Kc + 1 + 1

# -----------------------------------------------------------------------------
# 3. Parameter Transformations
# -----------------------------------------------------------------------------

def constrain_params(params_unc):
    """
    Converts unconstrained parameters (flat vector) to a dictionary of 
    constrained parameters.
    
    Layout of params_unc:
    [0 : Kc]        -> b
    [Kc]            -> Intercept
    [Kc+1]          -> sigma (log transformed)
    """
    b = params_unc[0:_Kc]
    Intercept = params_unc[_Kc]
    sigma_unc = params_unc[_Kc+1]
    
    sigma = jnp.exp(sigma_unc)
    
    return {
        "b": b,
        "Intercept": Intercept,
        "sigma": sigma
    }

def unconstrain_params(params_con):
    """
    Converts a dictionary of constrained parameters to an unconstrained 
    flat vector.
    """
    b = params_con["b"]
    Intercept = params_con["Intercept"]
    sigma = params_con["sigma"]
    
    return jnp.concatenate([
        b,
        jnp.array([Intercept]),
        jnp.array([jnp.log(sigma)])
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
    b = params_unc[0:_Kc]
    Intercept = params_unc[_Kc]
    sigma_unc = params_unc[_Kc+1]
    
    sigma = jnp.exp(sigma_unc)
    log_jac = sigma_unc # log|d(exp(x))/dx| = x
    
    # 2. Priors
    # ---------------------------------------------------
    log_prior = 0.0
    
    # b ~ normal(0, 1)
    log_prior += jnp.sum(norm.logpdf(b, loc=0, scale=1))
    
    # Intercept ~ student_t(3, 8, 10)
    # JAX student_t args: x, df, loc, scale
    log_prior += student_t.logpdf(Intercept, df=3, loc=8, scale=10)
    
    # sigma ~ student_t(3, 0, 10) truncated > 0
    # Stan line: target += student_t_lpdf(sigma | 3, 0, 10) - 1 * student_t_lccdf(0 | 3, 0, 10);
    # lccdf(0 | 3, 0, 10) for centered t-dist is log(0.5).
    # So we add logpdf(sigma) - log(0.5).
    lpdf_sigma = student_t.logpdf(sigma, df=3, loc=0, scale=10)
    lccdf_0 = jnp.log(0.5) 
    log_prior += lpdf_sigma - lccdf_0
    
    # 3. Likelihood
    # ---------------------------------------------------
    if _DATA['prior_only'] == 0:
        Y = _DATA['Y']
        Xc = _DATA['Xc']
        
        # GLM: Y ~ normal(Xc * b + Intercept, sigma)
        mu = jnp.dot(Xc, b) + Intercept
        log_lik = jnp.sum(norm.logpdf(Y, loc=mu, scale=sigma))
    else:
        log_lik = 0.0
        
    # 4. Total Probability
    # ---------------------------------------------------
    total_log_prob = log_prior + log_lik + log_jac
    
    return -total_log_prob