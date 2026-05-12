import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import json
from pathlib import Path
script_dir = Path(__file__).parent

# Load the data
# We load this globally so it is accessible to the nlp function
with open(script_dir / 'arK.json', 'r') as f:
    data = json.load(f)

K_val = data['K']
T_val = data['T']
y_val = jnp.array(data['y'])

def constrained_dim():
    """
    Returns the number of scalar parameters in the constrained space.
    alpha (1) + beta (K) + sigma (1)
    """
    return 1 + K_val + 1

def unconstrained_dim():
    """
    Returns the dimension of the unconstrained parameter vector.
    alpha (1) + beta (K) + sigma (1)
    """
    return 1 + K_val + 1

def constrain_params(params_unc):
    """
    Transforms unconstrained parameters to constrained parameters.
    
    Structure of params_unc:
    - alpha: index 0
    - beta: indices 1 to K
    - sigma: index K+1 (log-transformed)
    """
    alpha = params_unc[0]
    beta = params_unc[1:1+K_val]
    # sigma is constrained to be positive, so unconstrained is log(sigma)
    sigma = jnp.exp(params_unc[1+K_val])
    
    return {
        'alpha': alpha,
        'beta': beta,
        'sigma': sigma
    }

def unconstrain_params(params_con):
    """
    Transforms constrained parameters to unconstrained parameters.
    Expects params_con to be a dictionary with keys 'alpha', 'beta', 'sigma'.
    """
    alpha = jnp.array([params_con['alpha']])
    beta = jnp.array(params_con['beta'])
    sigma = jnp.array([jnp.log(params_con['sigma'])])
    
    return jnp.concatenate([alpha, beta, sigma])

def nlp(params_unc):
    """
    Negative Log Posterior (NLP).
    Returns - (log_prior + log_likelihood + log_jacobian).
    """
    # 1. Transform parameters and get Jacobian
    # alpha and beta are unconstrained in the model, so identity transform
    # sigma is lower-bounded by 0: sigma = exp(sigma_unc)
    # Log Jacobian for exp transform is sigma_unc (or log(sigma))
    
    alpha = params_unc[0]
    beta = params_unc[1:1+K_val]
    sigma_unc = params_unc[1+K_val]
    sigma = jnp.exp(sigma_unc)
    
    log_jac = sigma_unc
    
    # 2. Priors
    # alpha ~ normal(0, 10)
    lp_alpha = stats.norm.logpdf(alpha, 0.0, 10.0)
    
    # beta ~ normal(0, 10)
    # Sum over the K elements of beta
    lp_beta = jnp.sum(stats.norm.logpdf(beta, 0.0, 10.0))
    
    # sigma ~ cauchy(0, 2.5)
    lp_sigma = stats.cauchy.logpdf(sigma, 0.0, 2.5)
    
    # 3. Likelihood
    # Model: y[t] ~ normal(mu[t], sigma) for t in (K+1)..T (Stan 1-based)
    # This corresponds to indices K..T-1 (Python 0-based)
    # mu[t] = alpha + sum(beta[k] * y[t-k]) for k in 1..K
    
    # We construct the design matrix of lagged values efficiently
    # y_obs is the target vector: y[K] ... y[T-1]
    y_obs = y_val[K_val:T_val]
    
    # Construct predictors
    # For a target y[t] (where t >= K), we need [y[t-1], y[t-2], ..., y[t-K]]
    # This corresponds to beta[0], beta[1], ..., beta[K-1] (Python indexing of beta)
    
    # We stack slices of y to create the design matrix X
    # Column k (0-based) corresponds to lag k+1: y[t-(k+1)]
    # Range of t is K to T-1
    # For k=0 (lag 1): y[K-1] ... y[T-2] -> slice y[K-1 : T-1]
    # For k=K-1 (lag K): y[0] ... y[T-1-K] -> slice y[0 : T-K]
    
    lags = []
    for k in range(1, K_val + 1):
        # Slice for lag k
        lag_slice = y_val[K_val - k : T_val - k]
        lags.append(lag_slice)
        
    X = jnp.stack(lags, axis=1) # Shape (T-K, K)
    
    # Compute mu vector: alpha + X . beta
    mu_vec = alpha + jnp.dot(X, beta)
    
    # Calculate log likelihood for all observations
    lp_likelihood = jnp.sum(stats.norm.logpdf(y_obs, mu_vec, sigma))
    
    # 4. Total Log Probability
    log_prob = lp_alpha + lp_beta + lp_sigma + lp_likelihood + log_jac
    
    return -log_prob