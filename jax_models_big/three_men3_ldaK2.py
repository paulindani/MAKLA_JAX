"""
LDA model (PosteriorDB three_men3-ldaK2) translated to JAX.

Stan model:
    parameters {
      array[M] simplex[K] theta;   // topic dist for doc m
      array[K] simplex[V] phi;     // word dist for topic k
    }
    model {
      theta[m] ~ dirichlet(1)  for m in 1:M
      phi[k]   ~ dirichlet(1)  for k in 1:K
      for n in 1:N: target += log_sum_exp_k log(theta[doc[n], k]) + log(phi[k, w[n]])
    }

Key conventions matched to Stan 2.36+:

* Simplex constrain: softmax(sum_to_zero_constrain(y)).
  Stan switched from stick-breaking to ILR/sum-to-zero+softmax in 2.36+;
  see stan-dev/math, stan/math/prim/constraint/simplex_constrain.hpp.
  The inverse sum-to-zero constrain (R^N -> R^(N+1) with sum 0) is, in 1-based:
      w_n  = y_n / sqrt(n(n+1))
      z_1  = sum_{n=1}^N w_n
      z_{k+1} = sum_{n=k+1}^N w_n - k * w_k        for k = 1 .. N

* Log Jacobian: sum(log simplex) + 0.5 * log(K), where K = N+1.

* Layout in the unconstrained vector (verified empirically with bridgestan
  param_constrain on this model): each simplex's (K-1) unc values form a
  CONTIGUOUS block. So for `array[M] simplex[K] theta`, the M blocks of
  length (K-1) are concatenated; for `array[K] simplex[V] phi`, the K blocks
  of length (V-1) are concatenated. Stan's param_unc_names() *labels* phi
  positions in interleaved (k-fast) form, but the actual transform consumes
  contiguous blocks.

* Dirichlet(1) log-normalizing constants: log p(x; alpha=1_K) = log Gamma(K).
  Stan includes these in log_density when propto=False.
"""
import json
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp, gammaln
from pathlib import Path

script_dir = Path(__file__).parent

# --- Data ---
with open(script_dir / 'three_men3.json', 'r') as f:
    data = json.load(f)

# Stan uses 1-based indexing
data['w']   = jnp.asarray(data['w'])   - 1   # word index in [0, V-1]
data['doc'] = jnp.asarray(data['doc']) - 1   # doc  index in [0, M-1]
data['K']   = 2                              # fixed in the Stan file


# --- Dimensions ---

def constrained_dim():
    M = data['M']; V = data['V']; K = data['K']
    return M * K + K * V                       # theta + phi flat sizes

def unconstrained_dim():
    M = data['M']; V = data['V']; K = data['K']
    return M * (K - 1) + K * (V - 1)


# --- Simplex transform: softmax(sum_to_zero_constrain(y)) ---

def sum_to_zero_constrain(y):
    """
    Inverse sum-to-zero transform. Maps y of shape (..., N) to z of shape
    (..., N+1) with sum(z, axis=-1) == 0.

    Vectorised form of the Stan loop in
    stan/math/prim/constraint/simplex_constrain.hpp.
    """
    N = y.shape[-1]
    n = jnp.arange(1, N + 1, dtype=y.dtype)
    w = y / jnp.sqrt(n * (n + 1))                              # (..., N)

    # tail_sum[..., k] = sum of w[..., k:N], for k = 0..N
    rev_cumsum = jnp.cumsum(w[..., ::-1], axis=-1)[..., ::-1]  # (..., N)
    pad_shape = y.shape[:-1] + (1,)
    tail_sum = jnp.concatenate(
        [rev_cumsum, jnp.zeros(pad_shape, dtype=y.dtype)],
        axis=-1,
    )                                                          # (..., N+1)

    # subtract: 0 at index 0; for k=1..N, subtract k * w[k-1]
    k_arr  = jnp.arange(N + 1, dtype=y.dtype)
    minus  = jnp.concatenate(
        [jnp.zeros(pad_shape, dtype=y.dtype), k_arr[1:] * w],
        axis=-1,
    )                                                          # (..., N+1)

    return tail_sum - minus

def simplex_constrain(y):
    """y: (..., N) -> simplex of shape (..., N+1)."""
    return jax.nn.softmax(sum_to_zero_constrain(y), axis=-1)

def simplex_log_jacobian(y):
    """
    Log absolute Jacobian determinant of `simplex_constrain` along axis=-1.
    log|J| = sum(log simplex) + 0.5 * log(K), with K = N+1.

    Computed without re-evaluating the softmax, using log_softmax for
    numerical stability.
    """
    z       = sum_to_zero_constrain(y)
    log_x   = jax.nn.log_softmax(z, axis=-1)
    K       = z.shape[-1]
    return jnp.sum(log_x, axis=-1) + 0.5 * jnp.log(K)


# --- Param packing / unpacking ---

def _split_params(params_unc):
    M = data['M']; V = data['V']; K = data['K']
    n_theta = M * (K - 1)
    theta_unc = params_unc[:n_theta].reshape(M, K - 1)
    phi_unc   = params_unc[n_theta:].reshape(K, V - 1)
    return theta_unc, phi_unc

def constrain_params(params_unc):
    theta_unc, phi_unc = _split_params(params_unc)
    return {'theta': simplex_constrain(theta_unc),
            'phi':   simplex_constrain(phi_unc)}

def unconstrain_params(params_con):
    """Inverse of constrain_params (returns a flat unconstrained vector)."""
    M = data['M']; V = data['V']; K = data['K']
    theta = jnp.asarray(params_con['theta'])
    phi   = jnp.asarray(params_con['phi'])
    # Drop the redundant K-th component, then invert softmax (z = log x), and
    # invert the sum-to-zero transform.
    theta_unc = _sum_to_zero_free(jnp.log(theta))
    phi_unc   = _sum_to_zero_free(jnp.log(phi))
    return jnp.concatenate([theta_unc.reshape(-1), phi_unc.reshape(-1)])

def _sum_to_zero_free(z):
    """
    Inverse of `sum_to_zero_constrain`. Maps a sum-to-zero z of shape
    (..., K) back to y of shape (..., K-1).

    Derivation: in the forward transform z[k] = tail_sum[k] - k*w[k-1] for
    k=1..N (and z[0] = tail_sum[0]). Walking backward from k = N down to 1,
    tracking the running "suffix sum" of w's already recovered, gives
        w_k = (suffix - z[k]) / k
    where suffix is sum_{j>k} w_j.  Then y_k = w_k * sqrt(k*(k+1)).
    """
    K = z.shape[-1]; N = K - 1
    suffix = jnp.zeros(z.shape[:-1], dtype=z.dtype)
    ws = []
    for k in range(N, 0, -1):
        wk = (suffix - z[..., k]) / k
        ws.append(wk)
        suffix = suffix + wk
    w = jnp.stack(ws[::-1], axis=-1)                # w_1..w_N
    n_arr = jnp.arange(1, N + 1, dtype=z.dtype)
    return w * jnp.sqrt(n_arr * (n_arr + 1))


# --- Negative log posterior ---

def nlp(params_unc):
    M = data['M']; V = data['V']; K = data['K']
    doc = data['doc']; w = data['w']

    theta_unc, phi_unc = _split_params(params_unc)

    theta = simplex_constrain(theta_unc)            # (M, K)
    phi   = simplex_constrain(phi_unc)              # (K, V)

    # Jacobian (one term per independent simplex)
    log_jac = jnp.sum(simplex_log_jacobian(theta_unc)) \
            + jnp.sum(simplex_log_jacobian(phi_unc))

    # Dirichlet(1) prior log-normalizers (Stan includes these for propto=False)
    lp_prior = M * gammaln(K) + K * gammaln(V)

    # Likelihood: sum over words of log_sum_exp_k log theta[doc, k] + log phi[k, word]
    log_theta = jnp.log(theta)                       # (M, K)
    log_phi   = jnp.log(phi)                         # (K, V)
    gamma     = log_theta[doc, :] + log_phi[:, w].T  # (N, K)
    lp_likelihood = jnp.sum(logsumexp(gamma, axis=1))

    total_lp = lp_prior + lp_likelihood + log_jac
    return -total_lp
