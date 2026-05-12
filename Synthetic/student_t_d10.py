"""Multivariate Student-t in 10 dimensions, nu = 4. Anisotropic scale
matrix A is deterministic (seed=0, eigenvalues linearly spaced in
[1e-2, 1e2]).

Density (Section 7.1 of the paper):
    rho(x) ∝ ( 1 + (1/nu) * x^T A x )^{-(d + nu) / 2}

so
    nlp(x) = ((d + nu) / 2) * log( 1 + (1/nu) * x^T A x ).

This target is heavy-tailed (Student-t with nu = 4 degrees of freedom has
no finite fourth moment) and shares the Gaussian's anisotropic scale
geometry, so it stresses both the metric-learning and tail-exploration
behaviour of a sampler.

Total dimension: 10. No constraints.
"""
import jax.numpy as jnp
import numpy as np

D  = 10
NU = 4.0


def _make_A(d, seed=0):
    """Anisotropic SPD scale matrix with eigenvalues linearly spaced in
    [1e-2, 1e2]; rotation comes from QR of a fixed-seed Gaussian."""
    rng = np.random.RandomState(seed)
    M = rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(M)
    eigs = np.linspace(1e-2, 1e2, d)
    A = Q @ np.diag(eigs) @ Q.T
    A = 0.5 * (A + A.T)
    return jnp.asarray(A, dtype=jnp.float64)


_A = _make_A(D, seed=0)


def unconstrained_dim():
    return D


def constrained_dim():
    return D


def constrain_params(params_unc):
    return {"x": params_unc}


def unconstrain_params(params_con):
    return params_con["x"]


def nlp(params_unc):
    """nlp(x) = ((d + nu)/2) * log(1 + (1/nu) * x^T A x).

    Constants from the multivariate-t normalising constant are dropped."""
    quad = params_unc @ _A @ params_unc
    return 0.5 * (D + NU) * jnp.log1p(quad / NU)
