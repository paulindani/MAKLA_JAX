"""Banana distribution as in Girolami & Calderhead (2011), Section 7 / appendix.

This is the canonical 2D Haario-style banana used by G&C as a stress-test for
RMHMC's position-dependent metric. Only the second coordinate is bent based
on the first; the dimension is d = 2 (no nuisance dimensions).

Construction:  Z = (Z_1, Z_2) ~ N(0, diag(sigma1^2, 1)), then
    Y_1 = Z_1,
    Y_2 = Z_2 + b * (Z_1^2 - sigma1^2).
The transformation is volume-preserving, so

    log rho(y) = -1/2 * y_1^2 / sigma1^2
                 - 1/2 * (y_2 - b * (y_1^2 - sigma1^2))^2
                 + const.

Parameters (matching G&C 2011 and Haario, Saksman & Tamminen 2001):
    d = 2,  sigma1^2 = 100  (so sigma1 = 10),  b = 0.1.

Closed-form moments:
    E[y_1] = 0,   Var[y_1] = sigma1^2 = 100,
    E[y_2] = 0,   Var[y_2] = 1 + 2 * b^2 * sigma1^4
                            = 1 + 2 * 0.01 * 10000 = 201.

No constraints, so unconstrained == constrained.
"""
import jax.numpy as jnp

D       = 2
SIGMA1  = 10.0      # std of y_1 (so sigma1^2 = 100)
B       = 0.1       # banana-bending strength


def unconstrained_dim():
    return D


def constrained_dim():
    return D


def constrain_params(params_unc):
    """Identity map (no constraints on the banana parameters)."""
    return {"y1": params_unc[0], "y2": params_unc[1]}


def unconstrain_params(params_con):
    return jnp.array([params_con["y1"], params_con["y2"]])


def nlp(params_unc):
    """Negative log posterior, ignoring constants.

    log p(y) = -1/2 * y_1^2 / sigma1^2
              -1/2 * (y_2 - b*(y_1^2 - sigma1^2))^2
    so
    nlp(y) =  1/2 * y_1^2 / sigma1^2
              + 1/2 * (y_2 - b*(y_1^2 - sigma1^2))^2.
    """
    y1   = params_unc[0]
    y2   = params_unc[1]
    bend = B * (y1 ** 2 - SIGMA1 ** 2)
    quad_y1 = 0.5 * (y1 ** 2) / (SIGMA1 ** 2)
    quad_y2 = 0.5 * (y2 - bend) ** 2
    return quad_y1 + quad_y2
