"""Inner Hamiltonian-core builder for OBABO-family kernels.

Provides:

* `INTEGRATORS` — lookup table from integrator name to (b_coeffs, a_coeffs,
  grads_per_step). All integrators are expressed as palindromic
  B-A-B-...-A-B splittings with `Σ b_i = Σ a_j = 1`.

* `make_bab_core(integrator)` — build the inner Hamiltonian core function
  with the integrator's stages baked in. The returned closure unrolls all
  B and A operations in pure Python at JAX *trace* time, so the resulting
  XLA graph contains NO per-step branching: a Verlet-core run and a
  BCSS-2-core run produce different (compiled) graphs of equal
  per-stage cost. This is what `init_*` calls must do at construction time
  to keep step-loop performance flat.

Currently registered integrators
--------------------------------

| name       | b coefficients                     | a coefficients   | grads/step |
|------------|------------------------------------|------------------|-----------:|
| `'verlet'` | (1/2, 1/2)                         | (1,)             | 1          |
| `'bcss2'`  | (b1, 1-2b1, b1)                    | (1/2, 1/2)       | 2          |
| `'bcss3'`  | (b1, 1/2-b1, 1/2-b1, b1)           | (a1, 1-2a1, a1)  | 3          |

with
    bcss2:  b1 = (3 - sqrt(3)) / 6      (~0.21132487, McLachlan/BCSS HMC ME)
    bcss3:  b1 ≈ 0.11888011, a1 ≈ 0.29619504  (BCSS HMC ME, 3-stage)

Reference: S. Blanes, F. Casas, J.M. Sanz-Serna, *Numerical integrators for
the Hybrid Monte Carlo method*, SIAM J. Sci. Comput. 36(4) A1556-A1580
(2014). arXiv:1405.3153.

Per-step grad cost is the steady-state cost in the OBABO outer wrapper
(across consecutive iterations the trailing kick of step n and leading kick
of step n+1 use gradients at the SAME position, so the leading kick's grad
is "cached" from the previous iter — making the s-stage scheme cost only
`s` model evaluations per iter rather than `s+1`).
"""

import jax.numpy as jnp


# --- Integrator coefficient table -----------------------------------------

_BCSS2_B1 = (3.0 - jnp.sqrt(3.0)) / 6.0     # ≈ 0.21132486540518713
_BCSS3_B1 = 0.11888010966548
_BCSS3_A1 = 0.29619504261126

INTEGRATORS = {
    'verlet': dict(
        b=(0.5, 0.5),
        a=(1.0,),
        grads_per_step=1,
    ),
    'bcss2':  dict(
        b=(_BCSS2_B1, 1.0 - 2.0 * _BCSS2_B1, _BCSS2_B1),
        a=(0.5, 0.5),
        grads_per_step=2,
    ),
    'bcss3':  dict(
        b=(_BCSS3_B1, 0.5 - _BCSS3_B1, 0.5 - _BCSS3_B1, _BCSS3_B1),
        a=(_BCSS3_A1, 1.0 - 2.0 * _BCSS3_A1, _BCSS3_A1),
        grads_per_step=3,
    ),
}

DEFAULT_INTEGRATOR = 'bcss2'


def get_coefs(integrator):
    """Return `(b_coeffs, a_coeffs, grads_per_step)` for the named integrator."""
    if integrator not in INTEGRATORS:
        raise ValueError(
            f"Unknown integrator {integrator!r}. Choices: {list(INTEGRATORS)}")
    spec = INTEGRATORS[integrator]
    return spec['b'], spec['a'], spec['grads_per_step']


def make_bab_core(integrator, grad_only_fn, val_and_grad_fn,
                   precondition='C'):
    """Build the inner Hamiltonian core (B-A-B-...-A-B) as a closure.

    The returned function has signature

        bab_core(x, m, h, C, cached_kick) -> (x_out, m_out, final_vals, new_kick)

    where `cached_kick` is the C-preconditioned kick at the input position
    (= grad(lpost)(x) @ C, with `grad(lpost) = -grad_logp`), and `new_kick`
    is the same quantity at the proposed (output) position.

    `grad_only_fn(x) -> grad`               must accept the SAME x shape as
                                            `val_and_grad_fn` (per-chain or vmapped).
    `val_and_grad_fn(x) -> (lpost, grad)`   used at the FINAL stage so the
                                            value+grad evaluation fuses.

    `precondition` selects how `C` is interpreted:
      * `'C'`   — `C` is the chol-factor preconditioner. Drift uses `m @ C.T`,
                 kicks scale gradients by `@ C`. (Used by `_makla_step` style.)
      * `'none'` — `C` ignored entirely (single-chain identity). Faster on
                  models where `C is None` is expected.

    The integrator coefficient list `b_coeffs`, `a_coeffs` is unrolled at
    Python trace-time, so the JIT graph has the loop fully expanded with no
    runtime conditionals.
    """
    b_coeffs, a_coeffs, _ = get_coefs(integrator)
    n_internal_grads = len(a_coeffs) - 1     # internal grads via grad_only_fn
                                             # (final grad uses val_and_grad)

    if precondition not in ('C', 'none'):
        raise ValueError("precondition must be 'C' or 'none'")
    use_C = precondition == 'C'

    def bab_core(x, m, h, C, cached_kick):
        # First B (uses cached kick at the chain's CURRENT position).
        m = m - b_coeffs[0] * h * cached_kick

        # Internal A-grad-B triples: stages 1..s-1.
        for i in range(n_internal_grads):
            drift = m @ C.T if use_C else m
            x = x + a_coeffs[i] * h * drift
            grad_i = grad_only_fn(x)
            kick_i = grad_i @ C if use_C else grad_i
            m = m - b_coeffs[i + 1] * h * kick_i

        # Final A and final B (with val_and_grad to fuse value+grad eval).
        drift = m @ C.T if use_C else m
        x = x + a_coeffs[-1] * h * drift
        final_vals, grad_new = val_and_grad_fn(x)
        new_kick = grad_new @ C if use_C else grad_new
        m = m - b_coeffs[-1] * h * new_kick

        return x, m, final_vals, new_kick

    return bab_core


# --- Convenience: kick-form factories shared with the *_makla_jax kernels --

def make_bab_core_kick_add(integrator, grad_only_fn, val_and_grad_fn,
                            precondition='C'):
    """Variant of `make_bab_core` that uses the OPPOSITE sign convention used
    inside `adaptive_makla_jax` and `coupled_makla_jax`: there the kick is
    ADDED to momentum (i.e. `cached_kick = +grad_logp @ C`, NOT
    `-grad_lpost @ C`). The math is identical — just the sign of the
    cached gradient.

    For a logp-based caller:
        m_new = m + step_size * cached_kick     (kick is +grad_logp @ C)

    For an lpost-based caller (i.e. makla_jax.py):
        m_new = m - step_size * cached_kick     (kick is +grad_lpost @ C)

    Both end up with `m += -step_size * grad_lpost(x) @ C` after the sign
    flip — i.e. they integrate the same dynamics. We expose two variants so
    each kernel keeps its existing convention without needing flips.
    """
    b_coeffs, a_coeffs, _ = get_coefs(integrator)
    n_internal_grads = len(a_coeffs) - 1
    if precondition not in ('C', 'none'):
        raise ValueError("precondition must be 'C' or 'none'")
    use_C = precondition == 'C'

    def bab_core_add(x, m, h, C, cached_kick):
        # First B.
        m = m + b_coeffs[0] * h * cached_kick
        for i in range(n_internal_grads):
            drift = m @ C.T if use_C else m
            x = x + a_coeffs[i] * h * drift
            grad_i = grad_only_fn(x)
            kick_i = grad_i @ C if use_C else grad_i
            m = m + b_coeffs[i + 1] * h * kick_i
        drift = m @ C.T if use_C else m
        x = x + a_coeffs[-1] * h * drift
        final_vals, grad_new = val_and_grad_fn(x)
        new_kick = grad_new @ C if use_C else grad_new
        m = m + b_coeffs[-1] * h * new_kick
        return x, m, final_vals, new_kick

    return bab_core_add
