# Re-export Synthetic/banana_gc_d2.py through the bench's `jax_models.<name>`
# import path. The canonical source lives in `Synthetic/banana_gc_d2.py`.
from Synthetic.banana_gc_d2 import (
    unconstrained_dim, constrained_dim,
    constrain_params, unconstrain_params, nlp,
)
__all__ = ['unconstrained_dim', 'constrained_dim',
           'constrain_params', 'unconstrain_params', 'nlp']
