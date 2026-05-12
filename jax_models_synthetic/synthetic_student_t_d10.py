# Re-export Synthetic/student_t_d10.py through the bench's `jax_models.<name>`
# import path. The canonical source lives in `Synthetic/student_t_d10.py`.
from Synthetic.student_t_d10 import (
    unconstrained_dim, constrained_dim,
    constrain_params, unconstrain_params, nlp,
)
__all__ = ['unconstrained_dim', 'constrained_dim',
           'constrain_params', 'unconstrain_params', 'nlp']
