# Public sampler API. Each sampler module exposes a state-builder
# (`init_*`) and a JIT batch runner (`*_jaxrun`). Legacy Python-loop
# wrappers (`*_step`, `run_*`) and the `BaseSampler` module they relied
# on were removed in the 2026-04-29 cleanup -- the bench code path
# never used them. The originals are at
# ____old/cleanup_2026_04_29/source__Samplers__BaseSampler.py and
# ____old/cleanup_2026_04_29/source__History.

from .MAKLA import (
    init_makla, makla_jaxrun, makla_jaxrun_with_samples, sample_cov_from_state,
)
from .CoupledMAKLA import (
    init_coupled_makla, coupled_makla_jaxrun, coupled_makla_jaxrun_with_samples,
)
from .AdaptiveMAKLA import (
    init_adaptive_makla, adaptive_makla_jaxrun, adaptive_makla_jaxrun_with_samples,
    # Adaptive-then-fixed: split API (JIT compiles once, reuse across calls)
    init_adaptive_then_fixed_makla,
    adaptive_then_fixed_run_adapt,
    adaptive_then_fixed_finalize,
    adaptive_then_fixed_run_sample,
    # One-shot convenience (rebuilds JIT each call -- use split API in loops)
    adaptive_then_fixed_makla_run,
    finalize_preconditioner,
)

from .MALA import init_mala, mala_jaxrun
from .CoupledMALA import init_coupled_mala, coupled_mala_jaxrun
from .AdaptiveMALA import init_adaptive_mala, adaptive_mala_jaxrun
