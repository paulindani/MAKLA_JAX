# Synthetic targets used in Section 7.1 (Synthetic Experiments).
# Each module exports the standard JAX-model interface used by
# `bench_common.load_model`:
#     unconstrained_dim() -> int
#     constrained_dim()   -> int
#     constrain_params(x) -> dict[str, jnp.ndarray]
#     unconstrain_params(d) -> jnp.ndarray
#     nlp(x)              -> scalar (negative log posterior)
#
# Thin shim files in jax_models/synthetic_*.py re-export these so the
# benches can pick them up through their standard `jax_models.<name>`
# import path.
