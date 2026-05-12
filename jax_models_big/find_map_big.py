"""
Find MAP for the high-dimensional models in `jax_models_big/` using the same
PSO + trust-ncg recipe as the standard PosteriorDB benchmarks
(`bench_common.pso_trust_ncg_map`).

For each model we save, in `results_big/<name>_map.npz`:
    x_map     : MAP point in the unconstrained parameter space
    map_fun   : value of nlp at MAP
    hess      : Hessian of nlp at MAP                      (d, d)
    chol      : Cholesky factor L of the Hessian (H = L L^T)
                (with a small jitter applied if needed)    (d, d)
    eigvals   : Hessian eigenvalues (sorted ascending)     (d,)
    eigvecs   : matching eigenvectors as columns           (d, d)

Run from the repo root:
    ~/venv314/bin/python -u jax_models_big/find_map_big.py
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

from bench_common import pso_trust_ncg_map


MODELS = [
    'three_men3_ldaK2',
    'radon_all_radon_variable_intercept_slope_noncentered',
]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results_big')
os.makedirs(OUT_DIR, exist_ok=True)


def load_big_model(name):
    """Like `bench_common.load_model` but importing from `jax_models_big`."""
    module = importlib.import_module('jax_models_big.' + name)
    d = module.unconstrained_dim()
    jit_nlp  = jax.jit(module.nlp)
    grad_nlp = jax.jit(jax.grad(jit_nlp))
    hess_nlp = getattr(module, 'hess_nlp', None) or jax.jit(jax.hessian(jit_nlp))
    return module, d, jit_nlp, grad_nlp, hess_nlp


def cholesky_with_jitter(H, max_tries=8, jitter0=1e-10):
    """Cholesky with diagonal jitter escalation if H is not strictly PD."""
    d = H.shape[0]
    H_sym = 0.5 * (H + H.T)
    jitter = jitter0
    for _ in range(max_tries):
        try:
            L = np.linalg.cholesky(H_sym + jitter * np.eye(d))
            return L, jitter
        except np.linalg.LinAlgError:
            jitter = max(jitter * 10.0, jitter0)
    raise RuntimeError(f'Cholesky failed up to jitter={jitter:.2e}')


def main():
    for name in MODELS:
        print(f'\n========== {name} ==========')
        t0 = time.time()
        module, d, jit_nlp, grad_nlp, hess_nlp = load_big_model(name)
        print(f'dim = {d}')

        # warm up the jit
        y0 = jnp.zeros(d, dtype=jnp.float64)
        f0 = float(jit_nlp(y0))
        print(f'nlp(0) = {f0:.6f}    [warmup {time.time()-t0:.1f}s]')

        # PSO + trust-ncg
        t1 = time.time()
        x_map, map_fun = pso_trust_ncg_map(
            d, jit_nlp, grad_nlp, hess_nlp,
            n_particles=100, pso_iters=200, seed=0,
        )
        x_map = np.asarray(x_map)
        print(f'MAP found in {time.time()-t1:.1f}s; nlp(MAP) = {map_fun:.6f}')
        print(f'||x_map|| = {np.linalg.norm(x_map):.4f}')

        # Hessian + eigendecomposition + Cholesky
        t2 = time.time()
        H = np.asarray(hess_nlp(jnp.array(x_map)))
        H = 0.5 * (H + H.T)                                    # enforce sym
        eigvals, eigvecs = np.linalg.eigh(H)
        print(f'Hessian computed in {time.time()-t2:.1f}s')
        print(f'eig range: [{eigvals.min():.4e}, {eigvals.max():.4e}]; '
              f'cond = {eigvals.max()/max(eigvals.min(),1e-30):.2e}; '
              f'#neg = {(eigvals<0).sum()}')

        L, jitter = cholesky_with_jitter(H)
        print(f'Cholesky OK (jitter={jitter:.1e})')

        out_path = os.path.join(OUT_DIR, f'{name}_map.npz')
        np.savez(
            out_path,
            x_map=x_map, map_fun=map_fun,
            hess=H, chol=L, chol_jitter=jitter,
            eigvals=eigvals, eigvecs=eigvecs,
        )
        print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
