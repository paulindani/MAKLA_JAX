"""Minimal pure-NumPy NUTS sampler with BlackJAX-style dual averaging,
backed by bridgestan's C++ Stan model evaluation.

Tests the hypothesis: if BlackJAX's dual averaging algorithm is applied
to the EXACT SAME model (Stan, evaluated via bridgestan C++), does it
converge to the same step size BlackJAX gets via JAX? Or does it match
CmdStan's behavior?

If the converged step matches BlackJAX (~0.94): the discrepancy is in
Stan's dual_averaging implementation (not in the model evaluation).
If it matches Stan (~1.0 with poor post-warmup behavior): the issue is
something about NUTS dynamics on Stan's particular log_density that
differs from the JAX nlp.
"""
import os
from pathlib import Path
import numpy as np
import bridgestan

# Stan files live next to this script in `stan_models/`.
STAN_MODELS_DIR = Path(__file__).parent / 'stan_models'

# Locate a usable bridgestan installation. Prefer $BRIDGESTAN env var, else
# pick the latest version under ~/.bridgestan.
def _find_bridgestan():
    env = os.environ.get('BRIDGESTAN')
    if env and Path(env).is_dir():
        return env
    # Glob can pick up tarballs / partial downloads — restrict to actual
    # directories that contain the Makefile bridgestan needs.
    candidates = sorted(
        (p for p in Path('~/.bridgestan').expanduser().glob('bridgestan-*')
         if p.is_dir() and (p / 'Makefile').exists()),
        reverse=True,
    )
    if not candidates:
        raise RuntimeError(
            "No bridgestan installation found. Install via "
            "`python -m bridgestan.download` or set $BRIDGESTAN.")
    return str(candidates[0])

bridgestan.set_bridgestan_path(_find_bridgestan())


def load_stan_model(model_name):
    """Compile + load a bridgestan model from `stan_models/<model_name>.{stan,json}`.

    Files in `stan_models/` follow the convention `<name>.stan` + `<name>.json`,
    matching the local model names from `bench_common.get_model_names()`.

    bridgestan invokes `make` on the .stan file's directory, which fails on
    paths containing spaces (e.g. macOS Google Drive paths). To work around
    this, the .stan + .json files are copied to a no-spaces cache directory
    before compilation.
    """
    import shutil
    cache_dir = Path('/tmp/bs_nuts_build')
    cache_dir.mkdir(exist_ok=True)
    src_stan = STAN_MODELS_DIR / f'{model_name}.stan'
    src_data = STAN_MODELS_DIR / f'{model_name}.json'
    if not src_stan.exists() or not src_data.exists():
        raise FileNotFoundError(
            f"Missing {model_name}.stan or {model_name}.json under {STAN_MODELS_DIR}")
    dst_stan = cache_dir / f'{model_name}.stan'
    dst_data = cache_dir / f'{model_name}.json'
    for src, dst in [(src_stan, dst_stan), (src_data, dst_data)]:
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
            shutil.copy(src, dst)
    return bridgestan.StanModel.from_stan_file(str(dst_stan), model_data=str(dst_data))


def _build_cmdstan_executable(model_name):
    """Compile the Stan model into a standalone cmdstan executable using the
    cmdstan binary that ships with cmdstanpy.

    Returns the path to the compiled executable. Caches in /tmp/bs_nuts_build/.
    """
    import shutil, subprocess
    cache_dir = Path('/tmp/bs_nuts_build')
    cache_dir.mkdir(exist_ok=True)
    src_stan = STAN_MODELS_DIR / f'{model_name}.stan'
    src_data = STAN_MODELS_DIR / f'{model_name}.json'
    dst_stan = cache_dir / f'{model_name}.stan'
    dst_data = cache_dir / f'{model_name}.json'
    for src, dst in [(src_stan, dst_stan), (src_data, dst_data)]:
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
            shutil.copy(src, dst)
    exe = cache_dir / model_name
    if not exe.exists() or src_stan.stat().st_mtime > exe.stat().st_mtime:
        # Build via cmdstanpy's CmdStanModel (uses cmdstan's makefile)
        import cmdstanpy, logging
        logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
        cmdstanpy.CmdStanModel(stan_file=str(dst_stan))
    return exe, dst_data


def cmdstan_sample_parallel(model_name, *, num_chains, parallel_chains,
                             num_warmup, num_samples, step_size, inv_metric,
                             init_constrained, seed=42,
                             adapt_engaged=False, adapt_delta=0.8,
                             adapt_init_buffer=None, adapt_term_buffer=None,
                             adapt_window=None, max_depth=10):
    """Launch `num_chains` cmdstan subprocess in parallel (`parallel_chains`
    at a time), each running NUTS with a frozen dense_e metric (= inv_metric).

    Each chain is one cmdstan process — Stan does NOT support multithreading
    across chains in a single process. So `parallel_chains=14` means 14
    independent OS processes pinned by the kernel scheduler.

    Args:
      model_name: name under stan_models/ (used to locate the compiled exe).
      num_chains, parallel_chains, num_warmup, num_samples, seed: standard.
      step_size: HMC leapfrog step (frozen if adapt_engaged=False).
      inv_metric: (d, d) numpy array — the inverse mass matrix.
      init_constrained: dict of CONSTRAINED MAP values (e.g.
                        {'alpha': 0.0, 'beta': [...], 'sigma': 0.1}).

    Returns dict with timings and per-chain CSV paths.
    """
    import json, subprocess, shutil, time, concurrent.futures

    exe, data_path = _build_cmdstan_executable(model_name)
    out_dir = Path(f'/tmp/bs_nuts_run_{model_name}')
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir()

    # Write inv_metric file (one is enough; all chains use the same)
    metric_path = out_dir / 'metric.json'
    metric_path.write_text(json.dumps(
        {'inv_metric': np.asarray(inv_metric).tolist()}))

    # Write init file (constrained MAP). cmdstan requires CONSTRAINED params
    # in JSON, so we pass `init_constrained` directly.
    init_path = out_dir / 'init.json'
    init_path.write_text(json.dumps(init_constrained))

    def build_cmd(chain_id):
        csv = out_dir / f'chain_{chain_id}.csv'
        args = [str(exe), 'id=' + str(chain_id),
                'sample', f'num_samples={num_samples}', f'num_warmup={num_warmup}',
                'save_warmup=0',
                'adapt', 'engaged=' + ('1' if adapt_engaged else '0'),
                f'delta={adapt_delta}']
        if adapt_init_buffer is not None: args += [f'init_buffer={adapt_init_buffer}']
        if adapt_term_buffer is not None: args += [f'term_buffer={adapt_term_buffer}']
        if adapt_window is not None:      args += [f'window={adapt_window}']
        args += ['algorithm=hmc', 'engine=nuts', f'max_depth={max_depth}',
                 'metric=dense_e', f'metric_file={metric_path}',
                 f'stepsize={step_size}',
                 'data', f'file={data_path}',
                 f'init={init_path}',
                 'random', f'seed={seed + chain_id}',
                 'output', f'file={csv}', 'refresh=0']
        return args, csv

    # Launch with a process pool capped at parallel_chains
    print(f"  [cmdstan] launching {num_chains} chains, {parallel_chains} parallel "
          f"(separate OS processes, one per chain)...", flush=True)
    t_start = time.perf_counter()
    csv_paths = [None] * num_chains
    def run_one(i):
        args, csv = build_cmd(i)
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return i, csv
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_chains) as ex:
        for i, csv in ex.map(run_one, range(1, num_chains + 1)):
            csv_paths[i - 1] = csv
    t_wall = time.perf_counter() - t_start

    # Parse per-chain Elapsed Time from csv headers
    warm_times, samp_times = [], []
    for csv in csv_paths:
        with open(csv) as f:
            for line in f:
                if 'Elapsed Time' in line:
                    warm_times.append(float(line.split()[-3]))
                    samp_times.append(float(next(f).split()[1]))
                    break
    return dict(
        csv_paths=csv_paths,
        wall_total=t_wall,
        per_chain_warm_max=max(warm_times) if warm_times else None,
        per_chain_samp_max=max(samp_times) if samp_times else None,
        per_chain_warm_mean=np.mean(warm_times) if warm_times else None,
        per_chain_samp_mean=np.mean(samp_times) if samp_times else None,
        per_chain_warm_total_cpu=sum(warm_times) if warm_times else None,
        per_chain_samp_total_cpu=sum(samp_times) if samp_times else None,
    )


def find_map_and_metric(bs_model, x_init=None, *,
                         method='pso+trust-ncg',
                         pso_n_particles=100, pso_iters=200, pso_seed=0,
                         pso_init_std=2.0,
                         gtol=1e-10, maxiter=5000):
    """Find the MAP, then compute the Hessian via bridgestan's autodiff
    `log_density_hessian` and return Σ̂ = -H⁻¹ as the inverse-mass-matrix
    estimate for HMC.

    The MAP, gradient, and Hessian are ALL evaluated by Stan's C++ code via
    bridgestan.

    `method`:
      * 'pso+trust-ncg' (default) — global PSO seed + scipy trust-NCG
        refinement using bridgestan's autodiff Hessian. Robust on multimodal
        posteriors. Mirrors `bench_common.pso_trust_ncg_map`.
      * 'lbfgs'                  — scipy L-BFGS-B from x_init (default zero).
        Fast but can get stuck in local maxima (e.g. bball_drive_event_0
        where L-BFGS-from-zero misses the global mode by 63 log-units).
      * 'lbfgs+trust-ncg'        — L-BFGS warm-start then trust-NCG.

    Args:
      bs_model: a `bridgestan.StanModel` instance.
      x_init: starting point for L-BFGS-only methods (ignored for PSO).
      pso_n_particles, pso_iters, pso_seed, pso_init_std: PSO settings.
        Defaults match `bench_common.pso_trust_ncg_map`.
      gtol, maxiter: scipy options for the local refinement step.

    Returns: dict with keys
        x_map           — unconstrained MAP (shape (d,))
        log_p_at_map    — log posterior at MAP (with Jacobian)
        grad_at_map     — gradient at MAP (should be ≈ 0)
        H_at_map        — Hessian of log p at MAP (negative definite)
        Sigma           — -inv(H_at_map): posterior covariance estimate
        chol_M          — Cholesky factor of inv(Sigma) (for momentum sampling)
    """
    from scipy.optimize import minimize as scipy_minimize
    d = bs_model.param_unc_num()

    # Penalty for parameter regions where Stan throws (e.g. ODE blows up
    # → log(NaN) → "Location parameter is nan" exception). PSO probes wide,
    # so we MUST handle these gracefully — return a large finite penalty
    # so PSO walks away from the region instead of crashing the whole run.
    _FAIL_PENALTY = 1e10

    def neg_lp(x):
        try:
            v = bs_model.log_density(x, propto=False, jacobian=True)
            v = float(v)
            if not np.isfinite(v):
                return _FAIL_PENALTY
            return -v
        except RuntimeError:
            return _FAIL_PENALTY
    def neg_lp_and_grad(x):
        try:
            lp, g = bs_model.log_density_gradient(x, propto=False, jacobian=True)
            lp = float(lp); g = np.asarray(g, dtype=np.float64)
            if not (np.isfinite(lp) and np.all(np.isfinite(g))):
                return _FAIL_PENALTY, np.zeros_like(g)
            return -lp, -g
        except RuntimeError:
            return _FAIL_PENALTY, np.zeros(d)
    def neg_grad(x):
        try:
            _, g = bs_model.log_density_gradient(x, propto=False, jacobian=True)
            g = np.asarray(g, dtype=np.float64)
            return -g if np.all(np.isfinite(g)) else np.zeros(d)
        except RuntimeError:
            return np.zeros(d)
    def neg_hess(x):
        try:
            _, _, H = bs_model.log_density_hessian(x, propto=False, jacobian=True)
            H = np.asarray(H, dtype=np.float64)
            return -H if np.all(np.isfinite(H)) else np.eye(d)
        except RuntimeError:
            return np.eye(d)

    if method == 'lbfgs':
        if x_init is None:
            x_init = np.zeros(d)
        res = scipy_minimize(neg_lp_and_grad, x_init, jac=True, method='L-BFGS-B',
                             options={'gtol': gtol, 'ftol': 1e-12, 'maxiter': maxiter})
        x_map = res.x
    elif method in ('pso+trust-ncg', 'lbfgs+trust-ncg'):
        if method == 'pso+trust-ncg':
            import pyswarms as ps
            np.random.seed(pso_seed)
            init_pos = np.random.normal(0.0, pso_init_std, size=(pso_n_particles, d))
            opt = ps.single.GlobalBestPSO(
                n_particles=pso_n_particles, dimensions=d,
                options={'c1': 0.5, 'c2': 0.3, 'w': 0.9, 'k': 3, 'p': 2},
                init_pos=init_pos)
            def vj(X):  return np.array([neg_lp(x) for x in X])
            _, x_seed = opt.optimize(vj, iters=pso_iters, verbose=False)
        else:
            if x_init is None:
                x_init = np.zeros(d)
            res0 = scipy_minimize(neg_lp_and_grad, x_init, jac=True, method='L-BFGS-B',
                                   options={'gtol': 1e-6, 'maxiter': 1000})
            x_seed = res0.x
        res = scipy_minimize(neg_lp, x_seed, method='trust-ncg',
                             jac=neg_grad, hess=neg_hess,
                             options={'gtol': gtol, 'maxiter': maxiter, 'disp': False})
        x_map = res.x
    else:
        raise ValueError(f"unknown method {method!r}; "
                         "choose 'pso+trust-ncg', 'lbfgs', 'lbfgs+trust-ncg'")

    log_p, grad, H = bs_model.log_density_hessian(x_map, propto=False, jacobian=True)
    Sigma = -np.linalg.inv(H)
    Sigma = (Sigma + Sigma.T) / 2.0   # symmetrize for numerical stability
    eigs = np.linalg.eigvalsh(Sigma)
    if eigs.min() <= 0:
        Sigma += (-eigs.min() + 1e-10) * np.eye(d)
    M = np.linalg.inv(Sigma)
    chol_M = np.linalg.cholesky(M)
    return dict(
        x_map=x_map, log_p_at_map=float(log_p),
        grad_at_map=np.asarray(grad, dtype=np.float64),
        H_at_map=np.asarray(H, dtype=np.float64),
        Sigma=Sigma, chol_M=chol_M,
    )


# ---------------------------------------------------------------------------
# NUTS (multinomial NUTS, à la BlackJAX/Stan, recursive Algorithm 3)
# ---------------------------------------------------------------------------

def leapfrog(theta, r, eps, grad_fn, M_inv):
    """One leapfrog step. Returns (theta_new, r_new, grad_new, log_p_new)."""
    grad = grad_fn(theta)                       # ∇ log p
    r = r + 0.5 * eps * grad
    theta = theta + eps * (M_inv @ r)
    log_p_new, grad_new = grad_fn._with_value(theta)
    r = r + 0.5 * eps * grad_new
    return theta, r, grad_new, log_p_new


def check_uturn(theta_l, theta_r, r_l, r_r, M_inv):
    """U-turn criterion (Hoffman-Gelman / Stan / BlackJAX)."""
    delta = theta_r - theta_l
    return (delta @ (M_inv @ r_l) < 0) or (delta @ (M_inv @ r_r) < 0)


_DIVERGENCE_THRESHOLD = 1000.0


def build_tree(theta, r, log_p, grad, v, j, eps, grad_fn, M_inv, H0, rng):
    """Recursive tree-building. Returns:
      (theta_l, r_l, log_p_l, grad_l,
       theta_r, r_r, log_p_r, grad_r,
       theta_proposed, log_w_subtree,
       n_leapfrogs, divergent, sum_alpha, n_alpha, turning)
    """
    if j == 0:
        theta_new, r_new, grad_new, log_p_new = leapfrog(theta, r, v * eps, grad_fn, M_inv)
        K_new = 0.5 * r_new @ (M_inv @ r_new)
        H_new = -log_p_new + K_new
        dH = H_new - H0
        log_w = -dH                              # log Boltzmann weight
        divergent = abs(dH) > _DIVERGENCE_THRESHOLD or not np.isfinite(dH)
        alpha = min(1.0, np.exp(-dH)) if np.isfinite(dH) else 0.0
        return (theta_new, r_new, log_p_new, grad_new,
                theta_new, r_new, log_p_new, grad_new,
                theta_new, log_w, 1, divergent, alpha, 1, False)
    # j > 0: recursive
    res1 = build_tree(theta, r, log_p, grad, v, j - 1, eps, grad_fn, M_inv, H0, rng)
    (tl1, rl1, lpl1, gl1, tr1, rr1, lpr1, gr1,
     theta_new1, lw1, nlf1, div1, sa1, na1, turn1) = res1
    if div1:
        return (tl1, rl1, lpl1, gl1, tr1, rr1, lpr1, gr1,
                theta_new1, lw1, nlf1, True, sa1, na1, True)
    if v < 0:
        res2 = build_tree(tl1, rl1, lpl1, gl1, v, j - 1, eps, grad_fn, M_inv, H0, rng)
        (tl, rl, lpl, gl, _, _, _, _,
         theta_new2, lw2, nlf2, div2, sa2, na2, turn2) = res2
        tr, rr, lpr, gr = tr1, rr1, lpr1, gr1
    else:
        res2 = build_tree(tr1, rr1, lpr1, gr1, v, j - 1, eps, grad_fn, M_inv, H0, rng)
        (_, _, _, _, tr, rr, lpr, gr,
         theta_new2, lw2, nlf2, div2, sa2, na2, turn2) = res2
        tl, rl, lpl, gl = tl1, rl1, lpl1, gl1
    nlf = nlf1 + nlf2
    sa = sa1 + sa2
    na = na1 + na2
    if div2:
        return (tl, rl, lpl, gl, tr, rr, lpr, gr,
                theta_new1, lw1, nlf, True, sa, na, True)
    # multinomial selection between subtree 1 and subtree 2
    log_w = np.logaddexp(lw1, lw2)
    if np.log(rng.random()) < (lw2 - log_w):
        theta_new = theta_new2
    else:
        theta_new = theta_new1
    turning = turn1 or turn2 or check_uturn(tl, tr, rl, rr, M_inv)
    return (tl, rl, lpl, gl, tr, rr, lpr, gr, theta_new, log_w, nlf, False, sa, na, turning)


def nuts_step(theta, log_p, grad, M_inv, chol_M, eps, grad_fn, rng, max_treedepth=10):
    """One NUTS transition starting at (theta, log_p, grad). Returns:
       (theta_new, log_p_new, grad_new, accept_stat, n_leapfrogs, divergent)
    """
    d = len(theta)
    z = rng.standard_normal(d)
    r0 = chol_M @ z
    K0 = 0.5 * r0 @ (M_inv @ r0)
    H0 = -log_p + K0

    theta_l, r_l, lp_l, g_l = theta.copy(), r0.copy(), log_p, grad
    theta_r, r_r, lp_r, g_r = theta.copy(), r0.copy(), log_p, grad
    theta_new = theta.copy()
    lp_new = log_p
    g_new = grad
    log_w = 0.0
    n_leapfrogs = 0
    sum_alpha, n_alpha = 0.0, 0
    divergent = False

    for j in range(max_treedepth):
        v = -1 if rng.random() < 0.5 else 1
        if v < 0:
            res = build_tree(theta_l, r_l, lp_l, g_l, v, j, eps, grad_fn, M_inv, H0, rng)
            (theta_l, r_l, lp_l, g_l, _, _, _, _,
             tn, lw, nlf, div, sa, na, turn) = res
        else:
            res = build_tree(theta_r, r_r, lp_r, g_r, v, j, eps, grad_fn, M_inv, H0, rng)
            (_, _, _, _, theta_r, r_r, lp_r, g_r,
             tn, lw, nlf, div, sa, na, turn) = res
        n_leapfrogs += nlf
        sum_alpha += sa
        n_alpha += na
        if div:
            divergent = True
            break
        # multinomial selection between current proposal and new subtree
        log_w_total = np.logaddexp(log_w, lw)
        if np.log(rng.random()) < (lw - log_w_total):
            theta_new = tn
            # Re-evaluate log_p, grad at theta_new for caching (small overhead)
            lp_new, g_new = grad_fn._with_value(theta_new)
        log_w = log_w_total
        # global U-turn
        if turn or check_uturn(theta_l, theta_r, r_l, r_r, M_inv):
            break

    accept_stat = sum_alpha / max(1, n_alpha)
    return theta_new, lp_new, g_new, accept_stat, n_leapfrogs, divergent


# ---------------------------------------------------------------------------
# BlackJAX-style dual averaging (Hoffman-Gelman 2014 §3.2)
# ---------------------------------------------------------------------------

def dual_averaging_run(eps_0, target, gamma, kappa, t0, n_iter,
                       theta0, log_p0, grad0, M_inv, chol_M, grad_fn, rng,
                       max_treedepth=10, verbose=False):
    """Run NUTS + dual averaging for n_iter iterations.

    Returns: (final_step, theta_end, log_p_end, grad_end,
              eps_history, accept_history, n_leapfrog_history, div_count)
    """
    log_step = np.log(eps_0)
    mu = np.log(10.0 * eps_0)
    log_step_avg = 0.0
    H_bar = 0.0      # running average of (target - alpha)

    theta = theta0.copy()
    log_p = log_p0
    grad = grad0
    eps_hist, acc_hist, nlf_hist = [], [], []
    div_count = 0

    for t in range(1, n_iter + 1):
        eps = np.exp(log_step)
        theta, log_p, grad, alpha, n_lf, divergent = nuts_step(
            theta, log_p, grad, M_inv, chol_M, eps, grad_fn, rng, max_treedepth)
        if divergent:
            div_count += 1
        # Dual averaging update (Hoffman-Gelman eqs. 7-8)
        eta = 1.0 / (t + t0)
        H_bar = (1.0 - eta) * H_bar + eta * (target - alpha)
        log_step = mu - (np.sqrt(t) / gamma) * H_bar
        eta_avg = t ** (-kappa)
        log_step_avg = eta_avg * log_step + (1.0 - eta_avg) * log_step_avg
        eps_hist.append(eps)
        acc_hist.append(alpha)
        nlf_hist.append(n_lf)

        if verbose and t in (50, 100, 250, 500, 750, 1000):
            print(f"  iter {t:>4d}: step(curr)={eps:.4f}  "
                  f"step(running)={np.exp(log_step_avg):.4f}  "
                  f"alpha={alpha:.3f}  H_bar={H_bar:+.4f}")

    final_step = np.exp(log_step_avg)
    return (final_step, theta, log_p, grad,
            np.array(eps_hist), np.array(acc_hist), np.array(nlf_hist), div_count)


# ---------------------------------------------------------------------------
# Run on arK with bridgestan, BlackJAX-default dual-averaging hyperparams
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import time

    # Pure-bridgestan pipeline: load model, find MAP and Hessian via Stan's
    # C++ autodiff, then run NUTS with our BlackJAX-style dual averaging.
    print("[1] Loading arK Stan model via bridgestan...", flush=True)
    bs_model = load_stan_model('arK_arK')
    d = bs_model.param_unc_num()
    print(f"    unconstrained dim = {d}")

    print("[2] Finding MAP + Hessian via bridgestan (L-BFGS on log_density_gradient,"
          "\n    autodiff Hessian via log_density_hessian)...", flush=True)
    t0_wall = time.perf_counter()
    info = find_map_and_metric(bs_model)
    t_map_hess = time.perf_counter() - t0_wall
    x_map  = info['x_map']
    log_p0 = info['log_p_at_map']
    grad0  = info['grad_at_map']
    Sigma  = info['Sigma']
    chol_M = info['chol_M']
    M_inv  = Sigma     # inv mass matrix = posterior covariance (HMC convention)
    eigs = np.linalg.eigvalsh(Sigma)
    print(f"    t = {t_map_hess:.2f}s")
    print(f"    log p at MAP = {log_p0:.4f}, ‖grad‖ = {np.linalg.norm(grad0):.2e} (should be ~0)")
    print(f"    Σ eig min/max = {eigs.min():.2e} / {eigs.max():.2e}, cond = {eigs.max()/eigs.min():.2e}")

    # gradient closure with caching of the value (so leapfrog and energy reuse it)
    def grad_fn(x):
        _, g = bs_model.log_density_gradient(x, propto=False, jacobian=True)
        return g
    def grad_fn_with_value(x):
        lp, g = bs_model.log_density_gradient(x, propto=False, jacobian=True)
        return float(lp), g
    grad_fn._with_value = grad_fn_with_value

    # Run dual averaging — BlackJAX defaults
    INIT_STEP = d ** -0.25                  # = 7^-0.25 ≈ 0.65 (BlackJAX's INIT_STEP_SIZE_FN)
    print(f"\n[3] NUTS + BlackJAX-style dual averaging (1000 iters from MAP, init step={INIT_STEP:.4f})")
    print(f"    Hyperparams: target=0.8, gamma=0.05, kappa=0.75, t0=10")

    rng = np.random.default_rng(42)
    t0_wall = time.perf_counter()
    final_step, theta_end, lp_end, g_end, eps_hist, acc_hist, nlf_hist, div_count = \
        dual_averaging_run(
            eps_0=INIT_STEP, target=0.8, gamma=0.05, kappa=0.75, t0=10,
            n_iter=1000,
            theta0=x_map, log_p0=log_p0, grad0=grad0,
            M_inv=M_inv, chol_M=chol_M, grad_fn=grad_fn, rng=rng,
            max_treedepth=10, verbose=True)
    t_adapt = time.perf_counter() - t0_wall
    print(f"\n  -> final adapted step (running mean) = {final_step:.4f}")
    print(f"  -> last 100 iters: median current step = {np.median(eps_hist[-100:]):.4f}, "
          f"mean accept = {acc_hist[-100:].mean():.3f}, "
          f"mean leapfrogs = {nlf_hist[-100:].mean():.2f}")
    print(f"  -> divergences during adaptation: {div_count}")
    print(f"  -> wall time: {t_adapt:.2f}s")

    # Now sample with the final step, no further adaptation
    print(f"\n[4] Sampling 1000 iters at frozen step={final_step:.4f}")
    theta = theta_end.copy(); log_p = lp_end; grad = g_end
    accs, nlfs = [], []
    div_count2 = 0
    t0_wall = time.perf_counter()
    for t in range(1000):
        theta, log_p, grad, alpha, n_lf, div = nuts_step(
            theta, log_p, grad, M_inv, chol_M, final_step, grad_fn, rng)
        if div: div_count2 += 1
        accs.append(alpha); nlfs.append(n_lf)
    t_sample = time.perf_counter() - t0_wall
    accs = np.array(accs); nlfs = np.array(nlfs)
    print(f"  mean accept = {accs.mean():.3f}")
    print(f"  divergences = {div_count2}")
    print(f"  mean leapfrogs/draw = {nlfs.mean():.2f}")
    print(f"  wall time: {t_sample:.2f}s")

    # Direct cmdstan parallel sampling at the same frozen step.
    # Convert unconstrained MAP -> constrained dict for cmdstan init.
    print(f"\n[5] Parallel cmdstan: 14 chains × 1000 samples, NO adaptation,")
    print(f"    metric=Σ̂ from bridgestan, step={final_step:.4f}")
    map_constrained_arr = bs_model.param_constrain(x_map)
    cnames = bs_model.param_names()
    init_constrained = {}
    for nm, v in zip(cnames, map_constrained_arr):
        if '.' in nm:
            base, *idx = nm.split('.')
            init_constrained.setdefault(base, {})[int(idx[0]) - 1] = float(v)
        else:
            init_constrained[nm] = float(v)
    init_constrained = {k: ([v[i] for i in sorted(v)] if isinstance(v, dict) else v)
                        for k, v in init_constrained.items()}
    res14 = cmdstan_sample_parallel(
        'arK_arK',
        num_chains=14, parallel_chains=14,
        num_warmup=0, num_samples=1000,
        step_size=float(final_step), inv_metric=Sigma,
        init_constrained=init_constrained,
        adapt_engaged=False)
    print(f"    14 chains wall = {res14['wall_total']:.2f}s   "
          f"per-chain sample max = {res14['per_chain_samp_max']:.2f}s   "
          f"mean = {res14['per_chain_samp_mean']:.2f}s   "
          f"sum-cpu = {res14['per_chain_samp_total_cpu']:.2f}s")
    speedup_14 = res14['per_chain_samp_total_cpu'] / res14['wall_total']
    print(f"    parallelism efficiency: {speedup_14:.2f}x of single-chain "
          f"(out of 14 ideal)")

    # Scaling test: 140 chains
    print(f"\n[6] Parallel cmdstan: 140 chains × 1000 samples, parallel=14")
    res140 = cmdstan_sample_parallel(
        'arK_arK',
        num_chains=140, parallel_chains=14,
        num_warmup=0, num_samples=1000,
        step_size=float(final_step), inv_metric=Sigma,
        init_constrained=init_constrained,
        adapt_engaged=False)
    print(f"    140 chains wall = {res140['wall_total']:.2f}s   "
          f"per-chain sample max = {res140['per_chain_samp_max']:.2f}s   "
          f"sum-cpu = {res140['per_chain_samp_total_cpu']:.2f}s")
    speedup_140 = res140['per_chain_samp_total_cpu'] / res140['wall_total']
    print(f"    parallelism efficiency: {speedup_140:.2f}x")
    print(f"    (vs 14-chain wall × 10 batches expected = {res14['wall_total']*10:.2f}s)")
