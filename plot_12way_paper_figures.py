"""Generate paper-style figures for the 12-way comparison on PosteriorDB.

12 samplers laid out as a 4-row x 3-column grid:
  Row 1 (MAKLA family, 4 samplers):   MAKLA  |  1-sys ATF  |  2-sys ATF  |  Coupled MAKLA
                                      (4 fits in 3 cols by spilling the 4th over the next row)
We instead use 4 rows x 3 cols where:
  Row 1: MAKLA, 1-sys, 2-sys
  Row 2: Coupled MAKLA, NUTS hess+da (BkJ), NUTS hess+wnd_diag (BkJ)
  Row 3: NUTS hess+wnd_full (BkJ), NUTS van+wnd_diag (BkJ), NUTS van+wnd_full (BkJ)
  Row 4: NUTS hess+da (CS), NUTS van+wnd_diag (CS), NUTS van+wnd_full (CS)

Outputs to <repo>/Two_System_Sampler/images/12way_*.pdf and prints
mean-error / R-hat tables to stdout.

Usage:
  ~/venv314/bin/python plot_12way_paper_figures.py
  ~/venv314/bin/python plot_12way_paper_figures.py --rhat-threshold 1.01
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO = Path("/Users/danielpaulin/Library/CloudStorage/GoogleDrive-paulindani@gmail.com/My Drive/MAKLA")
DEFAULT_BKJ_DIR = REPO / "paper_results" / "results_9way"
DEFAULT_CS_DIR = REPO / "paper_results" / "results_cmdstan_3way"
DEFAULT_OUT_DIR = REPO / "Two_System_Sampler" / "images"


# (label, src_dir_key, NPZ basename, paper display name, color)
#   src_dir_key in {"BkJ", "CS"} selects paper_results/results_9way vs paper_results/results_cmdstan_3way
SAMPLERS = [
    # MAKLA-BCSS-2 family (BlackJAX) -- 4 samplers
    ("makla",              "BkJ", "bench_makla.npz",
     "MAKLA-BCSS-2",                                               "tab:blue"),
    ("3atf_1sys",          "BkJ", "bench_3atf_1sys.npz",
     "1-system Adaptive MAKLA-BCSS-2",                             "tab:green"),
    ("3atf_2sys",          "BkJ", "bench_3atf_2sys.npz",
     "2-system Adaptive MAKLA-BCSS-2",                             "tab:red"),
    ("coupled_makla",      "BkJ", "bench_coupled_makla.npz",
     "Coupled MAKLA-BCSS-2",                                       "tab:purple"),
    # NUTS family (BlackJAX) -- 5 samplers
    ("nuts_hess_da_bkj",    "BkJ", "bench_nuts_hess_da.npz",
     "BlackJAX NUTS, Hessian preconditioned,\ndual-averaging step adaptation",   "tab:orange"),
    ("nuts_hess_wnd_diag", "BkJ", "bench_nuts_hess_wnd_diag.npz",
     "BlackJAX NUTS, Hessian preconditioned,\nwindow adaptation (diagonal mass)", "tab:olive"),
    ("nuts_hess_wnd_full", "BkJ", "bench_nuts_hess_wnd_full.npz",
     "BlackJAX NUTS, Hessian preconditioned,\nwindow adaptation (full mass)",     "tab:brown"),
    ("nuts_van_wnd_diag_bkj", "BkJ", "bench_nuts_van_wnd_diag.npz",
     "BlackJAX NUTS, no preconditioning,\nwindow adaptation (diagonal mass)",     "tab:pink"),
    ("nuts_van_wnd_full_bkj", "BkJ", "bench_nuts_van_wnd_full.npz",
     "BlackJAX NUTS, no preconditioning,\nwindow adaptation (full mass)",         "tab:gray"),
    # NUTS family (CmdStan) -- 3 samplers
    ("nuts_hess_da_cs",    "CS", "bench_cmdstan_nuts_hess_da.npz",
     "CmdStan NUTS, Hessian preconditioned,\ndual-averaging step adaptation",  "darkorange"),
    ("nuts_van_wnd_diag_cs", "CS", "bench_cmdstan_nuts_van_wnd_diag.npz",
     "CmdStan NUTS, no preconditioning,\nwindow adaptation (diagonal mass)",   "deeppink"),
    ("nuts_van_wnd_full_cs", "CS", "bench_cmdstan_nuts_van_wnd_full.npz",
     "CmdStan NUTS, no preconditioning,\nwindow adaptation (full mass)",       "dimgray"),
]


def load_all(bkj_dir: Path, cs_dir: Path) -> dict:
    sys.path.insert(0, str(REPO))
    from bench_common import load_npz

    out = {}
    for label, src, basename, _, _ in SAMPLERS:
        d = bkj_dir if src == "BkJ" else cs_dir
        p = d / basename
        if not p.exists():
            print(f"  (missing) {p}")
            continue
        out[label] = load_npz(str(p))
    return out


def collect_models(per_sampler: dict) -> list[str]:
    return sorted(set().union(*(set(d.keys()) for d in per_sampler.values())))


def model_dims(per_sampler: dict, models: list[str]) -> dict:
    dims = {}
    for m in models:
        for s in per_sampler:
            f = per_sampler[s].get(m, {})
            if "d" in f:
                dims[m] = int(float(f["d"]))
                break
    return dims


# -----------------------------------------------------------------------------
# Figure 1: minimum grad/ESS vs dimension, 4x3 grid (12 samplers)
# -----------------------------------------------------------------------------

def plot_min_grad_per_ess(per_sampler, models, dims, out_path: Path):
    """4x3 grid; one panel per sampler. y axis log, lower is better.

    Point estimate (y-coordinate): the DIRECT `grad_per_ess_max` field --
    the per-model maximum across components of grad/ESS computed once on
    all 140 chains via the i.i.d.-cross-chain ESS estimator (no
    bootstrap-mean smoothing). Error bar (yerr): bootstrap SD across
    B=200 chain-resamples (`boot_grad_per_ess_max_sd`). Geometric mean
    is computed on the direct point estimates."""
    fig, axes = plt.subplots(4, 3, figsize=(15, 17), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    # Compute global y range for consistent scaling.
    all_vals = []
    for label, _src, _bn, _disp, _col in SAMPLERS:
        if label not in per_sampler:
            continue
        for m in models:
            f = per_sampler[label].get(m, {})
            if "grad_per_ess_max" in f and "error" not in f:
                v = float(f["grad_per_ess_max"])
                if np.isfinite(v) and v > 0:
                    all_vals.append(v)
    y_lo = max(1.0, min(all_vals) / 2)
    y_hi = max(all_vals) * 2

    for ax, (label, _src, _bn, display, color) in zip(axes_flat, SAMPLERS):
        if label not in per_sampler:
            ax.set_title(f"{display}\n(missing)", fontsize=11)
            continue
        xs, ys, ys_sd = [], [], []
        for m in models:
            f = per_sampler[label].get(m, {})
            if "error" in f or "grad_per_ess_max" not in f:
                continue
            v = float(f["grad_per_ess_max"])
            if not (np.isfinite(v) and v > 0):
                continue
            xs.append(dims[m])
            ys.append(v)
            ys_sd.append(float(f.get("boot_grad_per_ess_max_sd", 0.0)))
        xs, ys, ys_sd = np.array(xs), np.array(ys), np.array(ys_sd)

        ax.errorbar(xs, ys, yerr=ys_sd, fmt='o', color=color, alpha=0.75,
                    ecolor=color, capsize=2, ms=5, lw=0.9)
        if len(ys) > 0:
            gm = float(np.exp(np.mean(np.log(ys[ys > 0]))))
            ax.axhline(gm, ls='--', color=color, alpha=0.6, lw=1.2)
            ax.text(0.97, 0.95, f"geometric mean = {gm:.2f}",
                    transform=ax.transAxes,
                    ha='right', va='top', fontsize=13, color=color,
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.35', fc='white', ec=color,
                              alpha=0.85, lw=0.8))

        ax.set_yscale('log')
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(display, fontsize=11)
        ax.grid(True, which='both', alpha=0.3)
        ax.tick_params(axis='both', labelsize=10)

    for ax in axes[-1, :]:
        ax.set_xlabel('Posterior dimension $d$', fontsize=12)
    for ax in axes[:, 0]:
        ax.set_ylabel('Minimum gradient evaluations\nper effective sample',
                      fontsize=12)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', format='pdf')
    plt.close(fig)
    print(f"  saved {out_path}")


# -----------------------------------------------------------------------------
# Figure 2: TOTAL ess_min/sec vs dimension (higher is better)
# -----------------------------------------------------------------------------

def _direct_ess_min_per_sec_total(f):
    """Direct (non-bootstrap) point estimate of the total ESS_min/sec
    across all chains. Computed as ess_min * n_chains / t_sample, where
    n_chains is recovered from the bootstrap fields' ratio (PAR_RUNS for
    base/adaptive MAKLA, but n_chains_total = N1+N2 = 14*8d for Coupled
    MAKLA, etc., so we don't hard-code 140)."""
    em  = float(f.get("ess_min", float('nan')))
    ts  = float(f.get("t_sample", float('nan')))
    bm  = float(f.get("boot_ess_min_per_sec", float('nan')))
    bmt = float(f.get("boot_ess_min_per_sec_total", float('nan')))
    if not (em > 0 and ts > 0 and bm > 0 and bmt > 0):
        return float('nan')
    n_chains = bmt / bm   # exact ratio gives the per-sampler chain count
    return em * n_chains / ts


def plot_ess_min_per_sec(per_sampler, models, dims, out_path: Path):
    """Same point/SD convention as `plot_min_grad_per_ess`: the y-coord is
    the DIRECT ESS_min/sec total (computed inline from `ess_min`,
    `t_sample` and the bootstrap-implied chain count); the yerr is the
    bootstrap SD across B=200 chain-resamples."""
    fig, axes = plt.subplots(4, 3, figsize=(15, 17), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    all_vals = []
    for label, _src, _bn, _disp, _col in SAMPLERS:
        if label not in per_sampler:
            continue
        for m in models:
            f = per_sampler[label].get(m, {})
            if "error" not in f:
                v = _direct_ess_min_per_sec_total(f)
                if np.isfinite(v) and v > 0:
                    all_vals.append(v)
    y_lo = min(all_vals) / 2
    y_hi = max(all_vals) * 2

    for ax, (label, _src, _bn, display, color) in zip(axes_flat, SAMPLERS):
        if label not in per_sampler:
            ax.set_title(f"{display}\n(missing)", fontsize=11)
            continue
        xs, ys, ys_sd = [], [], []
        for m in models:
            f = per_sampler[label].get(m, {})
            if "error" in f:
                continue
            v = _direct_ess_min_per_sec_total(f)
            if not (np.isfinite(v) and v > 0):
                continue
            xs.append(dims[m])
            ys.append(v)
            ys_sd.append(float(f.get("boot_ess_min_per_sec_total_sd", 0.0)))
        xs, ys, ys_sd = np.array(xs), np.array(ys), np.array(ys_sd)

        ax.errorbar(xs, ys, yerr=ys_sd, fmt='o', color=color, alpha=0.75,
                    ecolor=color, capsize=2, ms=5, lw=0.9)
        if len(ys) > 0:
            gm = float(np.exp(np.mean(np.log(ys[ys > 0]))))
            ax.axhline(gm, ls='--', color=color, alpha=0.6, lw=1.2)
            ax.text(0.97, 0.05, f"geometric mean = {gm:,.0f}",
                    transform=ax.transAxes,
                    ha='right', va='bottom', fontsize=13, color=color,
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.35', fc='white', ec=color,
                              alpha=0.85, lw=0.8))

        ax.set_yscale('log')
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(display, fontsize=11)
        ax.grid(True, which='both', alpha=0.3)
        ax.tick_params(axis='both', labelsize=10)

    for ax in axes[-1, :]:
        ax.set_xlabel('Posterior dimension $d$', fontsize=12)
    for ax in axes[:, 0]:
        ax.set_ylabel('Total worst-coordinate effective\nsample size per second',
                      fontsize=12)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', format='pdf')
    plt.close(fig)
    print(f"  saved {out_path}")


# -----------------------------------------------------------------------------
# Tables
# -----------------------------------------------------------------------------

def compute_mean_errors(per_sampler, models):
    if "makla" not in per_sampler:
        print("  WARNING: 'makla' not loaded -- skipping mean-error table.")
        return {}
    rel_errs = {}
    for m in models:
        ref_fld = per_sampler["makla"].get(m, {})
        if "mean" not in ref_fld or "std" not in ref_fld:
            continue
        ref_mean = np.asarray(ref_fld["mean"])
        ref_std  = np.asarray(ref_fld["std"])
        ref_std_safe = np.where(ref_std > 0, ref_std, np.nan)
        for label, _src, _bn, _disp, _col in SAMPLERS:
            if label not in per_sampler:
                continue
            f = per_sampler[label].get(m, {})
            if "error" in f or "mean" not in f:
                continue
            mean_s = np.asarray(f["mean"])
            if mean_s.shape != ref_mean.shape:
                continue
            err = np.abs(mean_s - ref_mean) / ref_std_safe
            rel_errs[(label, m)] = float(np.nanmax(err))
    return rel_errs


def report_mean_errors(rel_errs, models, fail_threshold=1.0):
    print(f"\n{'='*100}")
    print(f"  Posterior-mean accuracy: max_j |mean_sampler[j] - mean_MAKLA[j]| / std_MAKLA[j]")
    print(f"  Failed = max relative error > {fail_threshold} (= 1 MAKLA std)")
    print(f"{'='*100}")
    print(f"  {'sampler':46s}  {'#failed':>8s}  {'max err':>9s}  failing models (max_err)")
    print("  " + "-" * 120)
    for label, _src, _bn, display, _col in SAMPLERS:
        flat_disp = display.replace("\n", " ")
        errs_for_label = [(m, rel_errs[(label, m)]) for m in models if (label, m) in rel_errs]
        if not errs_for_label:
            print(f"  {flat_disp:46s}  (missing)")
            continue
        errs_arr = np.array([e for _, e in errs_for_label])
        max_err = float(np.max(errs_arr))
        failed  = sorted([(m, e) for m, e in errs_for_label if e > fail_threshold],
                         key=lambda t: -t[1])
        fail_str = ", ".join(f"{m}({e:.2f})" for m, e in failed[:5])
        if len(failed) > 5:
            fail_str += f", ... +{len(failed)-5} more"
        print(f"  {flat_disp:46s}  {len(failed):>8d}  {max_err:>9.3f}  {fail_str}")


def report_rhat_failures(per_sampler, models, rhat_threshold=1.01):
    print(f"\n{'='*100}")
    print(f"  R-hat convergence: models where R-hat_max > {rhat_threshold} for each method")
    print(f"{'='*100}")
    print(f"  {'sampler':46s}  {'#failed':>8s}  {'max Rhat':>9s}  failing models (Rhat_max)")
    print("  " + "-" * 120)
    for label, _src, _bn, display, _col in SAMPLERS:
        flat_disp = display.replace("\n", " ")
        if label not in per_sampler:
            print(f"  {flat_disp:46s}  (missing)")
            continue
        rh_per_model = []
        for m in models:
            f = per_sampler[label].get(m, {})
            if "error" in f:
                continue
            if "rhat_max" in f:
                rh_per_model.append((m, float(f["rhat_max"])))
        if not rh_per_model:
            print(f"  {flat_disp:46s}  no R-hat field saved")
            continue
        max_rh = max(r for _, r in rh_per_model)
        failed = sorted([(m, r) for m, r in rh_per_model if r > rhat_threshold],
                        key=lambda t: -t[1])
        fail_str = ", ".join(f"{m}({r:.4f})" for m, r in failed[:5])
        if len(failed) > 5:
            fail_str += f", ... +{len(failed)-5} more"
        print(f"  {flat_disp:46s}  {len(failed):>8d}  {max_rh:>9.4f}  {fail_str}")


def report_geomeans(per_sampler, models):
    print(f"\n{'='*100}")
    print(f"  Geometric means across {len(models)} PosteriorDB models")
    print(f"{'='*100}")
    print(f"  {'sampler':46s}  {'g/ess_worst geomean':>20s}  {'ess_min/sec_total geomean':>27s}")
    print("  " + "-" * 100)
    for label, _src, _bn, display, _col in SAMPLERS:
        flat_disp = display.replace("\n", " ")
        if label not in per_sampler:
            print(f"  {flat_disp:46s}  (missing)")
            continue
        gpe_vals, eps_vals = [], []
        for m in models:
            f = per_sampler[label].get(m, {})
            if "error" in f:
                continue
            if "grad_per_ess_max" in f:
                v = float(f["grad_per_ess_max"])
                if np.isfinite(v) and v > 0: gpe_vals.append(v)
            v_eps = _direct_ess_min_per_sec_total(f)
            if np.isfinite(v_eps) and v_eps > 0: eps_vals.append(v_eps)
        gm_gpe = float(np.exp(np.mean(np.log(gpe_vals)))) if gpe_vals else float("nan")
        gm_eps = float(np.exp(np.mean(np.log(eps_vals)))) if eps_vals else float("nan")
        print(f"  {flat_disp:46s}  {gm_gpe:>20.2f}  {gm_eps:>27,.0f}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bkj-dir", default=str(DEFAULT_BKJ_DIR))
    ap.add_argument("--cs-dir", default=str(DEFAULT_CS_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--mean-err-threshold", type=float, default=1.0)
    ap.add_argument("--rhat-threshold", type=float, default=1.01)
    args = ap.parse_args()

    bkj_dir   = Path(args.bkj_dir)
    cs_dir   = Path(args.cs_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading BkJ from {bkj_dir} and CS from {cs_dir}")
    per_sampler = load_all(bkj_dir, cs_dir)
    if not per_sampler:
        print("No NPZ files found. Aborting.")
        sys.exit(1)
    models = collect_models(per_sampler)
    dims   = model_dims(per_sampler, models)
    print(f"  loaded {len(per_sampler)} samplers, {len(models)} models")

    plot_min_grad_per_ess(per_sampler, models, dims,
                           out_dir / "12way_min_grad_per_ess.pdf")
    plot_ess_min_per_sec(per_sampler, models, dims,
                          out_dir / "12way_ess_min_per_sec.pdf")

    rel_errs = compute_mean_errors(per_sampler, models)
    report_mean_errors(rel_errs, models, fail_threshold=args.mean_err_threshold)
    report_rhat_failures(per_sampler, models, rhat_threshold=args.rhat_threshold)
    report_geomeans(per_sampler, models)


if __name__ == "__main__":
    main()
