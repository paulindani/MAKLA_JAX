"""8-way synthetic-target orchestrator.

Runs 8 BlackJAX MAKLA / MALA samplers on the synthetic targets in
`jax_models_synthetic/`:

  * 4 MAKLA-family (decay criterion, h_start=2.4):
      makla / 3atf_1sys / 3atf_2sys / coupled_makla
  * 4 MALA-family (fixed acc>=0.574, h_start=1.0):
      mala_fxa / amala_1sys_fxa / amala_2sys_fxa / coupled_mala_fxa

This is the no-NUTS slice of `bench_17way_synthetic.py` — for cases where
you want a quick MAKLA-vs-MALA comparison on the synthetic targets without
paying for the (slow) NUTS warmup.

MALA samplers use only the fixed-acc-target criterion -- empirically the
decay criterion `acc >= 1 - h/16` is uniformly worse for overdamped
Langevin (3-1200x more gradient evals per ESS_worst on the synthetic
targets), consistent with the Roberts & Rosenthal (2001) optimal-scaling
result that MALA mixes best at acc ≈ 0.574.

Each MALA-fxa sampler mirrors its MAKLA counterpart at every step of the
bench protocol (Hessian-preconditioned Y coords, 140 chains × 14 shards,
same diffusion-time budgets). The fixed-acc variants (`*_fxa` suffix)
start the h-search from h=1.0 and shrink by 0.8 until the constant target
acceptance is met.

Models source: `jax_models_synthetic/` (the bench scripts honour
`BENCH_MODELS_PKG` / `BENCH_MODELS_DIR` env vars; the orchestrator pins
both to `jax_models_synthetic`).

Defaults:
  - `BENCH_BURNIN_TIME=2000`, `BENCH_SAMPLE_TIME=8000`  (small synthetic
    targets don't need the 5000/30000 budget the PosteriorDB panel uses).
  - Default targets: both `synthetic_student_t_d10` + `synthetic_banana_gc_d2`.

Output NPZ files MERGE new entries into existing files — so you can run
one synthetic target at a time and accumulate.

Usage:
  ~/venv314/bin/python bench_8way_synthetic.py
  # both default targets, all 8 samplers

  ~/venv314/bin/python bench_8way_synthetic.py --targets synthetic_student_t_d10
  # only Student-t -- existing banana entries preserved

  ~/venv314/bin/python bench_8way_synthetic.py --skip mala_fxa amala_1sys_fxa
  # 6 of 8 samplers

  ~/venv314/bin/python bench_8way_synthetic.py --burnin-time 1000 --sample-time 4000
  # cheaper run

By default, NPZ + log files are written to <repo>/results_8way_synthetic/.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


REPO    = Path("")
PYTHON  = "python"
DEFAULT_OUT_DIR  = REPO / "results_8way_synthetic"
DEFAULT_TARGETS  = ["synthetic_student_t_d10", "synthetic_banana_gc_d2"]


# Fixed-acc-target env config for MALA family. `BENCH_ACC_TARGET` selects the
# constant target; the h-search starts at h=1.0 and shrinks by 0.8.
_MALA_FXA = {"BENCH_ACC_TARGET": "0.574", "BENCH_H_START": "1.0"}


SAMPLERS = [
    # --- MAKLA family, decay criterion (4) ---
    ("makla",            "bench_makla.py",            "bench_makla.npz",            {}),
    ("3atf_1sys",        "bench_3phase_atf.py",       "bench_3atf_1sys.npz",        {"BENCH_NUM_SYSTEMS": "1"}),
    ("3atf_2sys",        "bench_3phase_atf.py",       "bench_3atf_2sys.npz",        {"BENCH_NUM_SYSTEMS": "2"}),
    ("coupled_makla",    "bench_coupled_makla.py",    "bench_coupled_makla.npz",    {}),
    # --- MALA family, fixed acc>=0.574, h_start=1.0 (4) ---
    ("mala_fxa",         "bench_mala.py",             "bench_mala_fxa.npz",         {**_MALA_FXA}),
    ("amala_1sys_fxa",   "bench_3phase_atf_mala.py",  "bench_amala_1sys_fxa.npz",   {**_MALA_FXA, "BENCH_NUM_SYSTEMS": "1"}),
    ("amala_2sys_fxa",   "bench_3phase_atf_mala.py",  "bench_amala_2sys_fxa.npz",   {**_MALA_FXA, "BENCH_NUM_SYSTEMS": "2"}),
    ("coupled_mala_fxa", "bench_coupled_mala.py",     "bench_coupled_mala_fxa.npz", {**_MALA_FXA}),
]


def _load_npz_safe(path: Path):
    if not path.exists():
        return {}
    sys.path.insert(0, str(REPO))
    from bench_common import load_npz
    return load_npz(str(path))


def _save_npz(path: Path, per_model: dict):
    sys.path.insert(0, str(REPO))
    from bench_common import save_npz
    save_npz(str(path), per_model)


def run_one(label, script, npz_path, log_path, extra_env, targets):
    existing = _load_npz_safe(npz_path)
    preserved = {m: f for m, f in existing.items() if m not in targets}

    env = {**os.environ, **extra_env,
           "BENCH_NPZ":  str(npz_path),
           "BENCH_ONLY": ",".join(targets),
           # Pin model source to the synthetic folder so the bench scripts
           # iterate over banana / student-t (etc.) rather than the standard
           # 45 PosteriorDB panel.
           "BENCH_MODELS_PKG": "jax_models_synthetic",
           "BENCH_MODELS_DIR": "./jax_models_synthetic"}
    cmd = [PYTHON, str(REPO / script)]
    print(f"\n[{label}] launching {' '.join(cmd)}")
    if extra_env:
        print(f"[{label}] extra env: {extra_env}")
    print(f"[{label}] BENCH_ONLY = {','.join(targets)}")
    if preserved:
        print(f"[{label}] preserving {len(preserved)} existing entr"
              f"{'y' if len(preserved) == 1 else 'ies'} for non-target model(s): "
              f"{sorted(preserved.keys())}")
    print(f"[{label}] log -> {log_path}")
    print(f"[{label}] npz -> {npz_path}")

    t0 = time.perf_counter()
    with open(log_path, "w") as f:
        result = subprocess.run(cmd, cwd=str(REPO), env=env,
                                stdout=f, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0

    if result.returncode != 0:
        print(f"[{label}] FAILED with rc={result.returncode}")
        with open(log_path) as f:
            print(f.read()[-2000:])
        return None

    # Merge new entries into preserved entries.
    new_data = _load_npz_safe(npz_path)
    merged = {**preserved, **new_data}
    _save_npz(npz_path, merged)
    final_keys = sorted(merged.keys())
    print(f"[{label}] DONE in {wall:.1f}s  --  npz now contains: {final_keys}")
    return wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS,
                    help="synthetic targets to run "
                         "(jax_models_synthetic/<name>.py). "
                         f"Default: {DEFAULT_TARGETS}")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="sampler labels to skip "
                         "(e.g. --skip mala_fxa coupled_mala_fxa)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--burnin-time", type=float, default=2000.0,
                    help="MAKLA/MALA-family BENCH_BURNIN_TIME (default 2000)")
    ap.add_argument("--sample-time", type=float, default=8000.0,
                    help="MAKLA/MALA-family BENCH_SAMPLE_TIME (default 8000)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = set(args.skip)

    common_env = {
        "BENCH_BURNIN_TIME": str(args.burnin_time),
        "BENCH_SAMPLE_TIME": str(args.sample_time),
    }

    print(f"=== bench_8way_synthetic ===")
    print(f"  targets   : {args.targets}")
    print(f"  out_dir   : {out_dir}")
    print(f"  budget    : burnin={args.burnin_time}  sample={args.sample_time}  "
          f"(diffusion-time, MAKLA/MALA-family)")
    print(f"  samplers  : {[s[0] for s in SAMPLERS if s[0] not in skip]}")

    walls = {}
    for label, script, npz_basename, extra_env in SAMPLERS:
        if label in skip:
            print(f"\n[{label}] SKIPPED via --skip")
            continue
        env = {**common_env, **extra_env}
        walls[label] = run_one(
            label, script,
            out_dir / npz_basename,
            out_dir / f"{label}.log",
            env, args.targets)

    print(f"\n{'='*70}\nWall-time per sampler:")
    for label, w in walls.items():
        if w is None:
            print(f"  {label:22s} FAILED")
        else:
            print(f"  {label:22s} {w:.1f}s")


if __name__ == "__main__":
    main()
