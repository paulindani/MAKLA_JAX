"""Float32 / GPU wrapper around `bench_8way_3hard.py`.

Identical to running

    BENCH_USE_X64=0 BENCH_EPS=1e-4 BENCH_STUCK_ABS_EPS=1e-5 \\
        python -u bench_8way_3hard.py --out-dir results_big_gpu [other args]

i.e. it sets the three float32-safe environment variables in `os.environ`
and forwards every CLI argument straight to `bench_8way_3hard.py`. If the
user does not supply `--out-dir`, the default is changed from
`results_big` to `results_big_gpu` so the float32 NPZs do not overwrite
the fp64 CPU run.

Usage
-----
  # Run all 8 samplers on all 3 models, float32:
  python -u bench_8way_3hard_float32_gpu.py

  # Forward arbitrary flags through to bench_8way_3hard.py:
  python -u bench_8way_3hard_float32_gpu.py --skip-sampler makla --force

  # Override the out-dir if you want a different folder:
  python -u bench_8way_3hard_float32_gpu.py --out-dir results_float32_alt
"""
import os
import sys
from pathlib import Path


# Float32 / GPU-safe overrides for the JAX kernels. These MUST be set
# before bench_8way_3hard.py imports jax (which happens inside the
# subprocesses it spawns), so we mutate os.environ here -- the child
# Python process inherits them via execvp.
FLOAT32_ENV = {
    "BENCH_USE_X64":       "0",      # JAX_ENABLE_X64=0
    "BENCH_EPS":           "1e-4",   # ridge floor for cov projection in fp32
    "BENCH_STUCK_ABS_EPS": "1e-5",   # stuck-chain abs threshold in fp32
}

DEFAULT_OUT_DIR = "results_big_gpu"


def main() -> None:
    for k, v in FLOAT32_ENV.items():
        os.environ[k] = v

    # Forward all CLI args to bench_8way_3hard.py. Inject --out-dir
    # results_big_gpu only if the user did not supply their own.
    fwd_args = list(sys.argv[1:])
    if not any(a == "--out-dir" or a.startswith("--out-dir=") for a in fwd_args):
        fwd_args.extend(["--out-dir", DEFAULT_OUT_DIR])

    here = Path(__file__).resolve().parent
    target = here / "bench_8way_3hard.py"
    if not target.exists():
        raise FileNotFoundError(f"Cannot find {target}")

    cmd = [sys.executable, "-u", str(target), *fwd_args]
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
