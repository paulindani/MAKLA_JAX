// one_comp_mm_elim_abs -- modern OOP-style BDF interface (`ode_bdf`).
//
// Stan deprecated the function-based `integrate_ode_bdf` (which packed all
// parameters into `theta` / `x_r` / `x_i` arrays) in 2.24 in favour of
// `ode_bdf`, which:
//   * takes a vector-valued ODE function (not array-of-real),
//   * uses variadic args (parameters and data are passed directly through
//     to the user function -- no boxing/unboxing into a theta array),
//   * uses Stan's modern array-of-vector return type for the trajectory.
//
// Default tolerances of `ode_bdf(f, y0, t0, ts, ...)` (no `_tol` suffix):
//   relative_tolerance = 1e-10
//   absolute_tolerance = 1e-10
//   max_num_steps      = 1e8
// matching the function-based defaults exactly.
//
// Backups in stan_models/____old/:
//   one_comp_mm_elim_abs_one_comp_mm_elim_abs.RK45.stan           (modified RK45 -- crashed CmdStan)
//   one_comp_mm_elim_abs_one_comp_mm_elim_abs.integrate_ode_bdf.stan  (function-based BDF)
functions {
  vector one_comp_mm_elim_abs(real t, vector y,
                              real k_a, real K_m, real V_m,
                              real D, real V) {
    vector[1] dydt;
    real dose = (t > 0) ? exp(-k_a * t) * D * k_a / V : 0.0;
    real elim = (V_m / V) * y[1] / (K_m + y[1]);
    dydt[1] = dose - elim;
    return dydt;
  }
}
data {
  real t0; // Initial time in days
  // C0 is hardcoded to zero in transformed data (matches the original
  // PosteriorDB setup).
  real D;  // Total dosage in mg
  real V;  // Compartment volume in L

  int<lower=1> N_t;
  array[N_t] real times; // Measurement times in days
  array[N_t] real C_hat; // Measured concentrations in mg/L
}
transformed data {
  vector[1] C0 = [0.0]';
}
parameters {
  real<lower=0> k_a;   // Dosing rate in 1/day
  real<lower=0> K_m;   // Michaelis-Menten constant in mg/L
  real<lower=0> V_m;   // Maximum elimination rate in 1/day
  real<lower=0> sigma;
}
transformed parameters {
  // ode_bdf(f, y0, t0, ts, args...) -> array[N_t] vector[1]
  array[N_t] vector[1] C =
      ode_bdf(one_comp_mm_elim_abs, C0, t0, times, k_a, K_m, V_m, D, V);
}
model {
  // Priors
  k_a   ~ cauchy(0, 1);
  K_m   ~ cauchy(0, 1);
  V_m   ~ cauchy(0, 1);
  sigma ~ cauchy(0, 1);

  // Likelihood
  for (n in 1 : N_t) {
    C_hat[n] ~ lognormal(log(C[n][1]), sigma);
  }
}
generated quantities {
  array[N_t] real C_ppc;
  for (n in 1 : N_t) {
    C_ppc[n] = lognormal_rng(log(C[n][1]), sigma);
  }
}
