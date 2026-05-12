// PosteriorDB original `one_comp_mm_elim_abs.stan` --
// see /private/tmp/posteriordb/posterior_database/models/stan/one_comp_mm_elim_abs.stan.
//
// Uses Stan's implicit BDF integrator with default tolerances:
//   relative_tolerance = 1e-10
//   absolute_tolerance = 1e-10
//   max_num_steps      = 1e8
//
// We restored this (replacing the modified `integrate_ode_rk45` version that
// used rtol=atol=1e-6 with max_steps=200000 to "match JAX's odeint precision")
// because the modified explicit-RK45 form crashed CmdStan's NUTS warmup on a
// few chains: `find_reasonable_step_size` couldn't find a working initial step
// before the RK45 integrator hit `max_num_steps` in the stiff regions of
// Michaelis-Menten elimination, and CmdStan throws (rather than returning
// NaN as JAX does), terminating the chain process.
//
// Backup of the previous RK45 version: stan_models/____old/one_comp_mm_elim_abs_one_comp_mm_elim_abs.RK45.stan
functions {
  array[] real one_comp_mm_elim_abs(real t, array[] real y,
                                    array[] real theta, array[] real x_r,
                                    array[] int x_i) {
    array[1] real dydt;
    real k_a = theta[1]; // Dosing rate in 1/day
    real K_m = theta[2]; // Michaelis-Menten constant in mg/L
    real V_m = theta[3]; // Maximum elimination rate in 1/day
    real D = x_r[1];
    real V = x_r[2];
    real dose = 0;
    real elim = (V_m / V) * y[1] / (K_m + y[1]);

    if (t > 0) {
      dose = exp(-k_a * t) * D * k_a / V;
    }

    dydt[1] = dose - elim;

    return dydt;
  }
}
data {
  real t0; // Initial time in days;
  // This is currently hardcoded in data transformations
  // Uncomment this line to get original model
  // real C0[1]; // Initial concentration at t0 in mg/L

  real D; // Total dosage in mg
  real V; // Compartment volume in L

  int<lower=1> N_t;
  array[N_t] real times; // Measurement times in days

  // Measured concentrations in effect compartment in mg/L
  array[N_t] real C_hat;
}
transformed data {
  // Comment out the next line to get the original model
  array[1] real C0 = {0.0};
  array[2] real x_r = {D, V};
  array[0] int x_i;
}
parameters {
  real<lower=0> k_a; // Dosing rate in 1/day
  real<lower=0> K_m; // Michaelis-Menten constant in mg/L
  real<lower=0> V_m; // Maximum elimination rate in 1/day
  real<lower=0> sigma;
}
transformed parameters {
  array[N_t, 1] real C;
  {
    array[3] real theta = {k_a, K_m, V_m};
    C = integrate_ode_bdf(one_comp_mm_elim_abs, C0, t0, times, theta, x_r,
                          x_i);
  }
}
model {
  // Priors
  k_a ~ cauchy(0, 1);
  K_m ~ cauchy(0, 1);
  V_m ~ cauchy(0, 1);
  sigma ~ cauchy(0, 1);

  // Likelihood
  for (n in 1 : N_t) {
    C_hat[n] ~ lognormal(log(C[n, 1]), sigma);
  }
}
generated quantities {
  array[N_t] real C_ppc;
  for (n in 1 : N_t) {
    C_ppc[n] = lognormal_rng(log(C[n, 1]), sigma);
  }
}
