# Spatial competing-risks simulation and Bayesian fit.
#
# Where the generating values come from:
#   - Spatial ranges, exponents and variance components: Table 4 of the paper Clark et al(2026).
#   - OTB regression coefficients (13 terms): Table 3 of the paper.
#   - The paper only analyzes OTB, not DBE. For the two-cause simulation I assume
#     the DBE coefficients equal the OTB ones, except for a +0.20 intercept shift.
#   - Both causes are assumed to have the same total conditional log-lifetime
#     variance, 0.216.
#
# Simulation settings:
#   - rho = 0.1 and 0.6, with a fixed cmax = 6.23 (which is maximum of time-to-event in GPU dataset).
#   - rho is the share of variance that is spatial, not a pairwise spatial correlation. 
#     The spatial and residual components are rescaled by rho and always sum to 0.216.
#
# About the priors:
#   - The Stan model uses moderately informative fixed priors, and they stay the same across rho, censoring, cause and
#     replicate.
#   - The fit uses only the observed event times and censoring. The latent
#     physical and logical effects (v, w) and the covariance parameters are all
#     estimated jointly.

paper_estimates <- list(
  residual_var = 0.182,
  physical_var = 0.022,
  logical_var = 0.012,
  nu_v_raw = c(row = 0.964, column = 0.964),
  nu_w_raw = c(row = 1.876, column = 0.598),
  kappa_v = 1.297,
  kappa_w = 0.945,
  # Posterior means from Table 3. The reference levels are cage 3, slot 8 and node 4.
  beta_otb = c(
    intercept=2.002,
    cage1=0.647, cage2=0.263,
    slot1=0.046, slot2=0.039, slot3=0.062, slot4=0.052,
    slot5=0.075, slot6=0.019, slot7=0.003,
    node1=-0.272, node2=-0.302, node3=-0.063
  )
)
paper_estimates$total_var <- with(
  paper_estimates, residual_var + physical_var + logical_var
)
paper_estimates$physical_share <- with(
  paper_estimates, physical_var / (physical_var + logical_var)
)

# Builds the 13 x 2 coefficient matrix (OTB and DBE). The paper(Clark et al.(2023)) doesn't report
# DBE coefficients, so DBE is just OTB with a shifted intercept. The +0.20 keeps
# the DBE-vs-OTB intercept gap from the original script.
make_beta <- function(dbe_intercept_shift = 0.20) {
  otb <- paper_estimates$beta_otb
  dbe <- otb
  dbe["intercept"] <- dbe["intercept"] + dbe_intercept_shift
  cbind(OTB=otb, DBE=dbe)
}

# Generates the same categorical covariates as the paper (cage, slot, node).
# The paper doesn't give their joint distribution, so I sample each one
# uniformly. That is a simulation assumption.
make_covariates <- function(n) {
  cage <- sample.int(3L, n, replace=TRUE)
  slot <- sample.int(8L, n, replace=TRUE)
  node <- sample.int(4L, n, replace=TRUE)
  X <- cbind(
    intercept=rep(1, n),
    cage1=as.numeric(cage==1L), cage2=as.numeric(cage==2L),
    slot1=as.numeric(slot==1L), slot2=as.numeric(slot==2L),
    slot3=as.numeric(slot==3L), slot4=as.numeric(slot==4L),
    slot5=as.numeric(slot==5L), slot6=as.numeric(slot==6L),
    slot7=as.numeric(slot==7L),
    node1=as.numeric(node==1L), node2=as.numeric(node==2L),
    node3=as.numeric(node==3L)
  )
  stopifnot(identical(colnames(X), names(paper_estimates$beta_otb)))
  list(X=X, cage=cage, slot=slot, node=node)
}

# 1. Create the grid_size^2 GPU locations.
# The paper's ranges are in cabinet-coordinate and logical-hop units. Distances
# are normalized, so the ranges are divided by the same divisors. That way the
# correlation at a given number of cabinet steps or logical hops is preserved.

make_spatial <- function(grid_size = 5L, nu_v = NULL,
                         nu_w = NULL,
                         kappa_v = paper_estimates$kappa_v,
                         kappa_w = paper_estimates$kappa_w) {
  stopifnot(length(grid_size) == 1L, is.finite(grid_size),
            grid_size >= 2L, grid_size == as.integer(grid_size))
  if (is.null(nu_v)) nu_v <- paper_estimates$nu_v_raw / (grid_size - 1L)
  if (is.null(nu_w)) nu_w <- paper_estimates$nu_w_raw / floor(grid_size / 2)
  stopifnot(length(nu_v) == 2L, length(nu_w) == 2L,
            all(is.finite(c(nu_v, nu_w))), all(c(nu_v, nu_w) > 0),
            kappa_v > 0, kappa_v <= 2, kappa_w > 0, kappa_w <= 1)
  rc <- as.matrix(expand.grid(seq_len(grid_size), seq_len(grid_size)))
  # The logical layout alternates low and high positions along each axis,
  # e.g. 1,5,2,4,3 for a 5-position axis.
  mapping <- as.vector(rbind(seq_len(grid_size), rev(seq_len(grid_size))))
  mapping <- mapping[!duplicated(mapping)]
  rc2 <- cbind(mapping[rc[,1]], mapping[rc[,2]])
  axis_dist <- function(a) abs(outer(a, a, '-'))
  normalize <- function(d) if (max(d) > 0) d / max(d) else d
  d11 <- normalize(axis_dist(rc[,1]))
  d12 <- normalize(axis_dist(rc[,2]))
  d21 <- axis_dist(rc2[,1]); d21 <- normalize(pmin(d21, grid_size-d21))
  d22 <- axis_dist(rc2[,2]); d22 <- normalize(pmin(d22, grid_size-d22))
  Rv <- exp(-(d11/nu_v[1])^kappa_v-(d12/nu_v[2])^kappa_v)
  Rw <- exp(-(d21/nu_w[1])^kappa_w-(d22/nu_w[2])^kappa_w)
  # Not every combination of distances and exponents gives a positive definite
  # kernel, so check both before going on.
  for (R in list(Rv, Rw)) {
    if (min(eigen(R, symmetric=TRUE, only.values=TRUE)$values) <= 0)
      stop('Spatial kernel is not positive definite; revise its parameters.')
  }
  list(J=nrow(rc), physical=rc, logical=rc2, mapping=mapping,
       d11=d11,d12=d12,d21=d21,d22=d22,R_v=Rv,R_w=Rw,
       nu_v=nu_v,nu_w=nu_w,kappa_v=kappa_v,kappa_w=kappa_w)
}


# Calibrates the expected censoring rate using fresh spatial-effect draws.
# The marginal log-lifetime variance given the predictors stays fixed as rho
# varies.
calibrate_censoring <- function(target, beta, total_var, rho,
                                cross_cause=0, seed=901L, pilot_n=200000L,
                                cmax=NULL) {
  stopifnot(target>0, target<1)
  set.seed(seed)
  X <- make_covariates(pilot_n)$X
  Q <- diag(total_var)
  Q[1,2] <- Q[2,1] <- cross_cause*rho*sqrt(prod(total_var))
  noise <- matrix(rnorm(pilot_n*2L),pilot_n,2L) %*% chol(Q)
  logT <- X %*% beta + noise
  T <- exp(pmin(logT[,1],logT[,2]))
  # With a fixed cap, the censoring time is C = cmax * U^power, U ~ Uniform(0,1),
  # so P(C < T | T) = min(T/cmax, 1)^(1/power). We solve for the power that gives
  # the target marginal censoring rate, without using any replicate's latent times.
  if (!is.null(cmax)) {
    stopifnot(length(cmax)==1L, is.finite(cmax), cmax>0)
    ratio <- pmin(T/cmax,1)
    minimum <- mean(T>=cmax)
    if (target <= minimum)
      stop("Target censoring is unattainable with fixed cmax: minimum = ", minimum)
    objective <- function(log_power) mean(ratio^exp(-log_power))-target
    return(exp(uniroot(objective, c(-20,20))$root))
  }
  # Without a cap, C ~ Uniform(0, cmax), so P(C < T | T) = min(T/cmax, 1).
  objective <- function(log_c) mean(pmin(T/exp(log_c),1))-target
  exp(uniroot(objective, c(min(log(T))-20,max(log(T))+20))$root)
}

simulate_competing <- function(n=5200L, grid_size=5L, rho=.1,
                               censor_rate=.65, cross_cause=0,
                               beta=make_beta(),
                               total_var=rep(paper_estimates$total_var, 2L),
                               physical_share=paper_estimates$physical_share,
                               train_fraction=.8, seed=123L, cmax=6.23) {
  stopifnot(length(total_var)==2L, n>=grid_size^2, rho>=0, rho<1, abs(cross_cause)<1,
            physical_share>0, physical_share<1, train_fraction>0,
            train_fraction<1, all(total_var>0),
            all(dim(beta)==c(length(paper_estimates$beta_otb),2L)))
  spatial <- make_spatial(grid_size)
  if (is.null(cmax)) {
    cmax <- calibrate_censoring(
      censor_rate,beta,total_var,rho,cross_cause,seed=901L)
    censor_power <- 1
  } else {
    censor_power <- calibrate_censoring(
      censor_rate,beta,total_var,rho,cross_cause,seed=901L,cmax=cmax)
  }
  set.seed(seed)
  J <- spatial$J
  # Locations are balanced but randomly ordered, and covariates are drawn
  # independently of location.
  location <- sample(rep(seq_len(J), length.out=n))
  predictors <- make_covariates(n)
  X <- predictors$X
  Sigma <- function(variances) {
    A <- diag(variances)
    A[1,2] <- A[2,1] <- cross_cause*sqrt(prod(variances))
    A
  }
  Sigma_v <- Sigma(physical_share*rho*total_var)
  Sigma_w <- Sigma((1-physical_share)*rho*total_var)
  draw_effect <- function(R,S) {
    if (rho==0) return(matrix(0,J,2))
    t(chol(R)) %*% matrix(rnorm(J*2),J,2) %*% chol(S)
  }
  v <- draw_effect(spatial$R_v,Sigma_v)
  w <- draw_effect(spatial$R_w,Sigma_w)
  residual_sd <- sqrt((1-rho)*total_var)
  mu <- X %*% beta + v[location,,drop=FALSE]+w[location,,drop=FALSE]
  logT <- mu + sweep(matrix(rnorm(n*2),n,2),2,residual_sd,'*')
  latent_times <- exp(logT)
  true_time <- pmin(latent_times[,1],latent_times[,2])
  true_cause <- ifelse(latent_times[,1]<=latent_times[,2],1L,2L)
  C <- cmax * runif(n)^censor_power
  observed <- pmin(true_time,C)
  event <- ifelse(true_time<=C,true_cause,0L)
  # Split the train/test sets within each location, so every location has
  # training observations.
  train <- sort(unlist(lapply(split(seq_len(n),location), function(ix) {
    if(length(ix)<2) stop('Need >=2 units per location for train/test split.')
    sample(ix, max(1L,min(length(ix)-1L,floor(train_fraction*length(ix)))))
  }),use.names=FALSE))
  test <- setdiff(seq_len(n),train)
  stan_data <- function(ix) c(list(N=length(ix),J=J,K=ncol(X),
                                   X=X[ix,,drop=FALSE],location=as.integer(location[ix]),
                                   y=log(observed[ix]),event=as.integer(event[ix])),
                              spatial[c('d11','d12','d21','d22')])
  
  
  list(observed=data.frame(id=seq_len(n),location=location,
                           cage=predictors$cage,slot=predictors$slot,node=predictors$node,
                           time=observed,log_time=log(observed),failure_types=event),
       X=X,train_index=train,test_index=test,
       stan_data_train=stan_data(train),
       truth=list(censor_time=C,latent_times=latent_times,true_time=true_time,
                  true_cause=true_cause,mu=mu,v=v,w=w,beta=beta,
                  Sigma_v=Sigma_v,Sigma_w=Sigma_w,
                  C_v=kronecker(Sigma_v,spatial$R_v),
                  C_w=kronecker(Sigma_w,spatial$R_w),residual_sd=residual_sd,
                  nu_v=spatial$nu_v,nu_w=spatial$nu_w,
                  kappa_v=spatial$kappa_v,kappa_w=spatial$kappa_w),
       spatial=spatial,settings=list(rho=rho,censor_target=censor_rate,
                                     censor_actual=mean(event==0),cross_cause=cross_cause,cmax=cmax,seed=seed,
                                     total_var=total_var,physical_share=physical_share,
                                     covariance_source="Table 4 OTB ranges/exponents; total variance 0.216; components rescaled by rho",
                                     regression_source="Table 3 OTB coefficients; DBE coefficients assumed by user-defined beta"))
}




# Moderately informative priors for the Stan model.
# Stan's gamma() takes shape and rate, not shape and scale.
# The raw spatial ranges are converted to the normalized-distance units that Stan uses.
#
# The priors are:
#   sigma       ~ Gamma(2, 5):     mean 0.40, SD about 0.28
#   sv          ~ Gamma(1.1, 22):  mean 0.050, SD about 0.048
#   sw          ~ Gamma(1.1, 44):  mean 0.025, SD about 0.024
#   range terms ~ Gamma(1.5, 1.5/mean), with the means set in prior_nu_v / prior_nu_w
#   num_kappa_v ~ Normal(1.4, 0.5), truncated to [1, 2] by its bounds in Stan
#   kappa       ~ Beta(1, 1), i.e. uniform on (0, 1)
#   beta        ~ Normal(prior_beta, 1.5): intercept centered at 2, the rest at 0
# The variance priors are wide enough to cover both low-rho and high-rho scenarios.
# prior_kw is passed to Stan but not used by the model.
make_moderate_priors <- function(grid_size) {
  stopifnot(length(grid_size)==1L, grid_size>=2L,
            grid_size==as.integer(grid_size))
  beta_center <- setNames(c(2.0, rep(0, 12L)),
                          names(paper_estimates$beta_otb))
  list(
    prior_beta = unname(beta_center),
    prior_sigma = 0.40,
    prior_sv = 0.050,
    prior_sw = 0.025,
    prior_nu_v = unname(c(1.10,1.10)/(grid_size-1L)),
    prior_nu_w = unname(c(1.60,0.80)/floor(grid_size/2)),
    prior_kv = 1.40,
    prior_kw = 0.80
  )
}

make_stan_data <- function(sim, cause=2L) {
  stopifnot(cause %in% 1:2)
  stopifnot(sim$settings$rho > 0)
  grid_size <- max(sim$spatial$physical[,1L])
  priors <- make_moderate_priors(grid_size)
  ix <- sim$train_index
  event <- sim$observed$failure_types[ix] == cause
  Z <- diag(sim$spatial$J)[sim$observed$location[ix],,drop=FALSE]
  list(N1=sum(event),N2=sum(!event),K=ncol(sim$X),J=sim$spatial$J,
       m0=rep(0,sim$spatial$J),
       y1=sim$observed$log_time[ix][event],
       y2=sim$observed$log_time[ix][!event],
       x1=sim$X[ix,,drop=FALSE][event,,drop=FALSE],
       x2=sim$X[ix,,drop=FALSE][!event,,drop=FALSE],
       z1=Z[event,,drop=FALSE],z2=Z[!event,,drop=FALSE],
       d11=sim$spatial$d11,d12=sim$spatial$d12,
       d21=sim$spatial$d21,d22=sim$spatial$d22,
       prior_beta=priors$prior_beta,
       prior_sigma=priors$prior_sigma,
       prior_sv=priors$prior_sv,
       prior_sw=priors$prior_sw,
       prior_nu_v=priors$prior_nu_v,
       prior_nu_w=priors$prior_nu_w,
       prior_kv=priors$prior_kv,
       prior_kw=priors$prior_kw)
}


stan_code <- '
data {
 int<lower=0> N1; int<lower=0> N2; int<lower=1> K; int<lower=1> J;
 vector[N1] y1; vector[N2] y2; vector[J] m0;
 matrix[N1,K] x1; matrix[N2,K] x2;
 matrix[N1,J] z1; matrix[N2,J] z2;
 matrix[J,J] d11; matrix[J,J] d12;
 matrix[J,J] d21; matrix[J,J] d22;
 vector[K] prior_beta;
 real<lower=0> prior_sigma; real<lower=0> prior_sv; real<lower=0> prior_sw;
 vector<lower=0>[2] prior_nu_v; vector<lower=0>[2] prior_nu_w;
 real<lower=1,upper=2> prior_kv; real<lower=0,upper=1> prior_kw;
}
parameters {
 vector[K] beta; vector[J] u_v; vector[J] u_w;
 real<lower=0> sigma; real<lower=0> sv; real<lower=0> sw;
 real<lower=1,upper=2> num_kappa_v;
 real<lower=0> num_nu_v1; real<lower=0> num_nu_v2;
 real<lower=0> num_nu_w1; real<lower=0> num_nu_w2;
 real<lower=0,upper=1> kappa;
}
transformed parameters {
 vector[J] v; vector[J] w;
 {
 matrix[J,J] R_v; matrix[J,J] R_w;
 for(i in 1:J) for(j in 1:J) {
   R_v[i,j]=exp(-pow(d11[i,j]/num_nu_v1,num_kappa_v)
                    -pow(d12[i,j]/num_nu_v2,num_kappa_v));
   R_w[i,j]=exp(-pow(d21[i,j]/num_nu_w1,kappa)
                    -pow(d22[i,j]/num_nu_w2,kappa));
 }
 v=m0+sqrt(sv)*cholesky_decompose(add_diag(R_v,1e-8))*u_v;
 w=m0+sqrt(sw)*cholesky_decompose(add_diag(R_w,1e-8))*u_w;
 }
}
model {
 vector[N1] mu_fails=x1*beta+z1*v+z1*w;
 vector[N2] mu_censored=x2*beta+z2*v+z2*w;
    // Weakly informative fixed priors
    sigma ~ gamma(2, 2/prior_sigma);
    sv ~ gamma(1.1, 1.1/prior_sv);
    sw ~ gamma(1.1, 1.1/prior_sw);

    num_nu_v1 ~ gamma(1.5, 1.5/prior_nu_v[1]);
    num_nu_v2 ~ gamma(1.5, 1.5/prior_nu_v[2]);
    num_nu_w1 ~ gamma(1.5, 1.5/prior_nu_w[1]);
    num_nu_w2 ~ gamma(1.5, 1.5/prior_nu_w[2]);

    num_kappa_v ~ normal(prior_kv, 0.50);
    kappa ~ beta(1, 1);

    beta ~ normal(prior_beta, 1.50);

    u_v ~ std_normal();
    u_w ~ std_normal();

 if(N1>0) y1 ~ normal(mu_fails,sigma);
 if(N2>0) target += normal_lccdf(y2|mu_censored,sigma);
}
'

# 2. Compile the Stan model

compile_model <- function() {
  if (!requireNamespace("rstan", quietly = TRUE)) {
    stop("Install and configure rstan first.")
  }
  
  rstan::rstan_options(auto_write = TRUE)
  
  rstan::stan_model(
    model_code = stan_code
  )
}



# Checks that the output folder can be created and written to, so a bad path
# fails early. Returns the absolute path.
prepare_output_directory <- function(directory) {
  if (length(directory) != 1L || is.na(directory) || !nzchar(directory))
    stop("Output directory must be one nonempty path.")
  dir.create(directory, recursive=TRUE, showWarnings=FALSE)
  if (!dir.exists(directory)) stop("Cannot create output directory: ", directory)
  directory <- normalizePath(directory, winslash="/", mustWork=TRUE)
  probe <- tempfile("write_check_", tmpdir=directory)
  if (!file.create(probe)) stop("Output directory is not writable: ", directory)
  unlink(probe)
  directory
}

# Saves the MCMC output for one scenario/replicate.
save_mcmc_results <- function(fit, directory) {
  directory <- prepare_output_directory(directory)
  message("Saving MCMC results to: ", directory)
  
  # Save the full fit first, so the expensive sampling result is kept even if
  # something fails later in post-processing.
  saveRDS(fit, file.path(directory, "mcmc_fit.rds"), compress="gzip")
  
  # Posterior summary for all parameters, including each v[j] and w[j].
  all_summary <- rstan::summary(fit)$summary
  summary_df <- data.frame(
    parameter=rownames(all_summary),
    all_summary,
    check.names=FALSE,
    row.names=NULL
  )
  write.csv(summary_df, file.path(directory, "mcmc_summary.csv"),
            row.names=FALSE)
  
  # Draws for the regression, variance, range and exponent parameters, kept
  # separate by chain.
  global_pars <- c("beta", "sigma", "sv", "sw",
                   "num_nu_v1", "num_nu_v2", "num_nu_w1", "num_nu_w2",
                   "num_kappa_v", "kappa")
  post <- rstan::extract(fit, pars=global_pars, permuted=FALSE,
                         inc_warmup=FALSE)
  n_iter <- dim(post)[1L]
  n_chains <- dim(post)[2L]
  param_names <- dimnames(post)[[3L]]
  if (is.null(param_names)) param_names <- paste0("parameter_", seq_len(dim(post)[3L]))
  draws_by_chain <- lapply(seq_len(n_chains), function(ch) {
    values <- matrix(post[, ch, , drop=FALSE], nrow=n_iter,
                     ncol=length(param_names))
    colnames(values) <- param_names
    data.frame(chain=ch, iteration=seq_len(n_iter), values,
               check.names=FALSE)
  })
  write.csv(do.call(rbind, draws_by_chain),
            file.path(directory, "mcmc_global_parameter_draws.csv"),
            row.names=FALSE)
  
  # NUTS diagnostics for each chain: divergences, tree depth, energy and
  # acceptance statistics where available.
  sampler_by_chain <- rstan::get_sampler_params(fit, inc_warmup=FALSE)
  sampler_df <- do.call(rbind, lapply(seq_along(sampler_by_chain), function(ch) {
    x <- sampler_by_chain[[ch]]
    data.frame(chain=ch, iteration=seq_len(nrow(x)), x,
               check.names=FALSE)
  }))
  write.csv(sampler_df, file.path(directory, "mcmc_sampler_diagnostics.csv"),
            row.names=FALSE)
  message("MCMC files saved in: ", directory)
  invisible(directory)
}

# 3. Estimate the spatial parameters with MCMC

estimate_model <- function(
    sim,
    compiled,
    cause = 2L,
    iter = 4000L,
    chains = 4L,
    seed = 2026L,
    output_dir = file.path("simulation_results", paste0("standalone_cause_", cause))
) {
  if (sim$settings$cross_cause != 0) {
    warning(
      "Correlated cause effects can violate the independent-censoring assumption."
    )
  }
  # Cause-specific likelihood:
  #   cause = 1: OTB failures are exact; DBE failures and administrative
  #              censoring are right-censored for the latent OTB lifetime.
  #   cause = 2: DBE failures are exact; OTB failures and administrative
  #              censoring are right-censored for the latent DBE lifetime.
  # This assumes the latent failure times are independent given the covariates
  # and spatial effects, which holds here because the simulation uses
  # cross_cause = 0.
  dat <- make_stan_data(sim, cause)
  
  if (dat$N1 == 0) {
    stop("No target-cause failures in training data.")
  }
  
  stopifnot(iter >= 4L, chains >= 1L)
  warmup <- floor(iter / 2)
  if (!is.null(output_dir)) {
    output_dir <- prepare_output_directory(output_dir)
    writeLines("sampling_started", file.path(output_dir, "fit_status.txt"))
    message("MCMC output directory: ", output_dir)
    message("The full fit is saved once all chains finish; chain CSVs are written while sampling.")
  }
  fit <- rstan::sampling(
    object = compiled,
    data = dat,
    chains = chains,
    cores = chains,
    iter = iter,
    warmup = warmup,
    seed = seed,
    refresh = 100L,
    sample_file = if (is.null(output_dir)) NULL else
      file.path(output_dir, "stan_chain.csv"),
    control = list(adapt_delta = 0.95, max_treedepth = 12)
  )
  
  # Save the chains right away, before computing summaries or rebuilding the
  # covariance matrices. run_study() passes each replicate its own directory.
  if (!is.null(output_dir)) {
    save_mcmc_results(fit, output_dir)
    writeLines("sampling_complete_mcmc_saved",
               file.path(output_dir, "fit_status.txt"))
  }
  
  sigma_draws <- rstan::extract(fit, pars = "sigma", permuted = FALSE)
  expected_dim <- c(as.integer(iter - warmup), as.integer(chains), 1L)
  if (!identical(dim(sigma_draws), expected_dim) || any(!is.finite(sigma_draws))) {
    stop("Sampling did not produce complete post-warmup draws for every chain.")
  }
  
  # Check the sampler diagnostics
  rstan::check_hmc_diagnostics(fit)
  
  # v and w are latent vectors estimated from the observed, right-censored
  # failure times. They are not given to the model as known values.
  # Take the posterior mean and 95% credible interval at each location.
  effect_draws <- rstan::extract(fit, pars=c("v", "w"), permuted=TRUE)
  v_hat <- colMeans(effect_draws$v)
  w_hat <- colMeans(effect_draws$w)
  v_intervals <- t(apply(effect_draws$v, 2L, quantile, probs=c(0.025, 0.975)))
  w_intervals <- t(apply(effect_draws$w, 2L, quantile, probs=c(0.025, 0.975)))
  spatial_effects <- data.frame(
    location=seq_len(dat$J),
    v_hat=v_hat, v_lower=v_intervals[, 1L], v_upper=v_intervals[, 2L],
    w_hat=w_hat, w_lower=w_intervals[, 1L], w_upper=w_intervals[, 2L],
    spatial_sum_hat=v_hat+w_hat
  )
  
  # Summarize the main parameters
  pars <- c(
    "sv",
    "sw",
    "sigma",
    "num_nu_v1",
    "num_nu_v2",
    "num_nu_w1",
    "num_nu_w2",
    "num_kappa_v",
    "kappa"
  )
  
  summary_table <- summary(
    fit,
    pars = pars
  )$summary
  
  print(summary_table)
  
  # Rebuild the matrices from each draw's kernel parameters, then average them.
  # This averages sv * R_v draw by draw, which is not the same as
  # average(sv) * average(R_v).
  draws <- rstan::extract(fit, pars=c("sv", "sw", "num_nu_v1",
                                      "num_nu_v2", "num_nu_w1", "num_nu_w2", "num_kappa_v", "kappa"))
  zero <- matrix(0, dat$J, dat$J)
  means <- list(R_v=zero, R_w=zero, Omega_v=zero, Omega_w=zero)
  ndraws <- length(draws$sv)
  for (i in seq_len(ndraws)) {
    Rv <- exp(-(dat$d11/draws$num_nu_v1[i])^draws$num_kappa_v[i] -
                (dat$d12/draws$num_nu_v2[i])^draws$num_kappa_v[i])
    Rw <- exp(-(dat$d21/draws$num_nu_w1[i])^draws$kappa[i] -
                (dat$d22/draws$num_nu_w2[i])^draws$kappa[i])
    means$R_v <- means$R_v + Rv
    means$R_w <- means$R_w + Rw
    means$Omega_v <- means$Omega_v + draws$sv[i]*Rv
    means$Omega_w <- means$Omega_w + draws$sw[i]*Rw
  }
  means <- lapply(means, function(x) x/ndraws)
  
  # Count the post-warmup divergences across all chains
  sampler <- rstan::get_sampler_params(
    fit,
    inc_warmup = FALSE
  )
  
  divergences <- sum(
    vapply(
      sampler,
      function(a) {
        sum(a[, "divergent__"])
      },
      numeric(1)
    )
  )
  
  # The diagnostics are flags to review, not a reason to discard a replicate
  # automatically.
  list(
    fit = fit,
    cause = cause,
    v_hat = v_hat,
    w_hat = w_hat,
    spatial_effects = spatial_effects,
    # The true values are used only after fitting, to score the estimates.
    effect_rmse = c(
      physical_v = sqrt(mean((v_hat - sim$truth$v[, cause])^2)),
      logical_w = sqrt(mean((w_hat - sim$truth$w[, cause])^2)),
      spatial_sum = sqrt(mean(((v_hat+w_hat) -
                                 (sim$truth$v[, cause]+sim$truth$w[, cause]))^2))
    ),
    
    R_v_hat = means$R_v,
    R_w_hat = means$R_w,
    
    Sigv_hat = means$Omega_v,
    Sigw_hat = means$Omega_w,
    
    diagnostics = list(
      summary = summary_table,
      divergences = divergences
    ),
    
    matrix_rmse = c(
      R_v = sqrt(
        mean((means$R_v - sim$spatial$R_v)^2)
      ),
      R_w = sqrt(
        mean((means$R_w - sim$spatial$R_w)^2)
      )
    )
  )
}


# 4. Export one simulation replicate


# Saves the data for the neural network separately from the hidden simulation
# truth.

export_replicate <- function(
    sim,
    estimated = NULL,
    directory = "replicate_001"
) {
  dir.create(
    directory,
    recursive = TRUE,
    showWarnings = FALSE
  )
  
  # Combine the observed outcomes with the predictors, leaving out the
  # intercept column of X.
  obs <- cbind(
    sim$observed,
    sim$X[, -1, drop = FALSE]
  )
  
  obs$split <- ifelse(
    obs$id %in% sim$train_index,
    "train",
    "test"
  )
  
  write.csv(
    obs,
    file.path(directory, "nn_observed_data.csv"),
    row.names = FALSE
  )
  
  # Save the final fit, the estimated matrices and the diagnostics.
  if (!is.null(estimated)) {
    matrix_names <- c(
      "R_v_hat",
      "R_w_hat",
      "Sigv_hat",
      "Sigw_hat"
    )
    
    for (name in matrix_names) {
      write.table(
        estimated[[name]],
        file.path(directory, paste0(name, ".csv")),
        sep = ",",
        row.names = FALSE,
        col.names = FALSE
      )
    }
    
    # Save the latent spatial effects at each location, with their uncertainty.
    write.csv(estimated$spatial_effects,
              file.path(directory, "estimated_spatial_effects.csv"),
              row.names=FALSE)
    
    # When this is called on its own, save the full MCMC output here too.
    # Inside run_study() it was already saved right after sampling.
    if (!file.exists(file.path(directory, "mcmc_fit.rds"))) {
      save_mcmc_results(estimated$fit, directory)
    }
    
    # Don't store the (possibly large) stanfit twice per replicate. Read the
    # full fit from mcmc_fit.rds when you need it.
    estimates_only <- estimated
    estimates_only$fit <- NULL
    estimates_only$mcmc_fit_file <- "mcmc_fit.rds"
    saveRDS(estimates_only,
            file.path(directory, "fit_and_estimates.rds"))
  }
  
  
  saveRDS(
    sim,
    file.path(directory, "simulation_with_hidden_truth.rds")
  )
}



# 5. Four scenarios: two rho values crossed with two target censoring rates.
# Every replicate uses cmax = 6.23. The realized censoring rate is saved as
# censor_actual.



scenarios <- expand.grid(
  rho = c(0.1, 0.6),
  censor_rate = c(0.65, 0.8)
)

scenarios$scenario <- seq_len(nrow(scenarios))



# Run all scenarios, with several replicates each


run_study <- function(
    replicates = 10L,
    directory = "simulation_results",
    n = 5200L,
    iter = 4000L,
    chains = 4L,
    grid_size = 5L,
    scenario_ids = seq_len(nrow(scenarios)),
    cause = 2L,
    beta = make_beta(),
    fit_model = TRUE
) {
  stopifnot(length(scenario_ids) >= 1L,
            all(is.finite(scenario_ids)),
            all(scenario_ids == as.integer(scenario_ids)),
            all(scenario_ids %in% scenarios$scenario),
            !anyDuplicated(scenario_ids))
  stopifnot(length(replicates)==1L, is.finite(replicates), replicates>=1L,
            replicates==as.integer(replicates), length(grid_size)==1L,
            is.finite(grid_size), grid_size>=2L, grid_size==as.integer(grid_size))
  stopifnot(is.logical(fit_model), length(fit_model) == 1L, !is.na(fit_model))
  if (fit_model) {
    stopifnot(length(cause) == 1L, cause %in% 1:2,
              length(iter) == 1L, is.finite(iter), iter >= 4L,
              iter == floor(iter), length(chains) == 1L, is.finite(chains),
              chains >= 1L, chains == floor(chains))
  }
  directory <- prepare_output_directory(directory)
  planned <- unlist(lapply(scenario_ids, function(s)
    file.path(directory, sprintf("scenario_%02d_rep_%03d", s, seq_len(replicates)))),
    use.names=FALSE)
  if (any(dir.exists(planned)))
    stop("Replicate output already exists. Choose a new results directory: ",
         planned[which(dir.exists(planned))[1L]])
  run_finished <- FALSE
  on.exit({
    if (!run_finished)
      writeLines("interrupted_or_failed_see_console_log",
                 file.path(directory, "run_status.txt"))
  }, add=TRUE)
  message("Results directory: ", directory)
  write.csv(scenarios[scenario_ids, , drop=FALSE],
            file.path(directory, "scenarios.csv"), row.names=FALSE)
  saveRDS(list(replicates=replicates, n=n, iter=iter, chains=chains,
               grid_size=grid_size, scenario_ids=scenario_ids, cause=cause,
               beta=beta, fit_model=fit_model),
          file.path(directory, "run_config.rds"))
  writeLines("started", file.path(directory, "run_status.txt"))
  # Write the metadata files before compiling, so the run is visible on disk
  # from the start.
  compiled <- if (fit_model) compile_model() else NULL
  
  reports <- list()
  
  for (s in scenario_ids) {
    rho <- scenarios$rho[s]
    cr <- scenarios$censor_rate[s]
    
    for (b in seq_len(replicates)) {
      seed <- 100000L + s * 1000L + b
      
      current <- simulate_competing(
        n = n,
        grid_size = grid_size,
        rho = rho,
        censor_rate = cr,
        cross_cause = 0,
        beta = beta,
        seed = seed
      )
      
      destination <- file.path(
        directory,
        sprintf("scenario_%02d_rep_%03d", s, b)
      )
      
      if (dir.exists(destination)) {
        stop("Replicate output already exists. Choose a new results directory: ", destination)
      }
      export_replicate(sim = current, directory = destination)
      
      message("Generated data saved in: ", destination)
      
      if (fit_model) {
        writeLines("fitting", file.path(destination, "fit_status.txt"))
        est <- tryCatch(
          estimate_model(
            sim = current,
            compiled = compiled,
            cause = cause,
            iter = iter,
            chains = chains,
            seed = seed + 500000L,
            output_dir = destination
          ),
          error = identity
        )
        
        if (inherits(est, "error")) {
          message("Fit failed in ", destination, ": ", conditionMessage(est))
          writeLines("failed_see_fit_error", file.path(destination, "fit_status.txt"))
          # Save the error message.
          writeLines(
            conditionMessage(est),
            file.path(destination, "fit_error.txt")
          )
          
          # Record the failed fit.
          reports[[length(reports) + 1L]] <- data.frame(
            scenario = s,
            cause = cause,
            replicate = b,
            rho = rho,
            censor_target = cr,
            censor_actual = current$settings$censor_actual,
            fit_ok = FALSE,
            divergences = NA,
            R_v_rmse = NA,
            R_w_rmse = NA,
            v_effect_rmse = NA,
            w_effect_rmse = NA,
            sum_effect_rmse = NA
          )
          
        } else {
          # Save the successful estimates.
          export_replicate(
            sim = current,
            estimated = est,
            directory = destination
          )
          
          writeLines("complete", file.path(destination, "fit_status.txt"))
          # Record the diagnostics and estimation errors.
          reports[[length(reports) + 1L]] <- data.frame(
            scenario = s,
            cause = cause,
            replicate = b,
            rho = rho,
            censor_target = cr,
            censor_actual = current$settings$censor_actual,
            fit_ok = TRUE,
            divergences = est$diagnostics$divergences,
            R_v_rmse = unname(est$matrix_rmse[1]),
            R_w_rmse = unname(est$matrix_rmse[2]),
            v_effect_rmse = unname(est$effect_rmse[1]),
            w_effect_rmse = unname(est$effect_rmse[2]),
            sum_effect_rmse = unname(est$effect_rmse[3])
          )
        }
        
        # Update the summary after every replicate.
        write.csv(
          do.call(rbind, reports),
          file.path(directory, "study_summary.csv"),
          row.names = FALSE
        )
      }
    }
  }
  
  status <- "data_generation_complete"
  if (fit_model) {
    status <- if (all(vapply(reports, function(report) report$fit_ok, logical(1)))) {
      "complete"
    } else {
      "complete_with_fit_errors"
    }
  }
  writeLines(status, file.path(directory, "run_status.txt"))
  run_finished <- TRUE
  message("Finished. Results: ", directory)
  invisible(NULL)
}

# Command-line entry point. source() only loads the functions; Rscript runs the study.
# Usage:
#   Rscript SCRIPT.R [SCENARIO|all] [GRID] [REPLICATES] [CAUSE] [DIRECTORY] [ITER] [CHAINS] [MODE]
# CAUSE is 1 for OTB or 2 for DBE. MODE is "fit" (default) or "simulate".
# Example: all four scenarios on a 10x10 grid with 10 replicates each:
#   Rscript SCRIPT.R all 10 10 2 simulation_stan 4000 4 fit
# In R or RStudio, source the script and call run_study() to simulate and fit:
#   run_study(replicates=10L, grid_size=10L, directory="simulation_stan")

main <- function(args=commandArgs(trailingOnly=TRUE)) {
  if (length(args)>8L) stop("Expected at most eight arguments; see Usage in this script.")
  get_arg <- function(i, default) if (length(args)>=i) args[[i]] else default
  mode <- get_arg(8L, "fit")
  if (!mode %in% c("fit", "simulate")) stop("MODE must be fit or simulate.")
  scenario <- get_arg(1L, "all")
  scenario_ids <- if (identical(scenario, "all")) scenarios$scenario else
    suppressWarnings(as.numeric(scenario))
  directory <- get_arg(5L, paste0("simulation_results_",
                                  format(Sys.time(), "%Y%m%d_%H%M%S"), "_", Sys.getpid()))
  run_study(scenario_ids=scenario_ids,
            grid_size=suppressWarnings(as.numeric(get_arg(2L, "5"))),
            replicates=suppressWarnings(as.numeric(get_arg(3L, "1"))),
            cause=suppressWarnings(as.numeric(get_arg(4L, "2"))),
            directory=directory,
            iter=suppressWarnings(as.numeric(get_arg(6L, "4000"))),
            chains=suppressWarnings(as.numeric(get_arg(7L, "4"))),
            fit_model=identical(mode, "fit"))
}


if (sys.nframe() == 0L) main()
