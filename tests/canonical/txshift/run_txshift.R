# The txshift comparator of two-phase-tmle's shift family (X7 study S3): a placeholder.
#
# Declared before S3 lands, so that the gated record's manifest can name its pending
# comparator's sources. S3 is its own pairing study, at n = 1,000 with GLM nuisances on both
# sides; its change adapts this runner and pins the container. Every nuisance argument below
# is a placeholder that S3 sets: txshift has no GLM route for the dose density (its g_exp
# fit_type is "hal", "sl" or "external"), so S3 also declares how the GLM density reaches it. Until then the driver starts no reference process
# and this runner is never run.
#
# Each replicate is one cohort: the phase-one columns W1, W2, W3 and Y on every row, the dose A
# on the phase-two rows (C = 1), and the declared sampling probability pi. txshift reads the
# phase-two indicator as C_samp, the phase-one variables as V, and fits the mean under the
# additive shift of +0.5 by its IPCW-augmented TMLE.
suppressPackageStartupMessages(library(txshift))
source("/fixture/study_harness.R")
options(digits = 17)

paths <- study_arguments("usage: run_txshift.R SAMPLES.csv.gz TRUTH.csv OUTPUT.csv")
truths <- read.csv(paths$truths, stringsAsFactors = FALSE, check.names = FALSE)
z <- qnorm(0.975)
delta <- 0.5
estimand <- "augmented_txshift: ey_shift"

truth_for <- function(replicate, name) {
  selected <- truths$replicate == replicate & truths$estimand == name
  if (sum(selected) != 1) stop(sprintf("truth join found %d rows", sum(selected)))
  truths$truth[selected]
}

row_for <- function(scenario, replicate, name, estimate, standard_error, n) {
  truth <- truth_for(replicate, name)
  low <- estimate - z * standard_error
  high <- estimate + z * standard_error
  data.frame(
    implementation = "txshift",
    scenario = scenario,
    replicate = replicate,
    n = n,
    estimand = name,
    truth = truth,
    estimate = estimate,
    inference_estimate = estimate,
    std_error = standard_error,
    ci_lower = low,
    ci_upper = high,
    inference_scale = "identity",
    covered = as.integer(low <= truth && truth <= high),
    initial_estimate = NA_real_,
    stringsAsFactors = FALSE,
    check.names = FALSE
  )
}

fit_one <- function(frame) {
  replicate <- frame$replicate[[1]]
  scenario <- frame$scenario[[1]]
  frame <- frame[order(frame$row), ]
  phase_two <- frame$C == 1
  dose <- ifelse(phase_two, frame$A, 0)
  covariates <- as.matrix(frame[, c("W1", "W2", "W3")])
  fit <- study_stage(sprintf("txshift %s r%d", scenario, replicate), txshift(
    W = covariates,
    A = dose,
    Y = frame$Y,
    C_samp = as.numeric(phase_two),
    V = c("W", "Y"),
    delta = delta,
    estimator = "tmle",
    samp_fit_args = list(fit_type = "glm"),
    g_exp_fit_args = list(fit_type = "hal"),
    Q_fit_args = list(fit_type = "glm", glm_formula = "Y ~ ."),
    eif_reg_type = "glm"
  ))
  row_for(scenario, replicate, estimand, fit$psi, sqrt(fit$var), nrow(frame))
}

expected <- length(unique(truths$replicate))
results <- study_stream(paths$samples, fit_one, expected)
study_collect(results, expected, paths$output, versions = study_version("txshift"))
