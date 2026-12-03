# Comparator runner of two-phase-tmle's shift family (X7 study S3): R txshift 0.4.0's augmented
# (IPCW-efficient) TMLE of the additive shift +0.5, paired with the gated record's
# augmented_declared and augmented_parametric arms.
#
# The inputs are tests/studies/two_phase_txshift_reference.py's.  txshift is handed every
# nuisance it can take from outside, so both sides read the same ones:
#   samp_fit_ext   the arm's bounded sampling probability on every cohort row (pi__<route>)
#   gn_exp_fit_ext the law's dose density at A - d, A, A + d, A + 2d on phase-two rows (g__*),
#                  scaled by one constant per replicate so est_Hn's floor never binds; txshift
#                  reads only their ratios
#   V              the distinct degree-2 columns of V = (W1, W2, W3, Y) (V__*), so that
#                  eif_reg_type = "glm" is the subject's PolynomialFeatures(2) least squares.
#                  txshift selects V's columns from its phase-two table, whose columns are W's,
#                  A and Y, so the V__ columns ride in W too (the outcome formula names W1-W3)
# The outcome regression is txshift's glm route, Y ~ A + W1 + W2 + W3 at weights C / pi.
#
# The first pass of txshift's loop is the estimate: fit$.iter_res[1, ] (psi, var), at the
# default max_iter = 10.  From the second pass on, txshift rescales the targeted Q by its own
# minimum and maximum rather than the outcome's (tmle_txshift.R, the scale_to_unit calls in the
# loop; plans rows/X7/sources-txshift.md, defect 1), which moves an estimate by up to a standard
# error on the draws that take a second pass (about 2% here).  max_iter = 0 or 1 cannot stop it
# earlier: the convergence table has max_iter rows and the loop allows pass max_iter + 1, so
# either one errors (zero rows, or a draw that wants a second pass).
#
# A declared mutation (design__mutation) changes what is fitted, for the smoke's controls only:
#   1 complete_case    txshift on the phase-two rows alone, with no sampling correction
#   2 no_augmentation  ipcw_efficiency = FALSE, the reweighted IPCW-TMLE
#   3 reversed_ratio   the Python side swaps the densities at A - d and A + d, so the clever
#                      covariate is the opposite shift's ratio (nothing changes here)

suppressPackageStartupMessages(library(txshift))
source("/fixture/study_harness.R")
options(digits = 17)

paths <- study_arguments("usage: run_txshift.R SAMPLES.csv.gz TRUTH.csv OUTPUT.csv")
truths <- read.csv(paths$truths, stringsAsFactors = FALSE, check.names = FALSE)
if (as.character(packageVersion("txshift")) != Sys.getenv("TXSHIFT_VERSION", "0.4.0")) {
  stop("this runner needs the txshift version its image pins")
}

z <- qnorm(0.975)
DELTA <- 0.5
TARGET <- "ey_policy[+0.5]"
ROUTES <- c(declared = "augmented_declared", parametric = "augmented_parametric")
COMPLETE_CASE <- 1L
NO_AUGMENTATION <- 2L

truth_for <- function(scenario, replicate, estimand) {
  selected <- truths$replicate == replicate & truths$scenario == scenario &
    truths$estimand == estimand
  if (sum(selected) != 1) stop(sprintf("truth join found %d rows", sum(selected)))
  truths$truth[selected]
}

row_for <- function(scenario, replicate, estimand, estimate, standard_error, n) {
  truth <- truth_for(scenario, replicate, estimand)
  low <- estimate - z * standard_error
  high <- estimate + z * standard_error
  data.frame(
    implementation = "txshift",
    scenario = scenario,
    replicate = replicate,
    n = n,
    estimand = estimand,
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

# The arguments of one txshift call, built outside the stage so that their checks stay fatal.
route_arguments <- function(frame, route, mutation) {
  phase_two <- frame$C == 1
  basis <- grep("^V__", names(frame), value = TRUE)
  covariates <- as.matrix(frame[, c("W1", "W2", "W3", basis)])
  densities <- data.table::data.table(
    downshift = frame$g__down[phase_two],
    noshift = frame$g__no[phase_two],
    upshift = frame$g__up[phase_two],
    upupshift = frame$g__upup[phase_two]
  )
  if (anyNA(densities)) study_fatal_error("a phase-two row has no dose density")
  outcome <- list(fit_type = "glm", glm_formula = "Y ~ A + W1 + W2 + W3")
  if (identical(mutation, COMPLETE_CASE)) {
    return(list(
      W = covariates[phase_two, , drop = FALSE],
      A = frame$A[phase_two],
      Y = frame$Y[phase_two],
      delta = DELTA,
      estimator = "tmle",
      g_exp_fit_args = list(fit_type = "external"),
      gn_exp_fit_ext = densities,
      Q_fit_args = outcome,
      eif_reg_type = "glm"
    ))
  }
  list(
    W = covariates,
    A = ifelse(phase_two, frame$A, 0),
    Y = frame$Y,
    C_samp = as.numeric(phase_two),
    V = data.table::as.data.table(covariates[, basis, drop = FALSE]),
    delta = DELTA,
    estimator = "tmle",
    max_iter = 10,
    samp_fit_args = list(fit_type = "external"),
    samp_fit_ext = frame[[sprintf("pi__%s", route)]],
    g_exp_fit_args = list(fit_type = "external"),
    gn_exp_fit_ext = densities,
    Q_fit_args = outcome,
    eif_reg_type = "glm",
    ipcw_efficiency = !identical(mutation, NO_AUGMENTATION)
  )
}

fit_one <- function(frame) {
  scenario <- frame$scenario[[1]]
  replicate <- frame$replicate[[1]]
  frame <- frame[order(frame$row), ]
  mutation <- as.integer(frame$design__mutation[[1]])
  rows <- lapply(names(ROUTES), function(route) {
    arguments <- route_arguments(frame, route, mutation)
    fit <- study_stage(
      sprintf("txshift %s r%d %s", scenario, replicate, route),
      do.call(txshift, arguments)
    )
    first <- if (is.null(fit$.iter_res)) {
      list(psi = fit$psi, var = fit$var) # the non-augmented paths run no loop
    } else {
      list(psi = fit$.iter_res$psi[[1]], var = fit$.iter_res$var[[1]])
    }
    if (!is.finite(first$psi) || !is.finite(first$var) || first$var <= 0) {
      stop(sprintf("txshift returned psi %s and var %s", first$psi, first$var))
    }
    row_for(
      scenario, replicate, sprintf("%s: %s", ROUTES[[route]], TARGET),
      first$psi, sqrt(first$var), nrow(frame)
    )
  })
  do.call(rbind, rows)
}

expected <- length(unique(truths$replicate))
results <- study_stream(paths$samples, fit_one, expected)
study_collect(results, expected, paths$output, versions = study_version("txshift"))
