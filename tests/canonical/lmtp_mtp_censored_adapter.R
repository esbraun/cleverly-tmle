# A pinned adapter for a censored modified treatment policy in lmtp 1.5.4 at
# f04a2b47f46debc515ce4ae778e05ebfde922c44, with the shifted values and the per-node joint ratios
# supplied by the caller (mtp-pricing-censored, X77).
#
# The caller writes, beside each replicate, the natural columns with the censoring indicators
# C_t (1 while the unit stays, missing after it left), the value the plan assigns at each node's
# observed price (shift__<plan>__<t>, missing exactly where A_t is) and the joint ratio cleverly
# divides by (ratio__<plan>__<t>: the policy's price ratio times 1{C_t = 1} over the learned
# retention, zero once the unit has left).  This adapter builds an LmtpTask with C = the
# censoring columns, replaces task$folds with the one-fold assignment (training equals
# validation), and calls lmtp's own cf_tmle or cf_sdr and theta_dr.  It never calls
# cf_density_ratios, so neither side estimates a ratio the other does not see, and it trims
# nothing (.trim = 1, k = Inf).  lmtp fits node t on the units with C_t = 1 and predicts on the
# units with C_{t-1} = 1 (R/tmle.R, R/sdr.R).
#
# lmtp_mtp_adapter.R and lmtp_sdr_adapter.R are hashed by the studies that ran them and refuse a
# missing shifted value, which a censored sample has by construction, so this file is new rather
# than an edit of either.  The shared adapter is sourced for lmtp_internal and fold_list only.
#
# RM39a2: each lmtp estimation call runs inside `study_stage` (tests/canonical/study_harness.R,
# which every caller sources); every screen and check stays outside a stage and stays fatal.

source("/fixture/lmtp_crossfit_adapter.R")

censored_shifts <- function(frame, plan, trt) {
  # The n x T values the plan assigns.  Missing exactly where the natural price is missing:
  # lmtp reads a node's shifted value only on the units that reached it.
  values <- sapply(seq_along(trt), function(node) {
    column <- sprintf("shift__%s__%d", plan, node)
    if (!column %in% names(frame)) stop(sprintf("the sample has no column %s", column))
    frame[[column]]
  })
  for (node in seq_along(trt)) {
    if (!identical(is.na(values[, node]), is.na(frame[[trt[[node]]]]))) {
      stop(sprintf("plan %s: node %d's shifted values are missing where %s is not, or the reverse",
                   plan, node, trt[[node]]))
    }
  }
  values
}

censored_ratios <- function(frame, plan, cens) {
  # The n x T joint ratios, and three screens that need no estimate of lmtp's own.
  columns <- sprintf("ratio__%s__%d", plan, seq_along(cens))
  missing <- setdiff(columns, names(frame))
  if (length(missing)) stop(sprintf("the sample has no column %s", paste(missing, collapse = ", ")))
  ratios <- as.matrix(frame[columns])
  if (anyNA(ratios) || !all(is.finite(ratios)) || any(ratios < 0)) {
    stop(sprintf("plan %s has a missing, negative or non-finite ratio", plan))
  }
  # (i) The joint ratio carries 1{C_t = 1}: zero wherever the unit is not observed at node t.
  for (node in seq_along(cens)) {
    stayed <- !is.na(frame[[cens[[node]]]]) & frame[[cens[[node]]]] == 1
    if (any(ratios[!stayed, node] != 0)) {
      stop(sprintf("plan %s: %d node-%d ratios are nonzero on units not observed at that node",
                   plan, sum(ratios[!stayed, node] != 0), node))
    }
  }
  # (ii) The first node has no event upstream of it, so a correct first-node ratio averages one.
  first <- ratios[, 1]
  spread <- stats::sd(first) / sqrt(length(first))
  distance <- abs(mean(first) - 1)
  if (!is.finite(spread) || distance > 5 * spread) {
    stop(sprintf(
      "plan %s: the first-node ratio averages %.4f, %.1f standard errors from one",
      plan, mean(first), if (spread > 0) distance / spread else Inf
    ))
  }
  ratios
}

lmtp_mtp_censored <- function(
  frame,
  plan,
  estimator,
  trt,
  outcome,
  baseline,
  time_vary,
  cens,
  learners_outcome = "SL.glm"
) {
  # frame: one row per unit.  estimator: "tmle" or "sdr".  Returns the estimate, the unit-level
  # influence curve and the untargeted plug-in at the first node.
  # RM39a2 (M7): every argument is evaluated here, outside any stage.
  invisible(list(frame, plan, estimator, trt, outcome, baseline, time_vary, cens, learners_outcome))
  if (!estimator %in% c("tmle", "sdr")) stop(sprintf("unknown estimator %s", estimator))
  if (length(cens) != length(trt) || length(time_vary) != length(trt)) {
    stop("one censoring column and one time-varying set per treatment node are required")
  }
  n <- nrow(frame)
  values <- censored_shifts(frame, plan, trt)
  ratios <- censored_ratios(frame, plan, cens)

  variables <- baseline
  for (node in seq_along(trt)) variables <- c(variables, time_vary[[node]], trt[[node]], cens[[node]])
  variables <- c(variables, outcome)
  natural <- frame[, variables, drop = FALSE]
  natural$..unit <- seq_len(n)
  shifted <- natural
  for (node in seq_along(trt)) shifted[[trt[[node]]]] <- values[, node]
  rownames(natural) <- NULL
  rownames(shifted) <- NULL

  Task <- lmtp_internal("LmtpTask")
  task <- Task$new(
    data = natural,
    shifted = shifted,
    A = trt,
    Y = outcome,
    L = time_vary,
    W = baseline,
    C = cens,
    D = NULL,
    k = Inf,
    id = "..unit",
    outcome_type = "binomial",
    bounds = NULL,
    folds = 1,
    weights = NULL
  )
  task$folds <- fold_list(rep(0L, n))
  progress <- function(...) invisible(NULL)
  control <- lmtp::lmtp_control(.trim = 1, .learners_outcome_folds = 2, .return_full_fits = TRUE)
  theta_dr <- lmtp_internal("theta_dr")

  if (estimator == "tmle") {
    cf_tmle <- lmtp_internal("cf_tmle")
    regressions <- study_stage(
      "lmtp tmle", cf_tmle(task, ratios, learners_outcome, control, progress)
    )
    # The untargeted plug-in: the first regression at the shifted first price, averaged.  Every
    # unit reaches node 1.
    history <- task$vars$history("L", 2)
    first_treatment <- lmtp_internal("current_trt")(task$vars$A, 1)
    under_shift <- task$natural[, c("..i..lmtp_id", history)]
    under_shift[, first_treatment] <- task$shifted[, first_treatment]
    initial <- mean(study_stage(
      "lmtp estimate", predict(regressions$fits[[1]][[1]], under_shift, 1e-05)
    ))
  } else {
    cf_sdr <- lmtp_internal("cf_sdr")
    regressions <- study_stage(
      "lmtp sdr", cf_sdr(task, ratios, learners_outcome, control, progress)
    )
    initial <- mean(regressions$shifted[, 1])
  }
  if (!identical(dim(regressions$shifted), c(n, length(trt) + 1L))) {
    stop("lmtp returned shifted regressions of an unexpected shape")
  }
  result <- study_stage("lmtp estimate", theta_dr(
    task = task,
    sequential_regressions = list(natural = regressions$natural, shifted = regressions$shifted),
    density_ratios = ratios,
    fits_m = regressions$fits,
    fits_r = NULL,
    shift = "supplied shifted values and censored joint ratios, one fold",
    is_sdr = estimator == "sdr"
  ))
  if (!identical(result$estimator, if (estimator == "sdr") "SDR" else "TMLE")) {
    stop("theta_dr did not take the requested branch")
  }
  ic <- as.numeric(result$estimate@eif)
  if (length(ic) != n || anyNA(ic) || !is.finite(initial)) {
    stop("the influence curve or the plug-in has a gap")
  }
  list(estimate = result$estimate@x, ic = ic, initial = initial)
}
