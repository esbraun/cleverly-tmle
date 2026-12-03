# Comparator runner of `eliminated-competing-events` (X91 part A): R lmtp 1.5.4 TMLE with the
# prevented cause as composite censoring, on the one-fold scenario `ltmle_time_varying`.
#
# The inputs are tests/studies/eliminated_competing_reference.py's: the composite columns
# (Ccomp_t, Rcomp_t), the saturated per-node ratios and the plan's arms.  lmtp is not told about
# death (compete = NULL): a death is censoring, which is Young et al. (2020) g-formula (23) under
# the order censoring, death, relapse.  The outcome regressions are lmtp_saturated_learner.R's
# cell means.  A declared mutation (design__mutation) changes what is fitted, for the smoke's
# mutation controls only:
#   1 total_effect       compete = D, the plain censoring columns (the ratios come without the
#                        death factor from the Python side)
#   2 drop_death_factor  composite columns, ratios without the death factor (Python side)

suppressPackageStartupMessages(library(lmtp))
future::plan(future::sequential)
source("/fixture/lmtp_crossfit_adapter.R")
source("/fixture/lmtp_competing_adapter.R")
source("/fixture/study_harness.R")
source("/fixture/lmtp_saturated_learner.R")
options(digits = 17)

paths <- study_arguments("usage: run_study.R SAMPLES.csv.gz TRUTH.csv OUTPUT.csv")
truths <- read.csv(paths$truths, stringsAsFactors = FALSE, check.names = FALSE)
if (as.character(packageVersion("lmtp")) != "1.5.4") stop("this runner needs lmtp 1.5.4")

z <- qnorm(0.975)
TOTAL_EFFECT <- 1L

# The plans' arms on a unit's own history, as tests/discrete_law_competing.py REGIMEN_ARMS states
# them, for the saturated learner's follower rule.  fit_plan checks them against the shift
# columns the Python side wrote on every row, so a slip here stops the run.
plan_arm1 <- function(label, w) rep(if (label == "never") 0 else 1, length(w))
plan_arm2 <- function(label, w, l2) {
  if (label == "never") return(rep(0, length(w)))
  if (label == "always") return(rep(1, length(w)))
  if (label == "continue_if_l2") return(as.numeric(!is.na(l2) & l2 == 1))
  stop(sprintf("unknown plan %s", label))
}

follower_rule <- function(label) {
  function(data) {
    # The node-1 design is W, A1; the node-2 design is W, A1, L2, A2.  Any other treatment
    # columns mean lmtp handed a design this rule was not written for: stop the run (a fatal
    # error passes through the fit's stage) rather than check a partial follower set.
    expected <- if ("L2" %in% names(data)) c("A1", "A2") else "A1"
    present <- intersect(c("A1", "A2"), names(data))
    if (!identical(present, expected)) {
      study_fatal_error(sprintf(
        "the follower rule expected treatment columns %s and got %s",
        paste(expected, collapse = ", "), paste(present, collapse = ", ")
      ))
    }
    follows <- data$A1 == plan_arm1(label, data$W)
    if ("A2" %in% names(data)) follows <- follows & data$A2 == plan_arm2(label, data$W, data$L2)
    !is.na(follows) & follows
  }
}

fit_plan <- function(frame, label, horizon) {
  mutation <- as.integer(frame$design__mutation[[1]])
  total <- identical(mutation, TOTAL_EFFECT)
  cens <- if (total) c("C1", "C2") else c("Ccomp1", "Ccomp2")
  target <- if (total) c("R1", "R2") else c("Rcomp1", "Rcomp2")
  other <- c("D1", "D2")
  if (horizon == 1) {
    natural <- frame[c("W", "A1", cens[[1]], target[[1]])]
    trt <- "A1"
    outcome <- target[[1]]
    compete <- NULL
    time_vary <- list(NULL)
    cens_used <- cens[[1]]
  } else {
    columns <- c("W", "A1", cens[[1]], target[[1]])
    if (total) columns <- c(columns, other[[1]])
    columns <- c(columns, "L2", "A2", cens[[2]], target[[2]])
    if (total) columns <- c(columns, other[[2]])
    natural <- frame[columns]
    trt <- c("A1", "A2")
    outcome <- target
    compete <- if (total) other else NULL
    time_vary <- list(NULL, "L2")
    cens_used <- cens
  }
  shifted <- natural
  shifted$A1 <- frame[[sprintf("shift__%s__1", label)]]
  ratios <- matrix(frame[[sprintf("ratio__%s__1", label)]], ncol = 1)
  if (horizon == 2) {
    shifted$A2 <- frame[[sprintf("shift__%s__2", label)]]
    ratios <- cbind(ratios, frame[[sprintf("ratio__%s__2", label)]])
  }
  if (!all(plan_arm1(label, frame$W) == frame[[sprintf("shift__%s__1", label)]]) ||
      !all(plan_arm2(label, frame$W, frame$L2) == frame[[sprintf("shift__%s__2", label)]])) {
    stop(sprintf("the R statement of plan %s disagrees with the shift columns", label))
  }
  saturated_follow(follower_rule(label))
  on.exit(saturated_follow(NULL), add = TRUE)
  fold <- rep(0L, nrow(frame))
  fit <- lmtp_competing_tmle_with_folds(
    natural,
    shifted,
    trt = trt,
    outcome = outcome,
    compete = compete,
    baseline = "W",
    time_vary = time_vary,
    cens = cens_used,
    outcome_type = if (horizon == 1) "binomial" else "survival",
    fold_assignment = fold,
    learners_outcome = SATURATED_LEARNER,
    # lmtp's own ratios are fitted only for the supplied-ratio screens of the adapter, and with
    # the saturated learner they are the same cell frequencies the supplied ratios are built
    # from, so the screen's correlation checks the supplied formula tightly.  With "SL.glm" its
    # main-effects ratios correlated 0.799 with the (correct) saturated ones on replicate 282,
    # under the adapter's 0.8 floor, a false alarm of the screen rather than a wrong ratio.
    learners_trt = SATURATED_LEARNER,
    density_ratios = ratios,
    control = lmtp_control(
      .trim = 1,
      .learners_outcome_folds = 2,
      .learners_trt_folds = 2,
      .return_full_fits = TRUE
    )
  )
  if (horizon == 1) {
    list(estimate = fit$estimate@x, initial = mean(fit$initial), ic = fit$estimate@eif)
  } else {
    # lmtp reports the survival probability of a survival outcome.
    list(estimate = 1 - fit$estimate@x, initial = 1 - mean(fit$initial), ic = -fit$estimate@eif)
  }
}

truth_for <- function(scenario, replicate, estimand) {
  selected <- truths$replicate == replicate & truths$scenario == scenario &
    truths$estimand == estimand
  if (sum(selected) != 1) stop(sprintf("truth join found %d rows", sum(selected)))
  truths$truth[selected]
}

row_for <- function(scenario, replicate, name, fit, n) {
  truth <- truth_for(scenario, replicate, name)
  standard_error <- sd(fit$ic) / sqrt(n)
  low <- fit$estimate - z * standard_error
  high <- fit$estimate + z * standard_error
  data.frame(
    implementation = "lmtp",
    scenario = scenario,
    replicate = replicate,
    n = n,
    estimand = name,
    truth = truth,
    estimate = fit$estimate,
    inference_estimate = fit$estimate,
    std_error = standard_error,
    ci_lower = low,
    ci_upper = high,
    inference_scale = "identity",
    covered = as.integer(low <= truth && truth <= high),
    initial_estimate = fit$initial,
    stringsAsFactors = FALSE,
    check.names = FALSE
  )
}

difference <- function(left, right) {
  list(
    estimate = left$estimate - right$estimate,
    initial = left$initial - right$initial,
    ic = left$ic - right$ic
  )
}

fit_one <- function(frame) {
  scenario <- frame$scenario[[1]]
  replicate <- frame$replicate[[1]]
  n <- nrow(frame)
  fits <- list(
    "never @ t=1" = fit_plan(frame, "never", 1),
    "never @ t=2" = fit_plan(frame, "never", 2),
    "always @ t=1" = fit_plan(frame, "always", 1),
    "always @ t=2" = fit_plan(frame, "always", 2),
    "continue_if_l2 @ t=2" = fit_plan(frame, "continue_if_l2", 2)
  )
  rows <- lapply(names(fits), function(key) {
    row_for(scenario, replicate, sprintf("risk_regimen[%s]", key), fits[[key]], n)
  })
  contrasts <- list(
    c("always vs never @ t=1", "always @ t=1", "never @ t=1"),
    c("always vs never @ t=2", "always @ t=2", "never @ t=2"),
    c("continue_if_l2 vs never @ t=2", "continue_if_l2 @ t=2", "never @ t=2")
  )
  for (spec in contrasts) {
    rows[[length(rows) + 1]] <- row_for(
      scenario, replicate, sprintf("ate_regimen[%s]", spec[[1]]),
      difference(fits[[spec[[2]]]], fits[[spec[[3]]]]), n
    )
  }
  do.call(rbind, rows)
}

expected <- length(unique(truths$replicate))
results <- study_stream(paths$samples, fit_one, expected, chunk_lines = 512000L)
study_collect(results, expected, paths$output, versions = study_version("lmtp"))
