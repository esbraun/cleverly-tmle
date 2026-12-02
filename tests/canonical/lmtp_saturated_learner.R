# Saturated outcome regressions for the pinned lmtp 1.5.4 adapters (X91 eliminated competing events).
#
# Sourced after `lmtp_competing_adapter.R`, which installs `lmtp_direct_learner` as lmtp's
# `run_ensemble`.  This file wraps it: the learner name "SL.cells" fits the mean of the response
# within each distinct row of the design, and every other name goes to the direct learner
# unchanged.  It is the R statement of the Python `CellMeans` the subject fits
# (tests/discrete_law_longitudinal.py): design values rounded to nine decimals, an unseen cell
# predicting the overall training mean.
#
# lmtp clips every outcome prediction to [1e-5, 1 - 1e-5] before its logistic fluctuation.  A
# cell mean outside that range would make the two sides compare two clips rather than two
# regressions, so the prediction refuses it with stop(): lmtp calls it inside the fit's
# `study_stage`, which records the replicate as a failure rather than letting a bound change the
# number silently.

if (!exists("lmtp_direct_learner")) {
  stop("source lmtp_competing_adapter.R before this file: it defines lmtp_direct_learner")
}

SATURATED_LEARNER <- "SL.cells"
SATURATED_BOUNDS <- c(1e-5, 1 - 1e-5)

saturated_keys <- function(frame, features) {
  if (!length(features)) return(rep("", nrow(frame)))
  parts <- lapply(features, function(name) {
    value <- round(as.numeric(frame[[name]]), 9)
    ifelse(is.na(value), "NA", formatC(value, digits = 17, format = "g"))
  })
  do.call(paste, c(parts, sep = "|"))
}

lmtp_saturated_learner <- function(data, y, learners, outcome_type, id, folds) {
  if (!identical(learners, SATURATED_LEARNER)) {
    return(lmtp_direct_learner(data, y, learners, outcome_type, id, folds))
  }
  features <- setdiff(names(data), c(id, y))
  response <- as.numeric(data[[y]])
  if (anyNA(response)) study_fatal_error("the saturated learner was handed a missing response")
  keys <- saturated_keys(data, features)
  means <- tapply(response, keys, mean)
  structure(
    list(
      means = means,
      default = mean(response),
      features = features
    ),
    class = "lmtp_saturated_learner"
  )
}

predict.lmtp_saturated_learner <- function(object, newdata, tol = .Machine$double.eps, ...) {
  keys <- saturated_keys(newdata, object$features)
  prediction <- unname(object$means[keys])
  prediction[is.na(prediction)] <- object$default
  if (any(prediction < SATURATED_BOUNDS[[1]] | prediction > SATURATED_BOUNDS[[2]])) {
    stop(sprintf(
      "a saturated cell mean of %s lies outside lmtp's prediction bounds [1e-5, 1 - 1e-5]",
      format(prediction[prediction < SATURATED_BOUNDS[[1]] | prediction > SATURATED_BOUNDS[[2]]][[1]])
    ))
  }
  if (is.null(tol)) return(prediction)
  pmin(1 - tol, pmax(tol, prediction))
}

# The learner checked against a direct group mean on a fixed frame, before it is installed, so
# a slip in the keys stops the study rather than quietly changing what "lmtp" fitted.  Its own
# seed, with the process's generator restored afterwards (as the direct learner's check does).
check_saturated_learner <- function() {
  restore <- if (exists(".Random.seed", envir = globalenv())) {
    saved <- get(".Random.seed", envir = globalenv())
    function() assign(".Random.seed", saved, envir = globalenv())
  } else {
    function() rm(".Random.seed", envir = globalenv())
  }
  on.exit(restore(), add = TRUE)
  set.seed(20261202)
  n <- 400L
  frame <- data.frame(
    w = stats::rbinom(n, 1, 0.4),
    l = stats::rbinom(n, 1, 0.5),
    a = stats::rbinom(n, 1, 0.5),
    ..i..lmtp_id = seq_len(n)
  )
  frame$y <- stats::plogis(0.2 + 0.4 * frame$w - 0.3 * frame$l + 0.5 * frame$a + stats::rnorm(n, 0, 0.1))
  fit <- lmtp_saturated_learner(frame, "y", SATURATED_LEARNER, "continuous", "..i..lmtp_id", 2L)
  expected <- stats::ave(frame$y, frame$w, frame$l, frame$a)
  observed <- stats::predict(fit, frame, tol = NULL)
  if (max(abs(observed - expected)) > 1e-12) {
    stop("the saturated learner differs from the cell means of its own training frame")
  }
  unseen <- data.frame(w = 2, l = 0, a = 0)
  if (abs(stats::predict(fit, unseen, tol = NULL) - mean(frame$y)) > 1e-12) {
    stop("an unseen cell must predict the overall training mean, as CellMeans does")
  }
  invisible(TRUE)
}

check_saturated_learner()

local({
  namespace <- asNamespace("lmtp")
  unlockBinding("run_ensemble", namespace)
  assign("run_ensemble", lmtp_saturated_learner, envir = namespace)
  lockBinding("run_ensemble", namespace)
})
