# Saturated outcome regressions for the pinned lmtp 1.5.4 adapters (X91 eliminated competing events).
#
# Sourced after `lmtp_competing_adapter.R`, which installs `lmtp_direct_learner` as lmtp's
# `run_ensemble`.  This file wraps it: the learner name "SL.cells" fits the mean of the response
# within each distinct row of the design, and every other name goes to the direct learner
# unchanged.  It is the R statement of the Python `CellMeans` the subject fits
# (tests/discrete_law_longitudinal.py): design values rounded to nine decimals, an unseen cell
# predicting the overall training mean.
#
# One difference from lmtp's own pooling.  lmtp fits each node's regression on every row at risk,
# with the treatment columns in the design, while the subject fits it on the plan's followers.
# A seen cell has the same mean either way, because the treatment columns are in the key.  An
# unseen cell (no follower in that history) predicts the subject's CellMeans default, the mean
# over the training rows that follow the plan.  The runner names the followers before each fit
# with `saturated_follow(function(data) <logical>)`; without one, an unseen cell predicts the
# mean over every training row.

# lmtp clips every outcome prediction to [1e-5, 1 - 1e-5] before its logistic fluctuation, and
# the learner leaves that to lmtp.  On about one paired replicate in nine a sparse node-2 cell
# (3 to 7 rows) has a relapse mean of exactly 0 or 1; the subject's estimate does not clip it.
# The clip moves lmtp's estimate by at most 2.7e-7 on those replicates (the clipped NumPy mirror
# in tests/unit/test_eliminated_competing_reference.py), inside the 1e-6 parity gate.

if (!exists("lmtp_direct_learner")) {
  stop("source lmtp_competing_adapter.R before this file: it defines lmtp_direct_learner")
}

SATURATED_LEARNER <- "SL.cells"
SATURATED_FOLLOWS <- NULL

saturated_follow <- function(follows) {
  if (!is.null(follows) && !is.function(follows)) stop("saturated_follow takes a function or NULL")
  assign("SATURATED_FOLLOWS", follows, envir = globalenv())
  invisible(NULL)
}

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
  follows <- get0("SATURATED_FOLLOWS", envir = globalenv())
  default <- mean(response)
  if (is.function(follows)) {
    chosen <- follows(data)
    if (length(chosen) != nrow(data) || anyNA(chosen)) {
      study_fatal_error("the follower rule must return one logical per training row")
    }
    if (any(chosen)) default <- mean(response[chosen])
  }
  structure(
    list(
      means = means,
      default = default,
      features = features
    ),
    class = "lmtp_saturated_learner"
  )
}

predict.lmtp_saturated_learner <- function(object, newdata, tol = .Machine$double.eps, ...) {
  keys <- saturated_keys(newdata, object$features)
  prediction <- unname(object$means[keys])
  prediction[is.na(prediction)] <- object$default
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
    stop("with no follower rule, an unseen cell must predict the overall training mean")
  }
  saturated_follow(function(data) data$a == 1)
  on.exit(saturated_follow(NULL), add = TRUE)
  followed <- lmtp_saturated_learner(frame, "y", SATURATED_LEARNER, "continuous", "..i..lmtp_id", 2L)
  if (abs(stats::predict(followed, unseen, tol = NULL) - mean(frame$y[frame$a == 1])) > 1e-12) {
    stop("an unseen cell must predict the followers' mean, as the subject's CellMeans does")
  }
  if (max(abs(stats::predict(followed, frame, tol = NULL) - expected)) > 1e-12) {
    stop("a follower rule must not change a seen cell's mean")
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
