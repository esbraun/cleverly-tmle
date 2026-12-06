# Comparator runner of `mediation-static` (X135; plan X5 5.5): R medoutcon at commit 307b5767,
# the cross-validated TMLE of each contrast theta(a', a*) on scenario S (interventional effects,
# Z observed) and S0 (natural effects, Z = NULL), with the matched learners of
# medoutcon_learners.R.
#
# The inputs are tests/studies/mediation_static_reference.py's (columns()): the drawn sample,
# after a declared mutation (design__mutation) for the smoke's controls:
#   1 flipped_treatment   A handed as 1 - A
#   2 permuted_mediators  the rows of (M1, M2) permuted
#   3 natural_order       the rows as drawn, not sorted by Z (S only; see below)
# On S the rows arrive sorted by Z, the Z = 0 rows first: medoutcon's fit_nuisance_v labels the
# curves of unique(train_data$Z) by position, so a fold whose first training row has Z = 1 swaps
# b(a', 1) and b(a', 0) in its targeting (mediation_static_reference.label_swap).
# With CLEVERLY_X135_EXPORT_FOLDS=1 (smoke only) each contrast row carries fold_ids, the folds
# medoutcon drew (one letter per row, "a" for fold 1), drawn again from the same RNG state and
# the state restored, so the call draws exactly these folds.
# Each contrast is one medoutcon call with its own ten folds, drawn from the replicate's seed
# (the harness's set.seed); an effect is the difference of two contrasts' estimates and EIFs,
# as medoutcon's own effect = "direct" / "indirect" forms it.

suppressPackageStartupMessages({
  library(medoutcon)
  library(sl3)
})
source("/fixture/medoutcon/medoutcon_learners.R")
source("/fixture/study_harness.R")
options(digits = 17)

paths <- study_arguments("usage: medoutcon_runner.R SAMPLES.csv.gz TRUTH.csv OUTPUT.csv")
truths <- read.csv(paths$truths, stringsAsFactors = FALSE, check.names = FALSE)
if (as.character(packageVersion("medoutcon")) != "0.2.5") stop("this runner needs medoutcon 0.2.5")
z_crit <- qnorm(0.975)

# The contrasts and effects, transcribed from tests/studies/mediation_static_reference.py
# (CONTRASTS, EFFECT_BLOCKS) and the law's effect names; the reference test reads them back.
contrasts <- list(theta11 = c(1, 1), theta10 = c(1, 0), theta00 = c(0, 0))
effects <- list(
  S = list(ide = c("theta10", "theta00"), iie = c("theta11", "theta10"),
           ite = c("theta11", "theta00")),
  S0 = list(nde = c("theta10", "theta00"), nie = c("theta11", "theta10"),
            nte = c("theta11", "theta00"))
)
FOLDS <- 10L
export_folds <- identical(study_env("CLEVERLY_X135_EXPORT_FOLDS", "0"), "1")

drawn_folds <- function(n) {
  # The folds est_tml's origami::make_folds(data, folds_vfold, V) will draw from this state.
  state <- get(".Random.seed", envir = globalenv())
  folds <- origami::make_folds(n = n, fold_fun = origami::folds_vfold, V = FOLDS)
  assign(".Random.seed", state, envir = globalenv())
  ids <- integer(n)
  for (k in seq_along(folds)) ids[folds[[k]]$validation_set] <- k
  paste(letters[ids], collapse = "")
}

row_for <- function(scenario, replicate, name, truth, estimate, eif, n, fold_ids = NULL) {
  standard_error <- sqrt(stats::var(eif) / n)
  low <- estimate - z_crit * standard_error
  high <- estimate + z_crit * standard_error
  out <- data.frame(
    implementation = "medoutcon", scenario = scenario, replicate = replicate, n = n,
    estimand = name, truth = truth, estimate = estimate, inference_estimate = estimate,
    std_error = standard_error, ci_lower = low, ci_upper = high, inference_scale = "identity",
    covered = as.integer(low <= truth && truth <= high), initial_estimate = NA_real_,
    stringsAsFactors = FALSE, check.names = FALSE
  )
  if (export_folds) out$fold_ids <- if (is.null(fold_ids)) "" else fold_ids
  out
}

fit_one <- function(frame) {
  scenario <- frame$scenario[[1]]
  replicate <- frame$replicate[[1]]
  if (!scenario %in% names(mediation_laws)) stop(sprintf("unknown scenario %s", scenario))
  if (length(unique(frame$design__mutation)) != 1L) stop("one replicate mixes mutations")
  frame <- frame[order(frame$row), ]
  n <- nrow(frame)
  # The subject's truncation bound 5 / (sqrt(n) log n) (_mediation_static_law.BOUND).
  bound <- 5 / (sqrt(n) * log(n))
  has_z <- mediation_laws[[scenario]]$has_z
  if (has_z != ("Z" %in% names(frame))) stop(sprintf("scenario %s: Z column mismatch", scenario))
  wanted <- truths[truths$scenario == scenario & truths$replicate == replicate, ]
  if (!nrow(wanted)) stop(sprintf("no truth rows for %s replicate %s", scenario, replicate))
  W <- frame[, c("W1", "W2", "W3")]
  M <- frame[, c("M1", "M2")]
  fits <- lapply(contrasts, function(contrast) {
    learners <- matched_learners(scenario, contrast, bound)
    fold_ids <- if (export_folds) drawn_folds(n) else NULL
    fit <- study_stage("medoutcon", do.call(medoutcon::medoutcon, c(
      list(
        W = W, A = frame$A, Z = if (has_z) frame$Z else NULL, M = M, Y = frame$Y,
        contrast = contrast, estimator = "tmle",
        estimator_args = list(cv_folds = FOLDS, max_iter = 10L, tiltmod_tol = 2),
        g_bounds = c(bound, 1 - bound)
      ),
      learners
    )))
    list(theta = as.numeric(fit$theta), eif = as.numeric(fit$eif), fold_ids = fold_ids)
  })
  rows <- lapply(seq_len(nrow(wanted)), function(index) {
    name <- wanted$estimand[[index]]
    truth <- wanted$truth[[index]]
    if (name %in% names(contrasts)) {
      return(row_for(scenario, replicate, name, truth, fits[[name]]$theta, fits[[name]]$eif, n,
                     fits[[name]]$fold_ids))
    }
    pair <- effects[[scenario]][[name]]
    if (is.null(pair)) stop(sprintf("no estimand %s in scenario %s", name, scenario))
    row_for(scenario, replicate, name, truth,
            fits[[pair[1]]]$theta - fits[[pair[2]]]$theta,
            fits[[pair[1]]]$eif - fits[[pair[2]]]$eif, n)
  })
  do.call(rbind, rows)
}

expected <- length(unique(truths$replicate))
results <- study_stream(paths$samples, fit_one, expected, chunk_lines = 64000L)
study_collect(results, expected, paths$output, versions = study_version("medoutcon"))
