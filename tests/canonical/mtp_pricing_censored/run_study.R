# Comparator runner of `mtp-pricing-censored` (X77): R lmtp 1.5.4 TMLE (scenario
# censored_ltmle_tau3) and SDR (censored_sdr_tau3) at three price nodes with dropout, on the
# shifted values and the censored joint ratios cleverly computed.
#
# The inputs are tests/studies/mtp_pricing_censored_reference.py's.  The adapter is
# tests/canonical/lmtp_mtp_censored_adapter.R.  A declared mutation (design__mutation) changes
# only the supplied ratios, on the Python side, for the smoke's mutation controls:
#   1 drop_censoring_factor   nodes 2 and 3 without the inverse retention
#   2 swap_censoring_factors  nodes 2 and 3 exchange their retention factors

suppressPackageStartupMessages(library(lmtp))
future::plan(future::sequential)
source("/fixture/lmtp_mtp_censored_adapter.R")
source("/fixture/study_harness.R")
options(digits = 17)

paths <- study_arguments("usage: run_study.R SAMPLES.csv.gz TRUTH.csv OUTPUT.csv")
truths <- read.csv(paths$truths, stringsAsFactors = FALSE, check.names = FALSE)
if (as.character(packageVersion("lmtp")) != "1.5.4") stop("this runner needs lmtp 1.5.4")
z <- qnorm(0.975)

# The estimator of each scenario, transcribed from tests/studies/canonical_mtp_pricing_censored.py
# (SCENARIOS); tests/unit/test_mtp_pricing_censored_reference.py reads this vector back.
estimators <- c(censored_ltmle_tau3 = "tmle", censored_sdr_tau3 = "sdr")
TAU <- 3L
trt <- paste0("A", seq_len(TAU))
cens <- paste0("C", seq_len(TAU))
time_vary <- as.list(paste0("L", seq_len(TAU)))

slug <- function(label) gsub("^_+|_+$", "", gsub("[^a-z0-9]+", "_", tolower(label)))

parse_estimand <- function(name) {
  # ey_regimen[L] or ate_regimen[L vs R].
  inner <- sub("^[a-z_]+\\[(.*)\\]$", "\\1", name)
  if (startsWith(name, "ate_regimen[")) {
    sides <- strsplit(inner, " vs ", fixed = TRUE)[[1]]
    return(list(left = sides[[1]], right = sides[[2]]))
  }
  list(left = inner, right = NULL)
}

row_for <- function(scenario, replicate, name, truth, estimate, initial, ic, n) {
  standard_error <- sd(ic) / sqrt(n)
  low <- estimate - z * standard_error
  high <- estimate + z * standard_error
  data.frame(
    implementation = "lmtp",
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
    initial_estimate = initial,
    stringsAsFactors = FALSE,
    check.names = FALSE
  )
}

fit_one <- function(frame) {
  scenario <- frame$scenario[[1]]
  replicate <- frame$replicate[[1]]
  if (!scenario %in% names(estimators)) stop(sprintf("unknown scenario %s", scenario))
  if (length(unique(frame$design__mutation)) != 1L) stop("one replicate mixes mutations")
  frame <- frame[order(frame$row), ]
  n <- nrow(frame)
  wanted <- truths[truths$scenario == scenario & truths$replicate == replicate, ]
  if (!nrow(wanted)) stop(sprintf("no truth rows for %s replicate %s", scenario, replicate))
  fits <- list()
  get_fit <- function(label) {
    if (is.null(fits[[label]])) {
      fits[[label]] <<- lmtp_mtp_censored(
        frame, slug(label), estimators[[scenario]],
        trt = trt, outcome = "Y", baseline = "W1", time_vary = time_vary, cens = cens
      )
    }
    fits[[label]]
  }
  rows <- lapply(seq_len(nrow(wanted)), function(index) {
    name <- wanted$estimand[[index]]
    parsed <- parse_estimand(name)
    left <- get_fit(parsed$left)
    if (is.null(parsed$right)) {
      return(row_for(scenario, replicate, name, wanted$truth[[index]],
                     left$estimate, left$initial, left$ic, n))
    }
    right <- get_fit(parsed$right)
    row_for(scenario, replicate, name, wanted$truth[[index]],
            left$estimate - right$estimate, left$initial - right$initial, left$ic - right$ic, n)
  })
  do.call(rbind, rows)
}

expected <- length(unique(truths$replicate))
# One scenario per archive (reference-only inputs); several replicates per read keep the local
# workers busy.
results <- study_stream(paths$samples, fit_one, expected, chunk_lines = 256000L)
study_collect(results, expected, paths$output, versions = study_version("lmtp"))
